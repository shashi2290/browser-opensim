import numpy as np
from pygltflib import *
import xml.etree.ElementTree as ET
import os
import sys

# --- Math Helpers ---
def q_mult(q1, q2):
    """Multiply two quaternions (x, y, z, w)"""
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack((x, y, z, w), axis=1)

def axis_angle_to_quat(axis, angle_rad):
    """Convert axis + angle (radians) to quaternion (x, y, z, w)"""
    if axis.ndim == 1: axis = axis[np.newaxis, :]
    angle_rad = angle_rad[:, np.newaxis]
    s = np.sin(angle_rad / 2.0)
    return np.concatenate((axis * s, np.cos(angle_rad / 2.0)), axis=-1)

def normalize_name(name):
    """Strips paths and suffixes to find matches (e.g., /joint/angle/value -> angle)"""
    if not name: return ""
    # Get last part of path
    base = name.split('/')[-1]
    # Remove common suffixes
    if base.endswith('_value'): base = base[:-6]
    if base.endswith('.value'): base = base[:-6]
    return base.lower()

# --- Converter ---
class OpenSimConverter:
    def __init__(self, osim_path, geometry_path=None, mot_path=None, output_path="skeleton.glb", scale=1.0):
        self.osim_path = osim_path
        self.geometry_path = geometry_path or os.path.join(os.path.dirname(osim_path), 'Geometry')
        self.mot_path = mot_path
        self.output_path = output_path
        self.scale = scale
        self.binary_blob = bytearray()
        
        self.bodies = {}      
        self.frames = {}      
        self.joints = []      
        self.joint_coords = {} 
        self.motion_data = None
        self.mot_in_degrees = True 

    def parse_osim(self):
        if not os.path.exists(self.osim_path):
            print(f"Error: File not found: {self.osim_path}"); sys.exit(1)
            
        tree = ET.parse(self.osim_path)
        root = tree.getroot()
        print(f"Parsing OSIM: {os.path.basename(self.osim_path)}")
        
        # Bodies
        for body in root.iter('Body'):
            name = body.get('name')
            if not name: continue
            geom_files = []
            attached_geom = body.find('attached_geometry')
            if attached_geom:
                for mesh in attached_geom.findall('Mesh'):
                    mf = mesh.find('mesh_file')
                    if mf is not None and mf.text: geom_files.append(mf.text.strip())
            self.bodies[name] = {'name': name, 'geometry_files': geom_files}

        # Frames
        for frame in root.iter('PhysicalOffsetFrame'):
            self._parse_frame(frame)
            
        # Joints
        for j_type in ['CustomJoint', 'PinJoint', 'WeldJoint', 'UniversalJoint', 'BallJoint', 'FreeJoint']:
            for joint in root.iter(j_type):
                self._parse_joint(joint)
                
        print(f"  ✓ Bodies: {len(self.bodies)}")
        print(f"  ✓ Joints: {len(self.joints)}")

    def _parse_frame(self, frame_elem):
        name = frame_elem.get('name')
        if not name: return
        parent_body = None
        sp = frame_elem.find('socket_parent')
        if sp is not None and sp.text: parent_body = sp.text.strip().split('/')[-1]
        trans = [0.0]*3
        tr = frame_elem.find('translation')
        if tr is not None and tr.text: 
            try: trans = [float(x) for x in tr.text.split()]
            except: pass
        self.frames[name] = {'parent_body': parent_body, 'translation': trans}

    def _parse_joint(self, joint):
        name = joint.get('name')
        # Internal frames
        frames = joint.find('frames')
        if frames:
            for f in frames.findall('PhysicalOffsetFrame'): self._parse_frame(f)

        # Structure
        spf = joint.find('socket_parent_frame')
        scf = joint.find('socket_child_frame')
        if spf is None or scf is None: return

        p_name = spf.text.strip().split('/')[-1]
        c_name = scf.text.strip().split('/')[-1]
        
        p_info = self.frames.get(p_name, {})
        c_info = self.frames.get(c_name, {})
        
        p_body = p_info.get('parent_body', p_name)
        c_body = c_info.get('parent_body', c_name)
        
        if not p_body or not c_body: return

        self.joints.append({
            'name': name, 'parent': p_body, 'child': c_body,
            'parent_offset': p_info.get('translation', [0,0,0]),
            'child_offset': c_info.get('translation', [0,0,0])
        })
        
        # Coordinates
        self.joint_coords[name] = []
        coords = joint.find('coordinates')
        if coords:
            for coord in coords.findall('Coordinate'):
                c_name = coord.get('name')
                axis = [1, 0, 0]
                m_type = 'rotational'
                
                mt = coord.find('motion_type')
                if mt is not None: m_type = mt.text
                
                ax = coord.find('axis')
                if ax is not None:
                    try: axis = [float(x) for x in ax.text.split()]
                    except: pass
                else:
                    # Heuristics
                    ln = c_name.lower()
                    if 'tilt' in ln or 'flexion' in ln or 'pitch' in ln: axis = [0, 0, 1] 
                    elif 'list' in ln or 'adduction' in ln or 'roll' in ln: axis = [1, 0, 0] 
                    elif 'rotation' in ln or 'yaw' in ln: axis = [0, 1, 0] 
                    elif 'tx' in ln: axis = [1,0,0]; m_type='translational'
                    elif 'ty' in ln: axis = [0,1,0]; m_type='translational'
                    elif 'tz' in ln: axis = [0,0,1]; m_type='translational'
                
                self.joint_coords[name].append({
                    'name': c_name, 'axis': np.array(axis, dtype=np.float32), 'type': m_type
                })

    def parse_vtp(self, vtp_file):
        # Search multiple paths
        paths = [
            os.path.join(self.geometry_path, vtp_file),
            os.path.join(os.path.dirname(self.osim_path), vtp_file),
            os.path.join(os.path.dirname(self.osim_path), 'Geometry', vtp_file)
        ]
        fp = next((p for p in paths if os.path.exists(p)), None)
        if not fp: return None, None
        
        try:
            tree = ET.parse(fp)
            root = tree.getroot()
            ns = root.tag.split('}')[0] + '}' if '}' in root.tag else ''
            piece = root.find(f'.//{ns}Piece')
            if piece is None: return None, None
            
            pts = piece.find(f'.//{ns}Points/{ns}DataArray')
            if not pts.text: return None, None
            v = np.array([float(x) for x in pts.text.split()], dtype=np.float32).reshape(-1, 3) * self.scale
            
            polys = piece.find(f'.//{ns}Polys')
            idx = None
            if polys:
                for da in polys.findall(f'{ns}DataArray'):
                    if da.get('Name') == 'connectivity' and da.text:
                        idx = np.array([int(x) for x in da.text.split()], dtype=np.uint32)
                        break
            return v, idx
        except: return None, None

    def parse_mot(self):
        if not self.mot_path or not os.path.exists(self.mot_path): return
        print(f"Loading Motion: {os.path.basename(self.mot_path)}")
        
        try:
            with open(self.mot_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                
            header_end = 0
            for i, line in enumerate(lines):
                if 'endheader' in line.lower(): 
                    header_end = i + 1; break
                if 'indegrees=no' in line.lower().replace(" ",""): 
                    self.mot_in_degrees = False
                    print("  -> Units: Radians")
                elif 'indegrees=yes' in line.lower().replace(" ",""):
                    self.mot_in_degrees = True
                    print("  -> Units: Degrees")

            col_names = lines[header_end].strip().split()
            
            # Normalize column names for matching
            self.clean_col_map = {normalize_name(name): i for i, name in enumerate(col_names)}
            
            data = []
            for line in lines[header_end+1:]:
                if not line.strip(): continue
                try:
                    vals = [float(x) for x in line.split()]
                    if len(vals) == len(col_names): data.append(vals)
                except: pass
            
            if data:
                self.motion_data = {'names': col_names, 'data': np.array(data, dtype=np.float32)}
                print(f"  ✓ Frames Loaded: {len(data)}")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    def convert(self):
        self.parse_osim()
        self.parse_mot()
        
        gltf = GLTF2()
        gltf.scene = 0
        scene = Scene(nodes=[])
        gltf.scenes.append(scene)
        
        nodes = []
        body_node_map = {}
        joint_node_map = {}
        
        # Ground
        nodes.append(Node(name="ground"))
        body_node_map['ground'] = 0
        body_node_map['/ground'] = 0
        scene.nodes.append(0)
        
        # Geometry
        geom_node_indices = {}
        print("\nBuilding Meshes...")
        for name, body in self.bodies.items():
            primitives = []
            for vtp in body['geometry_files']:
                v, i = self.parse_vtp(vtp)
                if v is not None:
                    # Add buffers
                    v_off = len(self.binary_blob); self.binary_blob.extend(v.tobytes())
                    i_off = len(self.binary_blob); self.binary_blob.extend(i.tobytes())
                    
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=v_off, byteLength=len(v.tobytes()), target=ARRAY_BUFFER))
                    v_idx = len(gltf.bufferViews) - 1
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=i_off, byteLength=len(i.tobytes()), target=ELEMENT_ARRAY_BUFFER))
                    i_idx = len(gltf.bufferViews) - 1
                    
                    gltf.accessors.append(Accessor(bufferView=v_idx, componentType=FLOAT, count=len(v), type=VEC3, min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist()))
                    gltf.accessors.append(Accessor(bufferView=i_idx, componentType=UNSIGNED_INT, count=len(i), type=SCALAR))
                    
                    primitives.append(Primitive(attributes=Attributes(POSITION=len(gltf.accessors)-2), indices=len(gltf.accessors)-1))
            
            mesh_idx = None
            if primitives:
                gltf.meshes.append(Mesh(primitives=primitives))
                mesh_idx = len(gltf.meshes) - 1
            
            nodes.append(Node(name=f"Geom_{name}", mesh=mesh_idx))
            geom_node_indices[name] = len(nodes) - 1

        # Hierarchy
        print("Building Hierarchy...")
        processed = set(['ground', '/ground'])
        iters = 0
        while len(processed) < len(self.bodies)+1 and iters < 50:
            iters += 1
            for joint in self.joints:
                p, c = joint['parent'], joint['child']
                if p in processed and c not in processed:
                    p_idx = body_node_map.get(p, 0) # Default to ground if mismatch
                    
                    # Joint Node
                    nodes.append(Node(name=f"J_{joint['name']}", translation=[x*self.scale for x in joint['parent_offset']]))
                    j_idx = len(nodes)-1
                    if nodes[p_idx].children is None: nodes[p_idx].children = []
                    nodes[p_idx].children.append(j_idx)
                    joint_node_map[joint['name']] = j_idx
                    
                    # Offset Node
                    nodes.append(Node(name=f"Offset_{c}", translation=[-x*self.scale for x in joint['child_offset']]))
                    o_idx = len(nodes)-1
                    nodes[j_idx].children = [o_idx]
                    
                    # Geom Link
                    g_idx = geom_node_indices.get(c)
                    if g_idx:
                        nodes[o_idx].children = [g_idx]
                        body_node_map[c] = g_idx
                    else:
                        body_node_map[c] = o_idx
                    processed.add(c)
        gltf.nodes = nodes

        # Animation
        if self.motion_data:
            print("\nMapping Animation...")
            anim = Animation(name="Motion")
            times = self.motion_data['data'][:, 0]
            
            # Time Buffer
            t_bytes = times.tobytes()
            self.binary_blob.extend(t_bytes)
            gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(t_bytes), byteLength=len(t_bytes)))
            t_acc = Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(times), type=SCALAR, min=[float(times.min())], max=[float(times.max())])
            gltf.accessors.append(t_acc)
            t_idx = len(gltf.accessors)-1
            
            matched_count = 0
            
            for joint_name, j_idx in joint_node_map.items():
                coords = self.joint_coords.get(joint_name, [])
                if not coords: continue
                
                # Find matching columns using fuzzy match
                rot_cols, trans_cols = [], []
                
                for c in coords:
                    clean = normalize_name(c['name'])
                    if clean in self.clean_col_map:
                        col_idx = self.clean_col_map[clean]
                        if 'rotational' in c['type']: rot_cols.append((col_idx, c['axis']))
                        else: trans_cols.append((col_idx, c['axis']))
                
                if not rot_cols and not trans_cols: continue
                matched_count += 1
                
                # Create Rotation Track
                if rot_cols:
                    quats = np.zeros((len(times), 4), dtype=np.float32)
                    quats[:, 3] = 1.0
                    for col_idx, axis in rot_cols:
                        vals = self.motion_data['data'][:, col_idx]
                        if self.mot_in_degrees: vals = np.deg2rad(vals)
                        q_new = axis_angle_to_quat(axis, vals)
                        quats = q_mult(quats, q_new)
                    
                    q_bytes = quats.tobytes()
                    self.binary_blob.extend(q_bytes)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(q_bytes), byteLength=len(q_bytes)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(quats), type=VEC4))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=j_idx, path="rotation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))

                # Create Translation Track
                if trans_cols:
                    vecs = np.zeros((len(times), 3), dtype=np.float32)
                    for col_idx, axis in trans_cols:
                        vals = self.motion_data['data'][:, col_idx]
                        if axis[0]: vecs[:,0] += vals
                        if axis[1]: vecs[:,1] += vals
                        if axis[2]: vecs[:,2] += vals
                    vecs *= self.scale
                    
                    v_bytes = vecs.tobytes()
                    self.binary_blob.extend(v_bytes)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(v_bytes), byteLength=len(v_bytes)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(vecs), type=VEC3))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=j_idx, path="translation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))

            print(f"  ✓ Animated Joints: {matched_count}")
            if matched_count == 0:
                print("  ⚠ WARNING: No coordinates matched! Check column names vs osim names.")
            else:
                gltf.animations.append(anim)

        gltf.buffers = [Buffer(byteLength=len(self.binary_blob))]
        gltf.set_binary_blob(bytes(self.binary_blob))
        gltf.save_binary(self.output_path)
        print(f"\n✅ COMPLETE! Saved to {self.output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_anim_fix.py file.osim [file.mot] [geom_dir] [out.glb]")
        sys.exit(1)
        
    osim, mot, geom, out = None, None, None, "skeleton.glb"
    for arg in sys.argv[1:]:
        if arg.endswith('.osim'): osim = arg
        elif arg.endswith('.mot') or arg.endswith('.sto'): mot = arg
        elif arg.endswith('.glb'): out = arg
        elif os.path.isdir(arg): geom = arg
            
    OpenSimConverter(osim, geom, mot, out).convert()