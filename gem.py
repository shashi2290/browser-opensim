import numpy as np
from pygltflib import *
import xml.etree.ElementTree as ET
import os
import sys

# --- MATH HELPERS ---
def q_mult(q1, q2):
    """
    Multiply quaternions.
    In spatial transformations (extrinsic), q_total = q_new * q_old
    In body-fixed transformations (intrinsic), q_total = q_old * q_new
    OpenSim uses body-fixed (intrinsic) sequences (R1 -> R2 -> R3).
    So we accumulate: Q_total = Q_1 * Q_2 * Q_3...
    Standard multiplication q1*q2 means apply q2 then q1 (for column vectors).
    So for intrinsic rotations: Q_final = Q_1 * Q_2 * Q_3
    """
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    
    # Standard Hamilton Product
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    
    return np.stack((x, y, z, w), axis=1)

def axis_angle_to_quat(axis, angle_rad):
    if axis.ndim == 1: axis = axis[np.newaxis, :]
    angle_rad = angle_rad[:, np.newaxis]
    s = np.sin(angle_rad / 2.0)
    return np.concatenate((axis * s, np.cos(angle_rad / 2.0)), axis=-1)

def normalize_name(name):
    if not name: return ""
    base = name.split('/')[-1]
    if base.endswith('_value'): base = base[:-6]
    if base.endswith('.value'): base = base[:-6]
    return base.lower()

# --- CONVERTER ---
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
        self.joint_transforms = {} # Stores ordered transform chains
        self.motion_data = None
        self.mot_in_degrees = True 

    def parse_osim(self):
        if not os.path.exists(self.osim_path):
            print(f"Error: {self.osim_path} not found"); sys.exit(1)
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
                self._parse_joint(joint, j_type)

    def _parse_frame(self, frame_elem):
        name = frame_elem.get('name')
        if not name: return
        parent_body = None
        sp = frame_elem.find('socket_parent')
        if sp is not None and sp.text: parent_body = sp.text.strip().split('/')[-1]
        trans = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        tr = frame_elem.find('translation')
        if tr is not None and tr.text: 
            try: trans = np.array([float(x) for x in tr.text.split()], dtype=np.float32)
            except: pass
        self.frames[name] = {'parent_body': parent_body, 'translation': trans}

    def _parse_joint(self, joint, j_type):
        name = joint.get('name')
        # Handle internal frames
        frames = joint.find('frames')
        if frames:
            for f in frames.findall('PhysicalOffsetFrame'): self._parse_frame(f)

        spf = joint.find('socket_parent_frame')
        scf = joint.find('socket_child_frame')
        if spf is None or scf is None: return

        p_name = spf.text.strip().split('/')[-1]
        c_name = scf.text.strip().split('/')[-1]
        
        p_info = self.frames.get(p_name, {})
        c_info = self.frames.get(c_name, {})
        
        self.joints.append({
            'name': name,
            'parent': p_info.get('parent_body', p_name),
            'child': c_info.get('parent_body', c_name),
            'parent_offset': p_info.get('translation', np.array([0,0,0], dtype=np.float32)),
            'child_offset': c_info.get('translation', np.array([0,0,0], dtype=np.float32))
        })
        
        # --- PARSE SPATIAL TRANSFORM (The Fix) ---
        # We need to capture the exact order: Rot1 -> Rot2 -> Rot3
        ordered_transforms = []
        
        if j_type == 'CustomJoint':
            spatial = joint.find('SpatialTransform')
            if spatial:
                # Rotations usually named rotation1, rotation2, rotation3
                for axis_name in ['rotation1', 'rotation2', 'rotation3']:
                    tf_axis = spatial.find(f"TransformAxis[@name='{axis_name}']")
                    if tf_axis is not None:
                        coords_elem = tf_axis.find('coordinates')
                        axis_elem = tf_axis.find('axis')
                        if coords_elem is not None and coords_elem.text:
                            c_name = coords_elem.text.strip()
                            axis_vec = [1,0,0]
                            if axis_elem is not None and axis_elem.text:
                                axis_vec = [float(x) for x in axis_elem.text.split()]
                            ordered_transforms.append({
                                'type': 'rotation',
                                'name': c_name,
                                'axis': np.array(axis_vec, dtype=np.float32)
                            })
                
                # Translations usually translation1, translation2, translation3
                for axis_name in ['translation1', 'translation2', 'translation3']:
                    tf_axis = spatial.find(f"TransformAxis[@name='{axis_name}']")
                    if tf_axis is not None:
                        coords_elem = tf_axis.find('coordinates')
                        axis_elem = tf_axis.find('axis')
                        if coords_elem is not None and coords_elem.text:
                            c_name = coords_elem.text.strip()
                            axis_vec = [0,0,0] # Default, should check axis
                            if axis_elem is not None and axis_elem.text:
                                axis_vec = [float(x) for x in axis_elem.text.split()]
                            ordered_transforms.append({
                                'type': 'translation',
                                'name': c_name,
                                'axis': np.array(axis_vec, dtype=np.float32)
                            })
        else:
            # Fallback for PinJoint, etc.
            coords = joint.find('coordinates')
            if coords:
                for coord in coords.findall('Coordinate'):
                    c_name = coord.get('name')
                    axis = [0,0,1] # Default Pin is Z
                    # Try to find axis definition
                    ax_elem = coord.find('axis')
                    if ax_elem is not None:
                        axis = [float(x) for x in ax_elem.text.split()]
                    
                    mt = coord.find('motion_type')
                    m_type = 'rotation'
                    if mt is not None and 'translation' in mt.text: m_type = 'translation'
                    
                    ordered_transforms.append({
                        'type': m_type,
                        'name': c_name,
                        'axis': np.array(axis, dtype=np.float32)
                    })

        self.joint_transforms[name] = ordered_transforms

    def parse_vtp(self, vtp_file):
        # ... (Existing VTP parser, but NO coordinate transform) ...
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
            # NO to_gltf_space call here! Keep original.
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
        # ... (Existing MOT parser) ...
        if not self.mot_path or not os.path.exists(self.mot_path): return
        print(f"Loading Motion: {os.path.basename(self.mot_path)}")
        try:
            with open(self.mot_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            header_end = 0
            for i, line in enumerate(lines):
                if 'endheader' in line.lower(): header_end = i + 1; break
                if 'indegrees=no' in line.lower().replace(" ",""): self.mot_in_degrees = False
                elif 'indegrees=yes' in line.lower().replace(" ",""): self.mot_in_degrees = True
            
            col_names = lines[header_end].strip().split()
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
        except Exception as e: print(f"  ✗ Error: {e}")

    def convert(self):
        self.parse_osim()
        self.parse_mot()
        
        gltf = GLTF2()
        gltf.scene = 0
        scene = Scene(nodes=[])
        gltf.scenes.append(scene)
        
        # Embed Data
        if self.motion_data:
            raw_data = {"column_names": self.motion_data['names'], "rows": self.motion_data['data'].tolist()}
            if gltf.asset.extras is None: gltf.asset.extras = {}
            gltf.asset.extras["osimMotionData"] = raw_data

        nodes = []
        
        # --- FIX: Global Root Rotation ---
        # Rotate +90 deg around Y-axis to map X-forward to -Z-forward
        # Quaternion (x, y, z, w) = (0, 0.7071, 0, 0.7071)
        nodes.append(Node(name="WorldCorrection", rotation=[0.0, 0.70710678, 0.0, 0.70710678]))
        root_idx = 0
        scene.nodes.append(root_idx)
        
        # Ground
        nodes.append(Node(name="ground"))
        ground_idx = len(nodes) - 1
        nodes[root_idx].children = [ground_idx] # Attach ground to WorldCorrection
        
        body_node_map = {'ground': ground_idx, '/ground': ground_idx}
        
        # Geometry
        geom_node_indices = {}
        print("\nBuilding Meshes...")
        for name, body in self.bodies.items():
            primitives = []
            for vtp in body['geometry_files']:
                v, i = self.parse_vtp(vtp)
                if v is not None:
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
                    p_idx = body_node_map.get(p, ground_idx)
                    
                    nodes.append(Node(name=f"J_{joint['name']}", translation=[x*self.scale for x in joint['parent_offset']]))
                    j_idx = len(nodes)-1
                    if nodes[p_idx].children is None: nodes[p_idx].children = []
                    nodes[p_idx].children.append(j_idx)
                    
                    nodes.append(Node(name=f"Offset_{c}", translation=[-x*self.scale for x in joint['child_offset']]))
                    o_idx = len(nodes)-1
                    nodes[j_idx].children = [o_idx]
                    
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
            print("\nMapping Animation (Corrected Kinematics)...")
            anim = Animation(name="Motion")
            times = self.motion_data['data'][:, 0]
            t_bytes = times.tobytes()
            self.binary_blob.extend(t_bytes)
            gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(t_bytes), byteLength=len(t_bytes)))
            t_acc = Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(times), type=SCALAR, min=[float(times.min())], max=[float(times.max())])
            gltf.accessors.append(t_acc)
            t_idx = len(gltf.accessors)-1
            
            for joint in self.joints:
                j_name = joint['name']
                transforms = self.joint_transforms.get(j_name, [])
                if not transforms: continue
                
                # Find the Node index for this joint (J_name)
                # It's not stored in a map in this version, let's find it.
                # (Optimization: Store a map, but linear search is fine for <100 joints)
                j_node_idx = next((i for i, n in enumerate(nodes) if n.name == f"J_{j_name}"), None)
                if j_node_idx is None: continue

                # We calculate Quaternion and Translation for EVERY frame
                num_frames = len(times)
                quats = np.zeros((num_frames, 4), dtype=np.float32)
                quats[:, 3] = 1.0 # Identity (0,0,0,1)
                
                vecs = np.zeros((num_frames, 3), dtype=np.float32)
                
                has_rot = False
                has_trans = False

                # Process transforms IN ORDER
                for tf in transforms:
                    clean_name = normalize_name(tf['name'])
                    if clean_name not in self.clean_col_map: continue
                    
                    col_idx = self.clean_col_map[clean_name]
                    vals = self.motion_data['data'][:, col_idx]
                    
                    if tf['type'] == 'rotation':
                        has_rot = True
                        if self.mot_in_degrees: vals = np.deg2rad(vals)
                        # Create quaternion for this axis
                        q_step = axis_angle_to_quat(tf['axis'], vals)
                        # Intrinsic Multiplication: Q_new = Q_current * Q_step
                        quats = q_mult(quats, q_step)
                        
                    elif tf['type'] == 'translation':
                        has_trans = True
                        # Translations are additive in the parent frame usually, 
                        # but in CustomJoint they might be rotated?
                        # OpenSim CustomJoint: translation is usually applied *after* rotation? 
                        # Actually, SpatialTransform defines 3 rotations then 3 translations usually.
                        # If simple translation, just add.
                        if tf['axis'][0]: vecs[:,0] += vals * tf['axis'][0]
                        if tf['axis'][1]: vecs[:,1] += vals * tf['axis'][1]
                        if tf['axis'][2]: vecs[:,2] += vals * tf['axis'][2]

                if has_rot:
                    q_bytes = quats.tobytes()
                    self.binary_blob.extend(q_bytes)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(q_bytes), byteLength=len(q_bytes)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(quats), type=VEC4))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=j_node_idx, path="rotation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))
                
                if has_trans:
                    vecs *= self.scale
                    v_bytes = vecs.tobytes()
                    self.binary_blob.extend(v_bytes)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(v_bytes), byteLength=len(v_bytes)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(vecs), type=VEC3))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=j_node_idx, path="translation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))

            gltf.animations.append(anim)

        gltf.buffers = [Buffer(byteLength=len(self.binary_blob))]
        gltf.set_binary_blob(bytes(self.binary_blob))
        gltf.save_binary(self.output_path)
        print(f"\n✅ COMPLETE! Saved to {self.output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_fix.py file.osim [file.mot] [geom_dir] [out.glb]")
        sys.exit(1)
    osim, mot, geom, out = None, None, None, "skeleton.glb"
    for arg in sys.argv[1:]:
        if arg.endswith('.osim'): osim = arg
        elif arg.endswith('.mot') or arg.endswith('.sto'): mot = arg
        elif arg.endswith('.glb'): out = arg
        elif os.path.isdir(arg): geom = arg
    OpenSimConverter(osim, geom, mot, out).convert()