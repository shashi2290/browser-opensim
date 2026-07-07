import numpy as np
from pygltflib import *
import xml.etree.ElementTree as ET
import os
import sys

# --- NEW: Import VTK for Binary Mesh Support ---
try:
    import vtk
    from vtk.util import numpy_support
    HAS_VTK = True
except ImportError:
    HAS_VTK = False
    print("❌ ERROR: 'vtk' library not found. Please run: pip install vtk")
    sys.exit(1)

# --- CONSTANTS ---
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
FLOAT = 5126
UNSIGNED_INT = 5125
SCALAR = "SCALAR"
VEC3 = "VEC3"
VEC4 = "VEC4"

# --- MATH HELPERS ---
def q_mult(q1, q2):
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack((x, y, z, w), axis=1)

def euler_to_quat(euler):
    cx, sx = np.cos(euler[0]*0.5), np.sin(euler[0]*0.5)
    cy, sy = np.cos(euler[1]*0.5), np.sin(euler[1]*0.5)
    cz, sz = np.cos(euler[2]*0.5), np.sin(euler[2]*0.5)
    w = cx*cy*cz + sx*sy*sz
    x = sx*cy*cz - cx*sy*sz
    y = cx*sy*cz + sx*cy*sz
    z = cx*cy*sz - sx*sy*cz
    return np.array([x, y, z, w], dtype=np.float32)

def axis_angle_to_quat(axis, angle_rad):
    if axis.ndim == 1: axis = axis[np.newaxis, :]
    angle_rad = angle_rad[:, np.newaxis]
    s = np.sin(angle_rad / 2.0)
    return np.concatenate((axis * s, np.cos(angle_rad / 2.0)), axis=-1)

def invert_transform(pos, rot_quat):
    q_inv = np.array([-rot_quat[0], -rot_quat[1], -rot_quat[2], rot_quat[3]], dtype=np.float32)
    p_neg = -np.array(pos)
    q_vec = q_inv[:3]; w = q_inv[3]
    t = 2.0 * np.cross(q_vec, p_neg)
    p_inv = p_neg + w * t + np.cross(q_vec, t)
    return p_inv, q_inv

def normalize_name(name):
    if not name: return ""
    base = name.split('/')[-1]
    if base.endswith('_value'): base = base[:-6]
    if base.endswith('.value'): base = base[:-6]
    return base.lower()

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
        self.joint_transforms = {} 
        self.motion_data = None
        self.mot_in_degrees = True 

    def parse_osim(self):
        if not os.path.exists(self.osim_path):
            print(f"Error: {self.osim_path} not found"); sys.exit(1)
        tree = ET.parse(self.osim_path)
        root = tree.getroot()
        print(f"Parsing OSIM: {os.path.basename(self.osim_path)}")
        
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

        for frame in root.iter('PhysicalOffsetFrame'):
            self._parse_frame(frame)
        
        for joint in root.findall('.//CustomJoint'):
            frames = joint.find('frames')
            if frames:
                for f in frames.findall('PhysicalOffsetFrame'): self._parse_frame(f)

        for j_type in ['CustomJoint', 'PinJoint', 'WeldJoint', 'UniversalJoint', 'BallJoint', 'FreeJoint']:
            for joint in root.iter(j_type):
                self._parse_joint(joint, j_type)
                
        print(f"  ✓ Bodies: {len(self.bodies)}")
        print(f"  ✓ Joints: {len(self.joints)}")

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

        rot = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        ori = frame_elem.find('orientation')
        if ori is not None and ori.text:
            try: rot = np.array([float(x) for x in ori.text.split()], dtype=np.float32)
            except: pass

        self.frames[name] = {'parent_body': parent_body, 'translation': trans, 'rotation': rot}

    def _parse_joint(self, joint, j_type):
        name = joint.get('name')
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
            'parent_offset_t': p_info.get('translation', np.array([0,0,0], dtype=np.float32)),
            'parent_offset_r': p_info.get('rotation', np.array([0,0,0], dtype=np.float32)),
            'child_offset_t': c_info.get('translation', np.array([0,0,0], dtype=np.float32)),
            'child_offset_r': c_info.get('rotation', np.array([0,0,0], dtype=np.float32))
        })
        
        ordered_transforms = []
        if j_type == 'CustomJoint':
            spatial = joint.find('SpatialTransform')
            if spatial:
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
                            ordered_transforms.append({'type': 'rotation', 'name': c_name, 'axis': np.array(axis_vec, dtype=np.float32)})
                for axis_name in ['translation1', 'translation2', 'translation3']:
                    tf_axis = spatial.find(f"TransformAxis[@name='{axis_name}']")
                    if tf_axis is not None:
                        coords_elem = tf_axis.find('coordinates')
                        axis_elem = tf_axis.find('axis')
                        if coords_elem is not None and coords_elem.text:
                            c_name = coords_elem.text.strip()
                            axis_vec = [0,0,0]
                            if axis_elem is not None and axis_elem.text:
                                axis_vec = [float(x) for x in axis_elem.text.split()]
                            ordered_transforms.append({'type': 'translation', 'name': c_name, 'axis': np.array(axis_vec, dtype=np.float32)})
        else:
            coords = joint.find('coordinates')
            if coords:
                for coord in coords.findall('Coordinate'):
                    c_name = coord.get('name')
                    axis = [0,0,1]; ax_elem = coord.find('axis')
                    if ax_elem is not None: axis = [float(x) for x in ax_elem.text.split()]
                    mt = coord.find('motion_type')
                    m_type = 'rotation'
                    if mt is not None and 'translation' in mt.text: m_type = 'translation'
                    ordered_transforms.append({'type': m_type, 'name': c_name, 'axis': np.array(axis, dtype=np.float32)})

        self.joint_transforms[name] = ordered_transforms

    # --- FIX: ROBUST VTP PARSER USING VTK ---
    def parse_vtp(self, vtp_file):
        paths = [
            os.path.join(self.geometry_path, vtp_file),
            os.path.join(os.path.dirname(self.osim_path), vtp_file),
            os.path.join(os.path.dirname(self.osim_path), 'Geometry', vtp_file)
        ]
        fp = next((p for p in paths if os.path.exists(p)), None)
        
        if not fp: 
            print(f"    ⚠️ Missing: {vtp_file}")
            return None, None
        
        try:
            # Use VTK to read binary/compressed files
            reader = vtk.vtkXMLPolyDataReader()
            reader.SetFileName(fp)
            reader.Update()
            polydata = reader.GetOutput()
            
            # Extract Vertices
            points = polydata.GetPoints()
            if not points: return None, None
            v = numpy_support.vtk_to_numpy(points.GetData())
            v = v.astype(np.float32) * self.scale
            
            # Extract Indices (Triangles)
            polys = polydata.GetPolys()
            poly_data = numpy_support.vtk_to_numpy(polys.GetData())
            
            # VTK indices array format: [n, i1, i2, ... n, j1, j2, ...]
            # We assume triangulated mesh (n=3)
            # Reshape to Nx4 and drop first column (the count)
            try:
                # This works if mesh is purely triangles
                idx = poly_data.reshape(-1, 4)[:, 1:].flatten().astype(np.uint32)
            except:
                # If mixed topology or strips, we need a triangulate filter
                tri = vtk.vtkTriangleFilter()
                tri.SetInputData(polydata)
                tri.Update()
                polydata_tri = tri.GetOutput()
                polys = polydata_tri.GetPolys()
                poly_data = numpy_support.vtk_to_numpy(polys.GetData())
                idx = poly_data.reshape(-1, 4)[:, 1:].flatten().astype(np.uint32)
                # Re-fetch vertices in case triangulation changed point count (rare but possible)
                v = numpy_support.vtk_to_numpy(polydata_tri.GetPoints().GetData()).astype(np.float32) * self.scale

            print(f"    ✓ Loaded: {vtp_file} ({len(v)} verts)")
            return v, idx
            
        except Exception as e:
            print(f"    ✗ VTK Error {vtp_file}: {e}")
            return None, None

    def add_debug_box(self, gltf):
        v = np.array([
            [-0.05,-0.05,-0.05], [0.05,-0.05,-0.05], [0.05,0.05,-0.05], [-0.05,0.05,-0.05],
            [-0.05,-0.05,0.05], [0.05,-0.05,0.05], [0.05,0.05,0.05], [-0.05,0.05,0.05]
        ], dtype=np.float32)
        i = np.array([
            0,1,2, 0,2,3, 4,5,6, 4,6,7, 0,4,7, 0,7,3,
            1,5,6, 1,6,2, 0,1,5, 0,5,4, 3,2,6, 3,6,7
        ], dtype=np.uint32)
        
        v_off = len(self.binary_blob); self.binary_blob.extend(v.tobytes())
        i_off = len(self.binary_blob); self.binary_blob.extend(i.tobytes())
        
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=v_off, byteLength=len(v.tobytes()), target=ARRAY_BUFFER))
        v_idx = len(gltf.bufferViews) - 1
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=i_off, byteLength=len(i.tobytes()), target=ELEMENT_ARRAY_BUFFER))
        i_idx = len(gltf.bufferViews) - 1
        
        gltf.accessors.append(Accessor(bufferView=v_idx, componentType=FLOAT, count=len(v), type=VEC3, min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist()))
        gltf.accessors.append(Accessor(bufferView=i_idx, componentType=UNSIGNED_INT, count=len(i), type=SCALAR))
        return len(gltf.accessors)-2, len(gltf.accessors)-1

    def parse_mot(self):
        if not self.mot_path or not os.path.exists(self.mot_path): return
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
        except: pass

    def convert(self):
        self.parse_osim()
        self.parse_mot()
        
        gltf = GLTF2()
        gltf.scene = 0
        scene = Scene(nodes=[])
        gltf.scenes.append(scene)
        
        gltf.materials.append(Material(name="BoneMat", doubleSided=True, pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=[0.9, 0.9, 0.8, 1.0], roughnessFactor=0.8)))
        mat_idx = 0
        
        if self.motion_data:
            gltf.asset.extras = {"osimMotionData": {"column_names": self.motion_data['names'], "rows": self.motion_data['data'].tolist()}}

        nodes = []
        # 1. World Root
        nodes.append(Node(name="WorldCorrection", rotation=[0.0, 0.70710678, 0.0, 0.70710678]))
        root_idx = 0; scene.nodes.append(root_idx)
        # 2. Ground
        nodes.append(Node(name="ground"))
        ground_idx = len(nodes) - 1; nodes[root_idx].children = [ground_idx]
        body_node_map = {'ground': ground_idx, '/ground': ground_idx}
        
        # 3. Geometry
        geom_node_indices = {}
        print("\nBuilding Meshes...")
        debug_v, debug_i = self.add_debug_box(gltf)
        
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
                    primitives.append(Primitive(attributes=Attributes(POSITION=len(gltf.accessors)-2), indices=len(gltf.accessors)-1, material=mat_idx))

            if not primitives:
                print(f"  [Fallback] Adding debug cube for: {name}")
                primitives.append(Primitive(attributes=Attributes(POSITION=debug_v), indices=debug_i, material=mat_idx))

            if primitives:
                gltf.meshes.append(Mesh(primitives=primitives))
                geom_node_indices[name] = len(gltf.meshes) - 1

        # 4. Hierarchy
        print("Building Hierarchy...")
        processed = set(['ground', '/ground'])
        if 'ground' in geom_node_indices:
            nodes.append(Node(name="Geom_ground", mesh=geom_node_indices['ground']))
            nodes[ground_idx].children = [len(nodes)-1]

        iters = 0; joint_anim_map = {}
        while len(processed) < len(self.bodies)+1 and iters < 50:
            iters += 1
            for joint in self.joints:
                p, c = joint['parent'], joint['child']
                if p in processed and c not in processed:
                    p_idx = body_node_map.get(p, ground_idx)
                    p_off_q = euler_to_quat(joint['parent_offset_r'])
                    nodes.append(Node(name=f"PO_{joint['name']}", translation=[x*self.scale for x in joint['parent_offset_t']], rotation=p_off_q.tolist()))
                    po_idx = len(nodes)-1
                    if nodes[p_idx].children is None: nodes[p_idx].children = []
                    nodes[p_idx].children.append(po_idx)
                    
                    nodes.append(Node(name=f"J_{joint['name']}"))
                    anim_idx = len(nodes)-1; nodes[po_idx].children = [anim_idx]
                    joint_anim_map[joint['name']] = anim_idx
                    
                    c_off_t = joint['child_offset_t'] * self.scale
                    inv_t, inv_q = invert_transform(c_off_t, euler_to_quat(joint['child_offset_r']))
                    nodes.append(Node(name=f"CO_{c}", translation=inv_t.tolist(), rotation=inv_q.tolist()))
                    co_idx = len(nodes)-1; nodes[anim_idx].children = [co_idx]
                    
                    if c in geom_node_indices:
                        nodes.append(Node(name=f"Geom_{c}", mesh=geom_node_indices[c]))
                        nodes[co_idx].children = [len(nodes)-1]
                    
                    body_node_map[c] = co_idx; processed.add(c)
        
        gltf.nodes = nodes

        # 5. Animation
        if self.motion_data:
            print("Mapping Animation...")
            anim = Animation(name="Motion")
            times = self.motion_data['data'][:, 0]
            t_bytes = times.tobytes(); self.binary_blob.extend(t_bytes)
            gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(t_bytes), byteLength=len(t_bytes)))
            t_acc = Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(times), type=SCALAR, min=[float(times.min())], max=[float(times.max())])
            gltf.accessors.append(t_acc); t_idx = len(gltf.accessors)-1
            
            for joint_name, anim_idx in joint_anim_map.items():
                transforms = self.joint_transforms.get(joint_name, [])
                if not transforms: continue
                num_frames = len(times)
                quats = np.zeros((num_frames, 4), dtype=np.float32); quats[:, 3] = 1.0
                vecs = np.zeros((num_frames, 3), dtype=np.float32)
                has_rot, has_trans = False, False

                for tf in transforms:
                    clean_name = normalize_name(tf['name'])
                    if clean_name not in self.clean_col_map: continue
                    vals = self.motion_data['data'][:, self.clean_col_map[clean_name]]
                    if tf['type'] == 'rotation':
                        has_rot = True
                        if self.mot_in_degrees: vals = np.deg2rad(vals)
                        quats = q_mult(quats, axis_angle_to_quat(tf['axis'], vals))
                    elif tf['type'] == 'translation':
                        has_trans = True
                        for k in range(3): vecs[:,k] += vals * tf['axis'][k]

                if has_rot:
                    b = quats.tobytes(); self.binary_blob.extend(b)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(b), byteLength=len(b)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(quats), type=VEC4))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=anim_idx, path="rotation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))
                if has_trans:
                    vecs *= self.scale
                    b = vecs.tobytes(); self.binary_blob.extend(b)
                    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(self.binary_blob)-len(b), byteLength=len(b)))
                    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1, componentType=FLOAT, count=len(vecs), type=VEC3))
                    anim.channels.append(AnimationChannel(sampler=len(anim.samplers), target=AnimationChannelTarget(node=anim_idx, path="translation")))
                    anim.samplers.append(AnimationSampler(input=t_idx, output=len(gltf.accessors)-1))

            gltf.animations.append(anim)

        gltf.buffers = [Buffer(byteLength=len(self.binary_blob))]
        gltf.set_binary_blob(bytes(self.binary_blob))
        gltf.save_binary(self.output_path)
        print(f"\n✅ COMPLETE! Saved to {self.output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python convert_vtk.py file.osim [file.mot] [geom_dir] [out.glb]")
        sys.exit(1)
    osim, mot, geom, out = None, None, None, "skeleton.glb"
    for arg in sys.argv[1:]:
        if arg.endswith('.osim'): osim = arg
        elif arg.endswith('.mot') or arg.endswith('.sto'): mot = arg
        elif arg.endswith('.glb'): out = arg
        elif os.path.isdir(arg): geom = arg
    OpenSimConverter(osim, geom, mot, out).convert()