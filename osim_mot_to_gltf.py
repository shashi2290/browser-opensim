import numpy as np
from pygltflib import *
import xml.etree.ElementTree as ET
import os
import sys
import re

# --- MATH HELPERS (ROBUST) ---
def q_mult(q1, q2):
    # Hamiltonian product: q1 * q2
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.stack((x, y, z, w), axis=1)

def q_normalize(q):
    # Safe normalization to prevent NaN
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0 # Prevent div by zero
    return q / norm

def q_inv(q):
    # Inverse of unit quaternion
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float32)

def axis_angle_to_quat(axis, angle_rad):
    # --- FIX: BROADCASTING & SHAPE SAFETY ---
    # Ensure input is array
    if np.isscalar(angle_rad): 
        angle_rad = np.array([angle_rad])
    
    # Ensure axis is (N, 3) or (1, 3)
    axis = np.array(axis, dtype=np.float32)
    if axis.ndim == 1: 
        axis = axis[np.newaxis, :]
    
    # Calculate norms
    norm = np.linalg.norm(axis, axis=1, keepdims=True)
    
    # Identify valid axes (non-zero)
    valid_mask = (norm > 1e-8).flatten()
    
    # Initialize output as Identity Quaternions [0, 0, 0, 1]
    quats = np.zeros((len(angle_rad), 4), dtype=np.float32)
    quats[:, 3] = 1.0 
    
    if np.any(valid_mask):
        # Handle case where 1 axis is provided for N frames (Broadcasting)
        if len(axis) == 1 and len(angle_rad) > 1:
            # Repeat the single axis N times
            valid_axes = np.tile(axis, (len(angle_rad), 1))
            valid_norms = np.tile(norm, (len(angle_rad), 1))
            # The mask must now be all True because the single axis was valid
            local_mask = np.ones(len(angle_rad), dtype=bool) if valid_mask[0] else np.zeros(len(angle_rad), dtype=bool)
        else:
            valid_axes = axis
            valid_norms = norm
            local_mask = valid_mask

        # Select only valid frames to compute
        unit_axes = valid_axes[local_mask] / valid_norms[local_mask]
        
        # Get angles for valid frames
        angles = angle_rad[local_mask]
        
        # Calculate Sin/Cos
        s = np.sin(angles / 2.0)
        c = np.cos(angles / 2.0)
        
        # --- FIX: RESHAPE s FOR BROADCASTING (N,) -> (N, 1) ---
        s = s.reshape(-1, 1)
        
        # Compute Quaternion components
        quats[local_mask, 0:3] = unit_axes * s
        quats[local_mask, 3] = c.flatten()
        
    return quats

def euler_to_quat(euler_rad):
    # OpenSim Body-Fixed X-Y-Z
    x, y, z = euler_rad[0], euler_rad[1], euler_rad[2]
    cx, sx = np.cos(x/2), np.sin(x/2)
    cy, sy = np.cos(y/2), np.sin(y/2)
    cz, sz = np.cos(z/2), np.sin(z/2)
    w = cx*cy*cz - sx*sy*sz
    qx = sx*cy*cz + cx*sy*sz
    qy = cx*sy*cz - sx*cy*sz
    qz = cx*cy*sz + sx*sy*cz
    return np.array([qx, qy, qz, w], dtype=np.float32)

def normalize_name(name):
    if not name: return ""
    base = name.strip()
    for suffix in ['_value', '.value']:
        if base.endswith(suffix): 
            base = base[:-len(suffix)]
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
        self.joints = []      
        self.joint_transforms = {} 
        self.motion_data = None
        self.mot_in_degrees = True 
        self.clean_col_map = {}

    def parse_osim(self):
        if not os.path.exists(self.osim_path):
            print(f"Error: {self.osim_path} not found"); sys.exit(1)
        
        try:
            with open(self.osim_path, 'r', encoding='utf-8') as f:
                xml_content = f.read()
            # Strip namespaces
            xml_content = re.sub(r'\sxmlns="[^"]+"', '', xml_content, count=1)
            root = ET.fromstring(xml_content)
        except Exception as e:
            print(f"Error reading OSIM: {e}")
            sys.exit(1)
            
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

        for j_type in ['CustomJoint', 'PinJoint', 'WeldJoint', 'UniversalJoint', 'BallJoint', 'FreeJoint']:
            for joint in root.iter(j_type):
                self._parse_joint(joint, j_type)

    def _parse_frame_element(self, frame_elem):
        name = frame_elem.get('name')
        parent_body = None
        sp = frame_elem.find('socket_parent')
        if sp is not None and sp.text: 
            parent_body = sp.text.strip().split('/')[-1]
        
        trans = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        tr = frame_elem.find('translation')
        if tr is not None and tr.text: 
            try: trans = np.array([float(x) for x in tr.text.split()], dtype=np.float32)
            except: pass
            
        orient = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        ort = frame_elem.find('orientation')
        if ort is not None and ort.text:
            try: orient = np.array([float(x) for x in ort.text.split()], dtype=np.float32)
            except: pass
            
        return name, {'parent_body': parent_body, 'translation': trans, 'orientation': orient}

    def _parse_joint(self, joint, j_type):
        name = joint.get('name')
        
        local_frames = {}
        frames_elem = joint.find('frames')
        if frames_elem is not None:
            for f in frames_elem.findall('PhysicalOffsetFrame'):
                fname, fdata = self._parse_frame_element(f)
                if fname: local_frames[fname] = fdata

        spf = joint.find('socket_parent_frame')
        scf = joint.find('socket_child_frame')
        if spf is None or scf is None: return

        def resolve_frame(socket_text):
            short_name = socket_text.strip().split('/')[-1]
            if short_name in local_frames: return local_frames[short_name]
            return {'parent_body': short_name, 'translation': np.zeros(3), 'orientation': np.zeros(3)}

        p_info = resolve_frame(spf.text.strip())
        c_info = resolve_frame(scf.text.strip())
        
        self.joints.append({
            'name': name,
            'parent': p_info.get('parent_body'),
            'child': c_info.get('parent_body'),
            'parent_offset': p_info.get('translation'),
            'parent_orient': p_info.get('orientation'),
            'child_offset': c_info.get('translation'),
            'child_orient': c_info.get('orientation')
        })
        
        ordered_transforms = []
        if j_type == 'CustomJoint':
            spatial = joint.find('SpatialTransform')
            if spatial:
                for axis_name in ['rotation1', 'rotation2', 'rotation3']:
                    self._parse_transform_axis(spatial, axis_name, 'rotation', ordered_transforms)
                for axis_name in ['translation1', 'translation2', 'translation3']:
                    self._parse_transform_axis(spatial, axis_name, 'translation', ordered_transforms)
        else:
            coords = joint.find('coordinates')
            if coords:
                for coord in coords.findall('Coordinate'):
                    c_name = coord.get('name')
                    axis = [0,0,1]
                    ax_elem = coord.find('axis')
                    if ax_elem is not None: axis = [float(x) for x in ax_elem.text.split()]
                    mt = coord.find('motion_type')
                    m_type = 'rotation'
                    if mt is not None and 'translation' in mt.text: m_type = 'translation'
                    ordered_transforms.append({
                        'type': m_type, 'name': c_name, 
                        'axis': np.array(axis, dtype=np.float32), 
                        'function': {'type': 'linear', 'coeffs': [1.0, 0.0]}
                    })

        self.joint_transforms[name] = ordered_transforms

    def _parse_transform_axis(self, spatial, axis_name, transform_type, ordered_transforms):
        tf_axis = spatial.find(f"TransformAxis[@name='{axis_name}']")
        if tf_axis is None: return

        coords_elem = tf_axis.find('coordinates')
        axis_elem = tf_axis.find('axis')
        
        axis_vec = [1,0,0] if transform_type == 'rotation' else [0,0,0]
        if axis_elem is not None and axis_elem.text:
            try: axis_vec = [float(x) for x in axis_elem.text.split()]
            except: pass
        
        coord_name = None
        if coords_elem is not None and coords_elem.text:
            coord_name = coords_elem.text.strip()

        func_data = {'type': 'constant', 'value': 0.0}
        known_types = ['LinearFunction', 'SimmSpline', 'NaturalCubicSpline', 'Constant', 'MultiplierFunction']
        found_func_elem = None
        found_type = None

        def get_tag(elem): return elem.tag.split('}')[-1]

        for child in tf_axis:
            tag = get_tag(child)
            if tag in known_types: found_func_elem = child; found_type = tag; break
        
        if found_func_elem is None:
            wrapper = tf_axis.find('function')
            if wrapper is not None:
                for child in wrapper:
                    tag = get_tag(child)
                    if tag in known_types: found_func_elem = child; found_type = tag; break
        
        if found_func_elem is not None:
            if found_type == 'LinearFunction':
                coeffs = found_func_elem.find('coefficients')
                if coeffs is not None and coeffs.text:
                    try: 
                        vals = [float(x) for x in coeffs.text.split()]
                        func_data = {'type': 'linear', 'coeffs': vals}
                    except: pass
            elif found_type in ['SimmSpline', 'NaturalCubicSpline']:
                x_elem = found_func_elem.find('x')
                y_elem = found_func_elem.find('y')
                if x_elem is not None and y_elem is not None:
                    try:
                        x_vals = np.array([float(x) for x in x_elem.text.split()], dtype=np.float32)
                        y_vals = np.array([float(y) for y in y_elem.text.split()], dtype=np.float32)
                        func_data = {'type': 'spline', 'x': x_vals, 'y': y_vals}
                    except: pass
            elif found_type == 'Constant':
                val = found_func_elem.find('value')
                if val is not None and val.text:
                    try: func_data = {'type': 'constant', 'value': float(val.text)}
                    except: pass
            elif found_type == 'MultiplierFunction':
                 scale_elem = found_func_elem.find('scale')
                 if scale_elem is not None and scale_elem.text:
                    func_data = {'type': 'linear', 'coeffs': [float(scale_elem.text), 0.0]}

        ordered_transforms.append({
            'type': transform_type,
            'name': coord_name,
            'axis': np.array(axis_vec, dtype=np.float32),
            'function': func_data
        })

    def evaluate_function(self, func_data, input_vals):
        res = np.zeros_like(input_vals)
        try:
            if func_data['type'] == 'linear':
                slope = func_data['coeffs'][0] if len(func_data['coeffs']) > 0 else 1.0
                intercept = func_data['coeffs'][1] if len(func_data['coeffs']) > 1 else 0.0
                res = input_vals * slope + intercept
            elif func_data['type'] == 'spline':
                res = np.interp(input_vals, func_data['x'], func_data['y'])
            elif func_data['type'] == 'constant':
                res = np.full_like(input_vals, func_data['value'])
        except:
            pass
        return np.nan_to_num(res, nan=0.0)

    def parse_vtp(self, vtp_file):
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

        nodes = []
        nodes.append(Node(name="WorldCorrection", rotation=[0.0, 0.70710678, 0.0, 0.70710678]))
        root_idx = 0
        scene.nodes.append(root_idx)
        
        nodes.append(Node(name="ground"))
        ground_idx = len(nodes) - 1
        nodes[root_idx].children = [ground_idx]
        
        body_node_map = {'ground': ground_idx, '/ground': ground_idx}
        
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
            
            if primitives:
                gltf.meshes.append(Mesh(primitives=primitives))
                nodes.append(Node(name=f"Geom_{name}", mesh=len(gltf.meshes)-1))
                geom_node_indices[name] = len(nodes) - 1

        print("Building Hierarchy...")
        processed = set(['ground', '/ground'])
        iters = 0
        while len(processed) < len(self.bodies)+1 and iters < 50:
            iters += 1
            for joint in self.joints:
                p, c = joint['parent'], joint['child']
                if p in processed and c not in processed:
                    p_idx = body_node_map.get(p, ground_idx)
                    
                    p_quat = euler_to_quat(joint['parent_orient'])
                    nodes.append(Node(name=f"F_Parent_{joint['name']}", translation=[x*self.scale for x in joint['parent_offset']], rotation=p_quat.tolist()))
                    frame_p_idx = len(nodes)-1
                    if nodes[p_idx].children is None: nodes[p_idx].children = []
                    nodes[p_idx].children.append(frame_p_idx)
                    
                    nodes.append(Node(name=f"J_{joint['name']}"))
                    j_idx = len(nodes)-1
                    nodes[frame_p_idx].children = [j_idx]
                    
                    c_quat = euler_to_quat(joint['child_orient'])
                    c_quat_inv = q_inv(c_quat)
                    nodes.append(Node(name=f"F_Child_InvRot_{joint['name']}", rotation=c_quat_inv.tolist()))
                    inv_rot_idx = len(nodes)-1
                    nodes[j_idx].children = [inv_rot_idx]
                    
                    nodes.append(Node(name=f"F_Child_InvTrans_{joint['name']}", translation=[-x*self.scale for x in joint['child_offset']]))
                    inv_trans_idx = len(nodes)-1
                    nodes[inv_rot_idx].children = [inv_trans_idx]
                    
                    g_idx = geom_node_indices.get(c)
                    if g_idx: nodes[inv_trans_idx].children = [g_idx]
                    body_node_map[c] = inv_trans_idx
                    processed.add(c)
        gltf.nodes = nodes

        if self.motion_data:
            print("\nMapping Animation...")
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
                
                j_node_idx = next((i for i, n in enumerate(nodes) if n.name == f"J_{j_name}"), None)
                if j_node_idx is None: continue

                num_frames = len(times)
                quats = np.zeros((num_frames, 4), dtype=np.float32)
                quats[:, 3] = 1.0 
                vecs = np.zeros((num_frames, 3), dtype=np.float32)
                
                has_rot = False
                has_trans = False

                for tf in transforms:
                    vals = np.zeros(num_frames, dtype=np.float32)
                    col_idx = -1
                    if tf['name']:
                        clean_name = normalize_name(tf['name'])
                        if clean_name in self.clean_col_map:
                            col_idx = self.clean_col_map[clean_name]
                        elif clean_name.endswith('_beta'): 
                            base_name = clean_name.replace('_beta', '')
                            if base_name in self.clean_col_map: col_idx = self.clean_col_map[base_name]

                        if col_idx >= 0:
                            vals = self.motion_data['data'][:, col_idx]
                            if self.mot_in_degrees: vals = np.deg2rad(vals)

                    computed_vals = self.evaluate_function(tf['function'], vals)

                    if tf['type'] == 'rotation':
                        has_rot = True
                        q_step = axis_angle_to_quat(tf['axis'], computed_vals)
                        quats = q_mult(quats, q_step)
                        quats = q_normalize(quats) 
                        
                    elif tf['type'] == 'translation':
                        has_trans = True
                        if tf['axis'][0]: vecs[:,0] += computed_vals * tf['axis'][0]
                        if tf['axis'][1]: vecs[:,1] += computed_vals * tf['axis'][1]
                        if tf['axis'][2]: vecs[:,2] += computed_vals * tf['axis'][2]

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
        print("Usage: python convert_final_v4.py file.osim [file.mot] [geom_dir] [out.glb]")
        sys.exit(1)
    osim, mot, geom, out = None, None, None, "skeleton.glb"
    for arg in sys.argv[1:]:
        if arg.endswith('.osim'): osim = arg
        elif arg.endswith('.mot') or arg.endswith('.sto'): mot = arg
        elif arg.endswith('.glb'): out = arg
        elif os.path.isdir(arg): geom = arg
    OpenSimConverter(osim, geom, mot, out).convert()