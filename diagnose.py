"""
OpenSim Diagnostic Tool - Helps debug XML parsing issues
"""

import xml.etree.ElementTree as ET
import sys

def diagnose_osim(osim_path):
    print(f"🔍 Diagnosing {osim_path}...\n")
    
    tree = ET.parse(osim_path)
    root = tree.getroot()
    
    print(f"Root tag: {root.tag}")
    print(f"Root attributes: {root.attrib}\n")
    
    # Check for namespace
    if '{' in root.tag:
        ns = root.tag.split('}')[0] + '}'
        print(f"⚠️  Namespace detected: {ns}\n")
    else:
        print("✓ No namespace\n")
    
    # Find all element types
    all_tags = set()
    for elem in root.iter():
        tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
        all_tags.add(tag)
    
    print(f"Found {len(all_tags)} unique element types:")
    relevant_tags = ['Body', 'CustomJoint', 'PinJoint', 'PhysicalOffsetFrame', 'Mesh', 'Coordinate']
    for tag in sorted(all_tags):
        marker = "✓" if tag in relevant_tags else " "
        print(f"  {marker} {tag}")
    
    print("\n" + "="*60)
    
    # Count important elements
    print("\n📊 Element counts:")
    print(f"  Bodies: {len(list(root.findall('.//{*}Body')))}")
    print(f"  CustomJoints: {len(list(root.findall('.//{*}CustomJoint')))}")
    print(f"  PinJoints: {len(list(root.findall('.//{*}PinJoint')))}")
    print(f"  WeldJoints: {len(list(root.findall('.//{*}WeldJoint')))}")
    print(f"  PhysicalOffsetFrames: {len(list(root.findall('.//{*}PhysicalOffsetFrame')))}")
    print(f"  Mesh elements: {len(list(root.findall('.//{*}Mesh')))}")
    print(f"  Coordinates: {len(list(root.findall('.//{*}Coordinate')))}")
    
    print("\n" + "="*60)
    
    # Show first Body structure
    print("\n📦 First Body structure:")
    body = root.find('.//{*}Body')
    if body:
        print(f"  Name: {body.get('name')}")
        print(f"  Tag: {body.tag}")
        print("\n  Child elements:")
        for child in body:
            child_tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
            print(f"    - {child_tag}")
            if child_tag == 'attached_geometry':
                for mesh in child:
                    mesh_tag = mesh.tag.split('}')[-1] if '}' in mesh.tag else mesh.tag
                    print(f"      - {mesh_tag}")
                    mesh_file = mesh.find('.//{*}mesh_file')
                    if mesh_file is not None and mesh_file.text:
                        print(f"        mesh_file: {mesh_file.text}")
    
    print("\n" + "="*60)
    
    # Show first Joint structure
    print("\n🔗 First CustomJoint structure:")
    joint = root.find('.//{*}CustomJoint')
    if joint:
        print(f"  Name: {joint.get('name')}")
        print(f"  Tag: {joint.tag}")
        print("\n  Key elements:")
        
        parent_frame = joint.find('.//{*}socket_parent_frame')
        if parent_frame is not None:
            print(f"    socket_parent_frame: {parent_frame.text}")
        
        child_frame = joint.find('.//{*}socket_child_frame')
        if child_frame is not None:
            print(f"    socket_child_frame: {child_frame.text}")
        
        frames = joint.find('.//{*}frames')
        if frames:
            print(f"    frames section found with {len(list(frames))} frames")
            for frame in list(frames)[:2]:
                frame_name = frame.get('name')
                print(f"      - {frame_name}")
    else:
        print("  ⚠️  No CustomJoint found!")
        
        # Try other joint types
        for jtype in ['PinJoint', 'WeldJoint', 'BallJoint', 'FreeJoint']:
            j = root.find(f'.//{{{root.tag.split("}")[0] + "}"}{jtype}' if '}' in root.tag else f'.//{jtype}')
            if j:
                print(f"\n  Found {jtype} instead: {j.get('name')}")
                break
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose.py model.osim")
        sys.exit(1)
    
    diagnose_osim(sys.argv[1])