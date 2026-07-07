# browser-opensim

Convert OpenSim musculoskeletal models into browser-ready 3D animations.

Takes an OpenSim model (`.osim`) + motion file (`.mot`/`.sto`) and produces a `.glb` file viewable in any WebGL browser. Also includes standalone Three.js HTML viewers for inspection.

## Quick start

```bash
pip install numpy pygltflib

# Convert a model with motion
python gem4_motion.py Rajagopal2015.osim sub_walk.mot Geometry/ output.glb
```

Open `index___.html` in a browser, load the `.glb`, and play the animation.

## Pipeline overview

```
Calibrated cameras → 3D pose estimation → TRC markers → OpenSim IK → MOT → GLB
```

| Step | Input | Output | Tool |
|------|-------|--------|------|
| 1. Capture | Video from calibrated cameras | 2D/3D keypoints | MediaPipe, OpenPose, or marker-based mocap |
| 2. Pose estimation | Video frames | `pose3d_smooth.json` (33 landmarks × 2914 frames) | MediaPipe Pose/Holistic |
| 3. Marker export | 3D landmarks | `.trc` file (33 OpenSim markers, mm units) | `trc_to_json.py` converts TRC ↔ JSON |
| 4. Inverse Kinematics | `.trc` + `.osim` | `.mot` file (joint angles in degrees) | **OpenSim desktop or Python API** (external) |
| 5. Web conversion | `.osim` + `.mot` | `.glb` binary | This repo's converters |

Steps 1–4 are external to this repo. This repo handles **step 5** and the web viewers.

## Camera calibration for precise tracking

To create `.mot` files from real motion capture:

1. **Calibrate cameras** — Use a checkerboard pattern with OpenCV or Qualisys/Vicon software to determine camera intrinsics and extrinsics. Multi-camera setups give accurate 3D triangulation.

2. **Run pose estimation** — MediaPipe Pose or Holistic detects 33 body landmarks per frame. Output is a JSON array of `[[x, y, z], ...]` per landmark per frame (meters, in the camera coordinate system).

3. **Map landmarks to markers** — Rename MediaPipe landmarks to OpenSim marker names (e.g., `nose`, `left_shoulder`, `right_hip`, etc.) and write as a `.trc` file. The included `trc_to_json.py` converts between TRC and JSON formats.

4. **Solve Inverse Kinematics** — In the OpenSim GUI or via the OpenSim Python API, load your `.osim` model with a marker set matching your TRC columns. Run the IK Tool to solve for joint angles at each frame. The output is a `.mot` file where columns are coordinate names (e.g., `knee_angle_r`, `hip_flexion_l`) and rows are time-stepped values.

5. **Convert to GLB** — This repo reads the `.mot` columns, maps them to the `.osim` joint coordinates via `normalize_name()` matching, and bakes the animation into a `.glb` file.

The example data files show this pipeline end-to-end:
- `pose3d_smooth.json` — raw MediaPipe 3D pose output (2914 frames, 33 landmarks)
- `pose3d_smooth_opensim_clean_fixed.trc` — mapped marker data
- `sub_walk.mot` — IK result with joint angles (2914 frames, 39 coordinates)
- `Rajagopal2015.osim` — full-body OpenSim model

## Converters

| Script | Best for |
|--------|----------|
| `gem4_motion.py` | CustomJoint models with coupled motion and spline functions |
| `osim_mot_to_gltf.py` | Models with XML namespaces; most robust parsing |
| `gem3-3drender.py` | Binary VTP meshes (requires VTK); adds debug cubes |
| `osim_2.py` | Models with LinearFunction/SimmSpline/MultiplierFunction |
| `gem.py` / `gem2.py` | Simple models without offsets or orientation |

All share the same CLI — args are positional, auto-detected by extension:

```
python <converter>.py model.osim [motion.mot] [Geometry/] [output.glb]
```

## Web viewers

Serve any `.glb` output with these standalone HTML files (no build step, Three.js via CDN):

| File | What it shows |
|------|---------------|
| `index___.html` | Basic animation player with play/pause/speed |
| `index3.html` | Joint angle panel: reads `J_*` node rotations in degrees |
| `index4.html` | Raw data panel: reads `asset.extras.osimMotionData` from GLB |
| `index.html` | Marker-based viewer: loads JSON marker trajectories |
| `index2.html` | IK retargeting: loads TRC + GLB, runs FABRIK solver |

## Coordinate system

OpenSim (Y-up, X-forward, Z-right) → glTF (Y-up, Z-forward, X-right) via a +90° Y rotation (`WorldCorrection` node: `[0, 0.7071, 0, 0.7071]`).

## Dependencies

```
pip install numpy pygltflib
pip install vtk   # only for gem3-3drender.py (binary VTP files)
```

## Data files

- `Geometry/*.vtp` — body mesh files
- `Rajagopal2015.osim`, `Rajagopal2016_sc.osim` — OpenSim models
- `sub_walk.mot`, `sub_walk.trc` — walking trial (2914 frames)
- `pose3d_smooth.json` — raw MediaPipe pose output
- `pose3d_smooth_opensim_clean_fixed.trc` — TRC marker file derived from pose
- `output.glb`, `skeleton.glb` — sample converter output

## MOT format

MOT files are whitespace-delimited text with a header ending at `endheader`:

```
inDegrees=yes
endheader
time  pelvis_tilt  pelvis_list  ...
0.0   0.0          0.0          ...
```

Columns are matched to OSIM coordinates via `normalize_name()` — strips path prefixes (e.g., `/jointset/hpf/knee_angle_value` → `knee_angle`) and `_value`/`.value` suffixes, then lowercases. Rotational coordinates are auto-converted from degrees to radians; translational coordinates stay in meters.
