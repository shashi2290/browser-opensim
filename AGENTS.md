# browser-opensim — Agent Guide

## Project overview

Converts OpenSim musculoskeletal models (`.osim` + `.mot`/`.sto` motion files) into glTF Binary (`.glb`) files for browser viewing. Also includes standalone Three.js HTML viewers.

## Key scripts

| Script | Description |
|--------|-------------|
| `gem4_motion.py` | **Most advanced converter** — handles coupled motion, function parsing (LinearFunction, SimmSpline, etc.), coordinate type detection |
| `gem3-3drender.py` | Uses VTK for binary VTP mesh parsing; adds debug fallback cubes for missing meshes |
| `osim_mot_to_gltf.py` | Namespace-stripped XML parsing, NaN-safe quaternion normalization, most robust |
| `osim_2.py` | Mature variant with full function evaluation (linear/spline/constant/MultiplierFunction) |
| `gem2.py` | Earlier converter, simpler animation pipeline |
| `gem.py` | Initial prototype |
| `gem_test.py` | Experimental branch with coupled motion detection |
| `trc_to_json.py` | Converts TRC marker files to JSON |
| `diagnose.py` | Debugs OSIM XML parsing issues |

**Use `gem4_motion.py` or `osim_mot_to_gltf.py` for new work** — they have the most fixes.

## CLI usage (all converters)

```
python gem4_motion.py model.osim [motion.mot] [Geometry/] [output.glb]
```

Args are positional and auto-detected by extension — any order. `.sto` files also accepted as motion.

## Dependencies

```
pip install numpy pygltflib
# VTK required only for binary VTP files (gem3-3drender.py):
pip install vtk
```

## File formats — critical details

- **MOT/STO**: Text with header section ending at `endheader`. Check `inDegrees=yes`/`inDegrees=no` in header — converters auto-detect. Columns are whitespace-separated.
- **VTP**: XML-based mesh (text VTK format). Binary VTP needs `vtk` Python package.
- **OSIM**: OpenSim XML. All converters use `xml.etree.ElementTree`; `osim_mot_to_gltf.py` strips XML namespaces for robust parsing.
- **Column matching**: `normalize_name()` strips path prefixes (e.g. `/jointset/hpf/knee_angle_value` → `knee_angle`) and `_value`/`.value` suffixes, then lowercases.

## Coordinate system

OpenSim: Y-up, X-forward, Z-right
glTF/Three.js: Y-up, Z-forward, X-right

Converters apply a +90° Y-axis rotation (`[0, 0.7071, 0, 0.7071]`) as `WorldCorrection` root node.

## Scene hierarchy (glTF output)

```
WorldCorrection (rotation Y+90°)
  └─ ground
      └─ PO_{joint} (parent offset)
          └─ J_{joint} (animation target — rotation/translation channels)
              └─ CO_{child} (child offset inverse)
                  └─ Geom_{body} (mesh)
```

## Web viewers

All HTML files are standalone — serve with any HTTP server, no build step. Three.js loaded from CDN.

| File | Purpose |
|------|---------|
| `index___.html` | Simple GLB viewer with play/pause, speed control |
| `index3.html` | Joint angle data panel via `updateDataPanel()` reads `J_*` nodes |
| `index4.html` | Reads `asset.extras.osimMotionData` from GLB for full data panel |
| `index.html` | Marker motion capture viewer (markerview JSON format) |
| `index2.html` | IK motion retargeting from TRC to GLB skeleton |

## Data files

- `Geometry/*.vtp` — mesh files referenced by OSIM models
- `*.osim` — OpenSim model definitions (Rajagopal2015, Rajagopal2016)
- `*.mot`, `*.sto` — motion/state files
- `*.trc` — marker trajectory files
- `*.json` — processed marker data (for index.html viewer)

## Common pitfalls

- Missing geometry files cause silent fallback to debug cubes (gem3) or empty meshes (others)
- MOT column names must match OSIM coordinate names via `normalize_name()` — mismatches produce no animation
- Rotational coordinates in degrees are auto-converted to radians; translational coordinates stay in meters
- `_beta` suffix columns (e.g. `knee_angle_r_beta`) handled only by `osim_mot_to_gltf.py`
