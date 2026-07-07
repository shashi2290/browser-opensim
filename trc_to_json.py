import json
from pathlib import Path


def trc_to_json(trc_path, json_path):
    with open(trc_path, "r") as f:
        lines = [line.rstrip() for line in f if line.strip()]

    # ---- Parse header ----
    metadata = {}
    metadata["PathFileType"] = lines[0]

    header_keys = lines[1].split()
    header_vals = lines[2].split()

    for k, v in zip(header_keys, header_vals):
        try:
            metadata[k] = int(v)
        except ValueError:
            try:
                metadata[k] = float(v)
            except ValueError:
                metadata[k] = v

    # ---- Marker names ----
    marker_line = lines[3].split()
    marker_names = marker_line[2:]  # skip Frame# and Time

    num_markers = len(marker_names)

    # ---- Data starts after XYZ column line ----
    data_start_idx = 5

    frames = []

    for line in lines[data_start_idx:]:
        parts = line.split()
        frame_num = int(parts[0])
        time = float(parts[1])

        values = list(map(float, parts[2:]))

        markers = {}
        for i, marker in enumerate(marker_names):
            idx = i * 3
            markers[marker] = {
                "x": values[idx],
                "y": values[idx + 1],
                "z": values[idx + 2]
            }

        frames.append({
            "frame": frame_num,
            "time": time,
            "markers": markers
        })

    output = {
        "metadata": metadata,
        "markers": marker_names,
        "frames": frames
    }

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"✅ Converted {len(frames)} frames to {json_path}")


if __name__ == "__main__":
    trc_file = "pose3d_smooth_opensim_clean_fixed.trc"
    json_file = "pose3d_smooth_opensim_clean_fixed.json"

    trc_to_json(trc_file, json_file)
