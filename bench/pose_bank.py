"""Build a private, low-resolution pose bank from training depth maps only."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def build(folder, output, count):
    views = json.loads((folder / "manifest.json").read_bytes())["views"]
    groups = {}
    for path in sorted(folder.glob("*-identity.json")):
        key = path.stem.removesuffix("-identity")
        first = folder / (key + "-v00.json")
        if not first.exists() or json.loads(first.read_bytes())["partition"] != "train":
            continue
        groups[key] = []
        for i, view in enumerate(views):
            stem = f"{key}-v{i:02}"
            meta = json.loads((folder / (stem + ".json")).read_bytes())
            if (
                meta["partition"] != "train"
                or meta["identity"] != key
                or meta["yaw_pitch_roll_degrees"] != view
            ):
                raise ValueError(stem)
            with Image.open(folder / (stem + "-depth.png")) as im:
                z = np.asarray(im, dtype=float) / 255
            if z.shape != (512, 512):
                raise ValueError(stem)

            def pool(a):
                return a.reshape(128, 4, 128, 4).mean(axis=(1, 3))

            groups[key].append([pool(z), pool(z > 0)])
        if len(groups) == count:
            break
    if len(groups) != count or count < 1:
        raise ValueError("Insufficient training identities")
    rows = []
    for view, (depth, coverage) in zip(
        views, np.mean(list(groups.values()), axis=0), strict=True
    ):
        # Normalize after smoothing to avoid depth cliffs near the outline.
        z = gaussian_filter(depth, 1.4) / np.maximum(
            gaussian_filter(coverage, 1.4), 1e-10
        )
        rows.append(np.concatenate((view, coverage.ravel(), z.ravel())))
    np.save(output, np.asarray(rows, dtype=np.float32))
    output.with_suffix(".json").write_text(json.dumps(list(groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    build(args.folder, args.output, args.count)
