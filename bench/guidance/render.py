"""Bundle the native WebAssembly solver and private crops in a local-only viewer."""

import base64
import json
import sys
from pathlib import Path

import numpy as np


def encode(data):
    return base64.b64encode(data).decode("ascii")


def sample(path):
    a = np.load(path)
    physical = np.stack([a["base"], a["m"], a["truth"], *a["diagnostics"]])
    colors = np.uint8(np.sqrt(a["rgb"]) * 255)
    return {
        "key": path.stem,
        "planes": encode(physical.astype("<f4").tobytes()),
        "image": encode(colors.tobytes()),
        "valid": encode(np.uint8(a["mask"]).tobytes()),
        "face": encode(np.uint8(a["region"]).tobytes()),
        "preset": [int(y) * 192 + int(x) for x, y, _ in a["clicks"]],
    }


root = Path(sys.argv[1])
template = Path(__file__).with_name("viewer.html").read_text()
cases = [sample(p) for p in sorted(root.glob("flame*.npz"))]
(root / "index.html").write_text(
    template.replace(
        "WASM_DATA", encode(Path("zig-out/guidance.wasm").read_bytes())
    ).replace("SAMPLE_DATA", json.dumps(cases))
)
