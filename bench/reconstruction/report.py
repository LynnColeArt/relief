"""Assemble a self-contained report from scored trials, without external assets."""

import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "zig-out")


def read(name):
    return json.loads((root / (name + ".json")).read_text())


tables = {
    name: list(csv.DictReader((root / (name + ".csv")).open()))
    for name in ["transverse", "frozen", "calibrated", "captures", "diligent"]
}
data = dict(
    tables,
    profiles=[read(f"profile-{a}") for a in [0, 60, 90]],
    maps=[[read(f"anchor-{i}-{k}") for k in range(2)] for i in [0, 100]],
)
template = Path(__file__).with_name("report.html").read_text()
Path("zig-out").mkdir(exist_ok=True)
Path("zig-out/dense.html").write_text(
    template.replace("/* DATA */", json.dumps(data, allow_nan=False))
)
