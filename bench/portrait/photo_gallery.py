"""Build a local viewer alongside the 16-bit maps, referencing the mounted originals."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from photo_agreement import references

folder, root, landmarks, measurements, ids = map(Path, sys.argv[1:])
ref = references(measurements, set(json.loads(ids.read_text())))
with (folder / "agreement.csv").open() as f:
    rows = list(csv.DictReader(f))
anchors = [33, 133, 362, 263, 1, 61, 291]
with np.load(landmarks) as data:
    for row in rows:
        if int(row["landmarks"]):
            row["observed"] = np.rint(data[row["id"]][anchors, :2]).astype(int).tolist()
        if int(row["used"]) and int(float(row["final"])) in ref:
            t = ref[int(float(row["final"]))][anchors] * float(row["scale"]) + np.array(
                [float(row["tx"]), float(row["ty"])]
            )
            row["registered"] = np.rint(t).astype(int).tolist()
for row in rows:
    row["src"] = (root / row["set"] / (row["id"] + ".png")).resolve().as_uri()
data = json.dumps(rows, separators=(",", ":")).replace("<", r"\u003c")
html = Path(__file__).with_name("photo_gallery.html").read_text()
(folder / "index.html").write_text(html.replace("__DATA__", data))
