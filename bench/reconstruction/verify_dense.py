"""Check solver and report invariants without tuning on the validation set."""

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from dense import OUT


def read(name):
    return list(csv.DictReader((OUT / (name + ".csv")).open()))


def validate():
    with tempfile.TemporaryDirectory() as root:
        output = Path(root) / "response.json"
        subprocess.run(
            [OUT / "bin/dense", "examples/observation.json", output], check=True
        )
        result = json.loads(output.read_text())
        assert result["reports"][0]["status"] == "converged"
        assert len(result["samples"]) == len(result["residuals"]) == 16
        np.testing.assert_allclose(
            [
                s["value"] - v
                for s, v in zip(
                    result["samples"],
                    json.loads(Path("examples/observation.json").read_text())["input"][
                        "image"
                    ],
                )
            ],
            result["residuals"],
            atol=1e-13,
        )
    assert len(read("frozen")) == 336
    for angle in (0, 60, 90):
        a = [
            r
            for r in read("frozen")
            if int(r["angle"]) == angle and r["mode"] == "fused"
        ]
        assert len(a) == 100 and all(r["covered"] == "1024" for r in a)
    grid = read("transverse")
    assert len(grid) == 1400
    for i in range(200):
        records = [v for v in grid if int(v["trial"]) == i]
        assert len(records) == 7
        flat = next(r for r in records if r["layout"] == "none")
        if i < 100:
            other = next(
                r
                for r in read("frozen")
                if int(r["trial"]) == i and r["mode"] == "fused" and r["angle"] == "90"
            )
            assert float(flat["r2"]) == float(other["r2"])
        seed = [float(r["measured"]) for r in records if r["method"] == "seed"]
        np.testing.assert_allclose(*seed, atol=1e-12)
    candidates = read("candidates")
    assert len(candidates) == 900
    for j, record in enumerate(read("blind-dense")):
        bank = candidates[25 * j : 25 * j + 25]
        assert len(bank) == 25
        for i in [1, 9, 17]:
            for k in range(i, i + 4):
                for key in ["data", "penalty"]:
                    assert bank[k][key] == bank[k + 4][key]
        assert (record["ambiguous"] == "True") == (record["case"] != "flat")
    assert len(read("captures")) == 7 and len(read("diligent")) == 10
    assert all(float(v["free"]) < 1e-10 for v in read("projection"))
    print("Replay, gauge, sampling, sign and evidence checks passed")


if __name__ == "__main__":
    validate()
