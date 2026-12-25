"""Save display fields with --refresh. Rebuild from the published trial tables offline."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path("bench/results/sampling")
OUT = Path("zig-out")
OUT.mkdir(exist_ok=True)


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def group(rows):
    values = [float(r["r2"]) for r in rows]
    return {
        "mean": sum(values) / len(rows),
        "minimum": min(values),
        "hits": sum(v >= 0.99 for v in values),
        "total": len(rows),
        "converged": sum(r["status"] == "converged" for r in rows),
        "withheld": sum(float(r["withheld_r2"]) for r in rows) / len(rows),
        "absolute": sum(float(r["absolute_r2"]) >= 0.99 for r in rows),
        "sites": [int(i) for i in rows[0]["sites"].split()],
    }


def refresh(fixed_rows, conditions):
    from sampling import fixed

    fields = {}
    for key, rows in fixed_rows.items():
        row = rows[0]
        field = fixed(
            (
                int(row["trial"]),
                row["method"],
                int(row["n"]),
                int(row["step"]),
                int(row["eta"]),
                False,
            ),
            True,
        )
        fields[key] = field.round(7).ravel().tolist()
    previews = {}
    for name in conditions:
        scene = json.loads((OUT / f"mode-{name}.json").read_text())
        previews[name] = {
            k: [round(v, 7) for line in scene[k] for v in line]
            for k in ("truth", "unaided", "anchored")
        }
    (OUT / "sampling-previews.json").write_text(
        json.dumps({"fields": fields, "scenes": previews}, separators=(",", ":")) + "\n"
    )


def main():
    fixed = {}
    for r in read("sampling-fixed") + read("sampling-repeat"):
        fixed.setdefault(f"{r['method']}-{r['n']}-{r['eta']}", []).append(r)
    adaptive = {}
    for table in ["mixture", "single", "stress", "noise", "print"]:
        for r in read("mode-" + table):
            adaptive.setdefault(r["case"], {}).setdefault(r["method"], []).append(r)
    if "--refresh" in sys.argv:
        refresh(fixed, adaptive)
        return
    data = json.loads((ROOT / "sampling-previews.json").read_text())
    data["fixed"] = {k: group(v) for k, v in fixed.items()}
    data["adaptive"] = {
        case: {k: group(v) for k, v in record.items()}
        for case, record in adaptive.items()
    }
    template = Path(__file__).with_name("sampling.html").read_text()
    (OUT / "sampling.html").write_text(
        template.replace("/* DATA */", json.dumps(data, allow_nan=False))
    )


if __name__ == "__main__":
    main()
