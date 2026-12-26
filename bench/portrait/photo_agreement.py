"""Compare registered geometry and depth maps against independent landmark proxies."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from volume import corr


def references(measurements, ids):
    # The first 12 rows of the bank follow the renderer's view order.
    with np.load(measurements) as a:
        keys = a["key"]
        points = a["source"]
        valid = a["source_count"] == 1
    groups = {}
    for key, p, ok in zip(keys, points, valid, strict=True):
        ident, view = key.rsplit("-v", 1)
        if ok and ident in ids:
            groups.setdefault(int(view), []).append(p)
    return {
        i: (np.median(group, axis=0) + 0.5) / 4 - 0.5
        for i, group in groups.items()
        if len(group) >= 10
    }


def alignment_probe(template, observed):
    """Fit a 2D similarity on eyes and mouth, score the excluded nose."""
    anchors = [33, 133, 362, 263, 61, 291]
    src = template[:, 0] + 1j * template[:, 1]
    dst = observed[:, 0] + 1j * observed[:, 1]
    x, y = src[anchors], dst[anchors]
    u = x - x.mean()
    a = np.vdot(u, y - y.mean()) / np.vdot(u, u).real
    return abs(a * (src[1] - x.mean()) + y.mean() - dst[1])


def evaluate(row, landmarks, ref, folder):
    result = dict(row)
    p = landmarks
    valid = np.isfinite(p).all() and p[:, :2].min() >= 0 and p[:, :2].max() <= 511
    result["landmarks"] = int(valid)
    if not valid:
        return result
    eye = p[263] - p[33]
    result["eye_yaw"] = np.degrees(np.arctan2(eye[2], np.hypot(*eye[:2])))
    if int(row["used"]) and int(float(row["final"])) in ref:
        t = ref[int(float(row["final"]))] * float(row["scale"]) + np.array(
            [float(row["tx"]), float(row["ty"])]
        )
        # Relative to the detected crop box height. No registration correction.
        error = np.linalg.norm(t - p[:, :2], axis=1) / (int(row["v"]) - int(row["y"]))
        result["nose_error"] = error[1]
        height = int(row["v"]) - int(row["y"])
        result["nose_dy"] = (t[1, 1] - p[1, 1]) / height
        result["aligned_nose_error"] = alignment_probe(t, p) / height
        result["feature_error"] = np.median(error[[33, 133, 362, 263, 1, 61, 291]])
    for which in ("multi", "pose", "base"):
        if which == "base" and not int(row["used"]):
            continue
        with Image.open(folder / which / (row["id"] + ".png")) as im:
            z = map_coordinates(np.asarray(im, dtype=float), p[:, 1::-1].T, order=1)
        result[which + "_r"] = corr(z, -p[:, 2]) if np.ptp(z) > 0 else np.nan
        # The nose should generally project closer than the midpoint of the outer eye corners.
        result[which + "_nose"] = int(z[1] > (z[33] + z[263]) / 2)
    return result


def summarize(rows):
    def values(key):
        return np.array([float(r.get(key, np.nan)) for r in rows])

    used = values("used") == 1
    valid = values("landmarks") == 1
    comparable = used & valid & np.isfinite(values("nose_error"))
    print(
        len(rows),
        "accepted",
        used.sum(),
        "previous refined",
        sum(values("old_used")),
        "landmarks",
        valid.sum(),
        "both",
        sum(used & valid),
    )
    profiles = used & valid & (np.abs(values("yaw")) == 90)
    angle_error = np.abs(values("eye_yaw") - values("yaw"))
    print(
        "Median eye-line yaw difference",
        np.median(angle_error[used & valid]),
        "within 20",
        sum(angle_error <= 20),
    )
    print(
        "Profiles with landmarks",
        sum(profiles),
        "eye-line within 30 of frontal",
        sum(profiles & (np.abs(values("eye_yaw")) <= 30)),
    )
    print(
        "median vertical nose displacement",
        np.median(values("nose_dy")[comparable]),
        "probe wins",
        sum(values("aligned_nose_error") < values("nose_error")),
    )
    for k in ("nose_error", "feature_error", "aligned_nose_error"):
        x = values(k)[comparable]
        if not len(x):
            continue
        print(
            k,
            len(x),
            "p10 median p90",
            np.percentile(x, [10, 50, 90]).round(3),
            "within 10%, 20%",
            sum(x <= 0.1),
            sum(x <= 0.2),
        )
    old, new, base = [values(k + "_r") for k in ("multi", "pose", "base")]
    for label, mask in [
        ("all", np.ones_like(used)),
        ("accepted", used),
        ("fallback", ~used),
        ("aligned", values("feature_error") <= 0.1),
        ("high fit", values("fit") >= 0.5),
    ]:
        sel = mask & valid & np.isfinite(old + new)
        if not sel.any():
            continue
        print(
            label,
            sel.sum(),
            "median r old/new",
            np.median([old[sel], new[sel]], axis=1).round(3),
            "wins",
            sum(new[sel] > old[sel]),
            "negative",
            sum(new[sel] < 0),
            "nose old/new",
            *[int(values(k + "_nose")[sel].sum()) for k in ("multi", "pose")],
        )
        both = sel & np.isfinite(base)
        if both.any():
            print(
                "template",
                both.sum(),
                round(np.median(base[both]), 3),
                "refinement wins",
                sum(new[both] > base[both]),
            )
    print("detector nose closer", sum(values("detector_nose")[valid]))
    print("accepted yaw", np.unique(values("yaw")[used], return_counts=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "landmarks", "measurements", "ids"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = references(args.measurements, set(json.loads(args.ids.read_text())))
    with (args.folder / "photos.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(args.landmarks) as data:
        points = {row["id"]: data[row["id"]] for row in rows}

    def score(row):
        p = points[row["id"]]
        result = evaluate(row, p, ref, args.folder)
        result["detector_nose"] = int(p[1, 2] < (p[33, 2] + p[263, 2]) / 2)
        return result

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(score, rows))
    with (args.folder / "agreement.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in results for k in row))
        )
        writer.writeheader()
        writer.writerows(results)
    summarize(results)
    for name in sorted({r["set"] for r in results}):
        print(name)
        summarize([r for r in results if r["set"] == name])
