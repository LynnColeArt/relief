"""G70–73. Compare at fixed scene frequencies and fixed output wavelengths."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from bandwidth_lab import HIGH, LOW, native_input
from chroma_lab import rgb
from diffusion_score import alignment, score, smooth
from geometry_diffusion import SCENES, build
from identity_score import write
from observable import BANDS, inputs, octaves
from observable_score import audit, luma, projection
from ownership_votes import LUMA
from resolution_lab import PROBES, SEED, double
from scipy.fft import dctn

ENCODINGS = ("", "color")
# Interior boxes fixed on the original images. The solver never sees these.
REGIONS = {
    "apples": {
        "grass": (0.02, 0.10, 0.15, 0.84),
        "weave": (0.27, 0.69, 0.70, 0.82),
        "fruit": (0.27, 0.38, 0.72, 0.54),
    },
    "library": {"books": (0.01, 0.27, 0.08, 0.78), "vault": (0.42, 0.03, 0.58, 0.45)},
    "field": {
        "sky": (0.08, 0.04, 0.93, 0.49),
        "mountains": (0.32, 0.565, 0.68, 0.63),
        "corn": (0.26, 0.69, 0.94, 0.81),
    },
    "bust": {"hair": (0.36, 0.16, 0.60, 0.24), "marble": (0.32, 0.62, 0.69, 0.82)},
}


def contrasts(folder, scene, kind, c, scale):
    prefix = "hi" if scale == 2 else ""
    pos, neg = PROBES[kind]

    def delta(suffix):
        a, b = [
            luma(folder / f"{scene}-{prefix}{key}{c}{suffix}.png") for key in (pos, neg)
        ]
        return (a - b) / 2

    return delta(""), delta(f"-{SEED}")


def pair(folder, scene, kind, c, scale):
    bands = [k * scale for k in BANDS]
    x, y = contrasts(folder, scene, kind, c, scale)
    return octaves(x, bands), octaves(y, bands)


def narrow(x, y):
    # Parseval gives signed, zero-offset correlation without spatial fitting.
    h, w = x.shape
    f = np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w)[None, :] / (2 * w))
    a, b = dctn(x, norm="ortho"), dctn(y, norm="ortho")
    for k in range(4, 16):
        mask = (f > 1 / (k + 1)) & (f <= 1 / k)
        u, v = a[mask], b[mask]
        yield k, (u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-16)


def curve(root):
    for scene in SCENES:
        for c in ENCODINGS:
            for scale, path in [(1, "g66"), (2, "g70")]:
                x, y = contrasts(root / path / "run", scene, "random", c, scale)
                for k, r in narrow(x, y):
                    yield {
                        "scene": scene,
                        "encoding": c or "mono",
                        "scale": scale,
                        "pixels": k,
                        "signed": r,
                    }


def sweep(root, scene, kind, c):
    x, y = pair(root / "g66/run", scene, kind, c, 1)
    xx, yy = pair(root / "g70/run", scene, kind, c, 2)
    for k in BANDS:
        match = np.corrcoef(double(x[k]).ravel(), xx[2 * k].ravel())[0, 1]
        for scale, probe, response in ((1, x[k], y[k]), (2, xx[2 * k], yy[2 * k])):
            yield dict(
                scene=scene,
                encoding=c or "mono",
                kind=kind,
                scale=scale,
                band=k,
                pixels=k * scale,
                pattern_corr=match,
                input_rms=probe.std(),
                output_rms=response.std(),
                **projection(probe, response),
            )


def flips(base, z):
    # Compare nearby pairs separated by at least 5% of the depth range.
    total = bad = 0
    for axis in (0, 1):
        a, b = [np.moveaxis(v, axis, 0) for v in (base, z)]
        d = a[16:] - a[:-16]
        valid = abs(d) >= 0.05
        total += valid.sum()
        bad += (valid & (d * (b[16:] - b[:-16]) <= 0)).sum()
    return bad / max(total, 1)


def resize(a, shape):
    return cv.resize(
        a,
        shape[::-1],
        interpolation=cv.INTER_AREA if shape[0] < a.shape[0] else cv.INTER_CUBIC,
    )


def fidelity(root, scene):
    a, base = inputs(root, scene)
    source = a @ LUMA
    large = native_input(root, scene, tuple(2 * n for n in base.shape)) @ LUMA
    # Evaluate all three images on the same 1024-side reference grid.
    reference = octaves(large, (4, 8, 16, 32))
    small = root / "g66/run"
    out = root / "g70/run"
    gain = luma(out / f"{scene}-gain.png")
    pooled = luma(out / f"{scene}-pooled.png")
    results, regions = [], []
    for c in ENCODINGS:
        for arm in ("uniform", *HIGH, *LOW, "owned"):
            folder = small if arm == "uniform" else out
            key = f"{scene}-{arm}{c}"
            control = luma(folder / f"{key}.png")
            image = luma(folder / f"{key}-{SEED}.png")
            small_y = resize(image, base.shape)
            z = resize(control, base.shape)
            tag = {"scene": scene, "encoding": c or "mono", "arm": arm}
            metrics = score(source, small_y)
            if arm in ("uniform", *HIGH):
                high_y = resize(image, large.shape)
                metrics.update(
                    {"large_" + k: v for k, v in score(large, high_y).items()}
                )
                for k, layer in octaves(high_y, tuple(reference)).items():
                    metrics[f"corr{k}"] = np.corrcoef(
                        layer.ravel(), reference[k].ravel()
                    )[0, 1]
            results.append(
                dict(**tag, **metrics, depth_rms=(z - base).std(), flips=flips(base, z))
            )
            if arm not in (
                "uniform",
                "coarse",
                "local",
                "owned",
                "envelope",
                "shifted",
            ):
                continue
            h, w = base.shape
            for name, (x, y, u, v) in REGIONS[scene].items():
                sl = np.s_[round(h * y) : round(h * v), round(w * x) : round(w * u)]
                image_hp = (small_y - smooth(small_y, 2))[sl]
                photo_hp = (source - smooth(source, 2))[sl]
                mask = np.ones_like(image_hp, bool)
                regions.append(
                    dict(
                        **tag,
                        region=name,
                        gain=(pooled if arm == "owned" else gain)[sl].mean()
                        if arm in ("local", "owned")
                        else "",
                        fine=alignment(source[sl], small_y[sl], 0.9, 2, mask),
                        source_rms=photo_hp.std(),
                        output_rms=image_hp.std(),
                        signed=np.corrcoef(photo_hp.ravel(), image_hp.ravel())[0, 1],
                    )
                )
    return results, regions


def verify(root):
    folder = root / "g70/run"
    probes = ["hi" + k for keys in PROBES.values() for k in keys]
    arms = [k + c for k in [*probes, *HIGH, *LOW, "owned"] for c in ENCODINGS]
    audit(folder, arms)
    found = set()
    for f in folder.glob("*.json"):
        record = json.loads(f.read_text())
        graph = record["prompt"][2]
        if record["status"]["status_str"] != "success":
            raise ValueError(f)
        names = [
            n["inputs"]["image"]
            for n in graph.values()
            if n["class_type"] == "LoadImage"
        ]
        scene = names[0].split("-")[0]
        group = tuple(Path(name).stem.split("-")[1] for name in names)
        shape = inputs(root, scene)[1].shape
        h, w = [n * (2 if group[0].startswith("hi") else 1) for n in shape]
        expected = build(scene, SEED, w, h, group)
        if set(graph) != set(expected):
            raise ValueError(f)
        for key, node in expected.items():
            if any(
                graph[key][field] != node[field] for field in ("class_type", "inputs")
            ):
                raise ValueError((f, key))
        for arm in group:
            stem = f"{scene}-{arm}"
            for suffix in ("", f"-{SEED}"):
                if rgb(folder / f"{stem}{suffix}.png").shape[:2] != (h, w):
                    raise ValueError(stem)
            found.add(stem)
    if found != {f"{s}-{k}" for s in SCENES for k in arms}:
        raise ValueError(len(found))
    print("Audited", len(found), "generations")


def run(root):
    out = root / "g70/stats"
    out.mkdir(parents=True, exist_ok=True)
    verify(root)
    rows, results, regions = [], [], []
    for s in SCENES:
        for kind in PROBES:
            for c in ENCODINGS:
                rows.extend(sweep(root, s, kind, c))
        a, b = fidelity(root, s)
        results.extend(a)
        regions.extend(b)
    write(out / "curve.csv", list(curve(root)))
    write(out / "scaling.csv", rows)
    write(out / "fidelity.csv", results)
    write(out / "regions.csv", regions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
