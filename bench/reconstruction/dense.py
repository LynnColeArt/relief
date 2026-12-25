"""Independent scorer for the installed Zig estimator. Run from the repo root."""

import csv
import json
import pathlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT = pathlib.Path("zig-out")
TAU = np.pi * 2


def run(
    image,
    light,
    *,
    regularization=0.001,
    seed=None,
    blind=False,
    anchors=None,
    valid=None,
    reflectance=None,
    outer=24,
    inner=96,
    periodic=True,
    sigma=1.0,
    delta=0.1,
    albedo=0.6,
    fused=True,
):
    """The temporary request is the entire inference boundary."""
    model = {
        "light": list(light),
        "albedo": albedo,
        "stencil": "cubic_periodic" if periodic else "forward",
    }
    if reflectance is not None:
        model["reflectance"] = reflectance.ravel().tolist()
    obs = {"image": image.ravel().tolist(), "model": model, "sigma": sigma}
    if valid is not None:
        obs["valid"] = valid.astype(int).ravel().tolist()
    if anchors is not None:
        obs["anchors"] = {
            "height": anchors[0].ravel().tolist(),
            "precision": anchors[1].ravel().tolist(),
        }
    req = {
        "width": image.shape[1],
        "height": image.shape[0],
        "input": obs,
        "blind": blind,
        "periodic": periodic,
        "linear": isinstance(seed, str),
        "options": {
            "fused": fused,
            "eta": regularization,
            "outer": outer,
            "inner": inner,
            "delta": delta,
        },
    }
    if isinstance(seed, np.ndarray):
        req["start"] = seed.ravel().tolist()
    with tempfile.TemporaryDirectory() as folder:
        src, dst = (pathlib.Path(folder) / s for s in ["input.json", "output.json"])
        src.write_text(json.dumps(req, allow_nan=False))
        subprocess.run([OUT / "bin/dense", src, dst], check=True)
        result = json.loads(dst.read_text())
    result["fields"] = np.array(result["fields"]).reshape((-1, *image.shape))
    return result


def write(name, records):
    keys = dict.fromkeys(k for row in records for k in row)
    with (OUT / name).open("w") as file:
        w = csv.DictWriter(file, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def mix(a):
    mask = (1 << 64) - 1
    a = (a + 0x9E3779B97F4A7C15) & mask
    a = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) & mask
    a = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & mask
    return a ^ (a >> 31)


def surface(trial, side=32, scale=1, seed=71):
    y, x = np.indices((side, side))
    key = mix(mix(seed) ^ mix(trial + (1 << 56)))
    z, p, q = np.zeros((3, side, side))
    for i, (a, u, v) in enumerate([(0.36, 4, 0), (0.19, 1, 3), (0.11, -6, 1)]):
        phase = ((mix(key + i) >> 12) + 0.5) / 2**52
        t = TAU * ((u * x + v * y) / side + phase)
        z += scale * a * np.cos(t)
        p -= scale * a * TAU * u / side * np.sin(t)
        q -= scale * a * TAU * v / side * np.sin(t)
    return z, p, q


def light(angle):
    a = np.deg2rad(angle)
    return np.array([0 if angle == 90 else np.cos(a), np.sin(a), -1]) / np.sqrt(2)


def render(p, q, l, rho=0.6):
    return rho * np.maximum(0, l[0] * p + l[1] * q - l[2]) / np.sqrt(1 + p * p + q * q)


def diff(z, axis):
    return (
        -2 * np.roll(z, 1, axis)
        - 3 * z
        + 6 * np.roll(z, -1, axis)
        - np.roll(z, -2, axis)
    ) / 6


def score(z, truth, p, q):
    a, b = diff(z, 1), diff(z, 0)
    cosine = (1 + a * p + b * q) / np.sqrt((1 + a * a + b * b) * (1 + p * p + q * q))
    amp = np.fft.fft2(z) * 2 / z.size
    target = np.fft.fft2(truth)[0, 4] * 2 / z.size
    rmse = np.std(z - truth)
    metrics = {
        "rmse": rmse,
        "ghost": abs(amp[1, -2]),
        "normal_deg": np.degrees(np.arccos(cosine.clip(-1, 1))).mean(),
    }
    if abs(target) > 1e-12:
        ratio = amp[0, 4] / target
        metrics.update(
            r2=1 - (rmse / truth.std()) ** 2,
            gain=abs(ratio),
            phase=np.angle(ratio, deg=True) if abs(ratio) > 1e-8 else None,
        )
    return metrics


def summary(r):
    return {
        "status": r["status"],
        "data": r["cost"]["data"],
        "penalty": sum(r["cost"][k] for k in ["anchors", "slope", "curvature"]),
        "accepted": r["accepted"],
        "inner_limits": r["inner_limits"],
        "applications": r["applications"],
        "covered": r["covered"],
    }


def calibrated(args):
    trial, angle, preview = args
    truth, p, q = surface(trial)
    l = light(angle)
    image = render(p, q, l)
    rows = []
    profiles = {}

    def add(name, z, info=None):
        rows.append(
            dict(
                trial=trial,
                angle=angle,
                method=name,
                **score(z, truth, p, q),
                **(summary(info) if info else {}),
            )
        )
        if trial == 0:
            profiles[name] = z[14].tolist()

    seeds = {"flat": None, "linear": "linear"}
    if preview:
        np.testing.assert_allclose(preview["truth"], truth.ravel(), atol=1e-12)
        np.testing.assert_allclose(preview["image"], image.ravel(), atol=1e-12)
        for k, name in [(0, "G2"), (5, "consensus"), (7, "hybrid")]:
            z = np.array(preview["fields"][k]).reshape(truth.shape)
            add(name, z)
            if k:
                seeds[name] = z
    for name, seed in seeds.items():
        result = run(image, l, seed=seed)
        if name == "linear":
            add("damped", np.array(result["initial"]).reshape(truth.shape))
        add("dense_" + name, result["fields"][0], result["reports"][0])
    if trial == 0:
        profiles["truth"] = truth[14].tolist()
        (OUT / f"profile-{angle}.json").write_text(json.dumps(profiles))
    return rows


def refinement():
    truth, p, q = surface(0)
    y, x = np.indices(truth.shape)
    rng = np.random.default_rng(713)
    texture = np.cos(TAU * (x + 2 * y) / 8)
    rows = []
    for case, step, sd, bias in [
        ("transverse", 4, 0.005, 0),
        ("sparse", 4, 0.005, 0),
        ("dense", 2, 0.005, 0),
        ("noisy", 4, 0.05, 0),
        ("biased", 4, 0.005, 0.08),
        ("hole", 4, 0.005, 0),
        ("print", 4, 0.005, 0),
    ]:
        l = light(90 if case == "transverse" else 60)
        keep = (x % step == 0) & (y % step == 0)
        if case == "hole":
            keep &= (x - 16) ** 2 + (y - 16) ** 2 > 64
        noise = (
            np.random.default_rng(713).normal(0, sd, x.shape)
            if case == "transverse"
            else rng.normal(0, sd, x.shape)
        )
        targets = np.where(keep, truth + noise + bias, 0)
        # One independent measurement per site. Nearest fill is only a seed.
        sy, sx = np.where(keep)
        dx, dy = abs(x[:, :, None] - sx), abs(y[:, :, None] - sy)
        closest = np.argmin(
            np.minimum(dx, 32 - dx) ** 2 + np.minimum(dy, 32 - dy) ** 2, axis=2
        )
        seed = targets[keep][closest]
        anchors = targets, keep.astype(float) / (sd * sd)
        image = render(p, q, l, 0.6 + 0.08 * texture if case == "print" else 0.6)
        estimates = [("seed", seed, {})]
        for name in ["geometry", "refined"]:
            result = run(
                image,
                l,
                seed=seed,
                anchors=anchors,
                sigma=0.01,
                delta=3,
                regularization=10,
                valid=np.full(x.shape, name == "refined"),
            )
            estimates.append((name, result["fields"][0], summary(result["reports"][0])))
        for name, z, info in estimates:
            e = z - truth
            rows.append(
                dict(
                    case=case,
                    method=name,
                    anchors=keep.sum(),
                    measured=np.sqrt(np.mean(e[keep] ** 2)),
                    withheld=np.sqrt(np.mean(e[~keep] ** 2)),
                    texture=abs(2 * np.mean(e * texture)),
                    **score(z, truth, p, q),
                    **info,
                )
            )
    write("refinement.csv", rows)


if __name__ == "__main__":
    patches = json.loads((OUT / "patches.json").read_text())
    previews = {
        (c["first"], c["case"]["angle"]): c["preview"]
        for c in patches
        if c["case"]["scene"] == "relief_tile" and c["penalty"] and c["budget"] == 16
    }
    jobs = [(t, a, previews.get((t, a))) for t in [*range(12), 12] for a in [0, 60, 90]]
    with ThreadPoolExecutor(4) as pool:
        write(
            "calibrated.csv", [r for group in pool.map(calibrated, jobs) for r in group]
        )
    refinement()
