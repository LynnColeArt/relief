"""Optional Xiong et al. PSData evaluation. See docs/captures.md for provenance."""

import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dense import OUT, run, summary, write
from PIL import Image
from scipy.io import loadmat

OBJECTS = ["cat", "frog", "hippo", "lizard", "pig", "scholar", "turtle"]
ARCHIVE = OUT / "PSData.zip"
SHA = "d479c876b9edf0cfbb67533ba23647796b2401405ff2e121e5a3e77713b5a497"


def measure(name):
    prefix = "PSData/" + name + "/"
    with zipfile.ZipFile(ARCHIVE) as archive:
        # Use only frame 1 and its chrome sphere direction. No refined lights.
        raw = np.array(
            Image.open(io.BytesIO(archive.read(prefix + "Objects/Image_01.png")))
        )
        l = np.loadtxt(archive.open(prefix + "light_directions.txt"), usecols=0) * [
            1,
            -1,
            -1,
        ]
        l /= np.linalg.norm(l)
        h, w = raw.shape
        # Nearest well-exposed crop to center, based only on the single input.
        candidates = sorted(
            (dy * dy + dx * dx, h // 2 + dy, w // 2 + dx)
            for dy in range(-192, 193, 12)
            for dx in range(-192, 193, 12)
        )
        for _, cy, cx in candidates:
            crop = np.s_[cy - 24 : cy + 24, cx - 24 : cx + 24]
            if np.mean(raw[crop] > 20) > 0.95:
                break
        else:
            raise ValueError("No lit patch")
        target = raw[crop] / np.percentile(raw, 99)
        result = run(target, l, albedo=1, periodic=False, outer=100, inner=200)
        z = result["fields"][0]
        q, p = np.gradient(z)
        normal = np.stack((p, q, -np.ones_like(z)), axis=2)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        # References are opened only after estimation. MATLAB arrays use y up.
        ref = loadmat(archive.open(prefix + "result.mat"))
    assert ref["Z"].shape == raw.shape
    n = ref["n"][::-1][crop] * [1, -1, -1]
    truth = -ref["Z"][::-1][crop]
    rho = ref["rho"][::-1][crop]
    valid = np.isfinite(n).all(axis=2) & np.isfinite(truth)
    valid[:2] = valid[-2:] = False
    valid[:, :2] = valid[:, -2:] = False

    def angle(pred):
        return np.nanmean(
            np.degrees(np.arccos((n * pred).sum(axis=2)[valid].clip(-1, 1)))
        )

    def gain(step):
        dz = np.diff(z, n=1, axis=1) if step == 1 else z[:, step:] - z[:, :-step]
        dt = truth[:, step:] - truth[:, :-step]
        good = valid[:, step:] & valid[:, :-step]
        return np.sum(dz[good] * dt[good]) / np.sum(dt[good] ** 2)

    # Test reference forward agreement separately from solver error.
    diffuse = np.maximum(0, n @ l)
    return dict(
        object=name,
        frame=1,
        cx=cx,
        cy=cy,
        coverage=valid.sum() / 44**2,
        flat_deg=angle([0, 0, -1]),
        normal_deg=angle(normal),
        shift_deg=max(
            angle(np.roll(normal, d, axis=k)) for d in [-1, 1] for k in [0, 1]
        ),
        rmse=np.std((truth - z)[valid]),
        flat_rmse=np.std(truth[valid]),
        gain1=gain(1),
        gain8=gain(8),
        rho_sd=np.std(rho[valid]),
        reference_mismatch=np.sqrt(np.mean((target - diffuse)[valid] ** 2)),
        **summary(result["reports"][0]),
    )


if __name__ == "__main__":
    with ARCHIVE.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(measure, OBJECTS))
    write("captures.csv", rows)
    differences = np.array([r["normal_deg"] - r["flat_deg"] for r in rows])
    boot = (
        np.random.default_rng(173).choice(differences, (10000, len(rows))).mean(axis=1)
    )
    print(
        "Mean difference vs flat and object bootstrap interval",
        differences.mean(),
        np.quantile(boot, [0.025, 0.975]),
    )
