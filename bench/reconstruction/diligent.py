"""Optional DiLiGenT evaluation. Requires ImageMagick for raw 16-bit RGB."""

import hashlib
import io
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dense import OUT, run, summary, write
from PIL import Image
from scipy.io import loadmat

ARCHIVE = OUT / "DiLiGenT.zip"
SHA = "d13f54e1bcd3da9cc19e2ececc5ad1a768784448a7fbb9d4428dc64f86c3e9f9"


def measure(prefix):
    with zipfile.ZipFile(ARCHIVE) as archive:

        def first(name):
            return np.loadtxt(archive.open(prefix + name + ".txt"), max_rows=1)

        light = first("light_directions") * [1, -1, -1]
        light /= np.linalg.norm(light)
        frame = archive.read(prefix + "filenames.txt").splitlines()[0].decode()
        rgb = subprocess.check_output(
            ["convert", "png:-", "-depth", "16", "-endian", "LSB", "rgb:-"],
            input=archive.read(prefix + frame),
        )
        image = (
            np.frombuffer(rgb, dtype="<u2").reshape(512, 612, 3)
            / first("light_intensities")
        ).mean(axis=2)
        mask = (
            np.array(
                Image.open(io.BytesIO(archive.read(prefix + "mask.png"))).convert("L")
            )
            > 0
        )
        cy, cx = np.array(np.where(mask)).mean(axis=1).astype(int)
        image /= np.percentile(image[mask], 99)
        # Closest fully supported 32 x 32 to the mask centroid.
        for _, y, x in sorted(
            (i * i + j * j, cy + i, cx + j)
            for i in range(-160, 161, 8)
            for j in range(-160, 161, 8)
        ):
            crop = np.s_[y - 16 : y + 16, x - 16 : x + 16]
            if mask[crop].sum() == 1024:
                break
        else:
            raise ValueError(prefix)
        result = run(image[crop], light, albedo=1, periodic=False, outer=100, inner=200)
        z = result["fields"][0]
        v, u = np.gradient(z)
        n = np.stack((u, v, -np.ones_like(u)), axis=2)
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        ref = loadmat(archive.open(prefix + "Normal_gt.mat"))["Normal_gt"][crop] * [
            1,
            -1,
            -1,
        ]
    good = np.linalg.norm(ref, axis=2) > 0.99
    good[:2] = good[-2:] = False
    good[:, :2] = good[:, -2:] = False

    def angle(a):
        return np.degrees(np.arccos((a * ref).sum(axis=2)[good].clip(-1, 1))).mean()

    mismatch = (image[crop] - np.maximum(0, ref @ light))[good]
    return dict(
        object=prefix.split("/")[-2],
        frame=frame,
        cx=x,
        cy=y,
        coverage=good.sum() / 784,
        normal_deg=angle(n),
        flat_deg=angle([0, 0, -1]),
        mismatch=np.sqrt(np.mean(mismatch**2)),
        shift_deg=max(angle(np.roll(n, k, axis=j)) for k in [-1, 1] for j in [0, 1]),
        **summary(result["reports"][0]),
    )


if __name__ == "__main__":
    with ARCHIVE.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = sorted(
            i.removesuffix("Normal_gt.mat")
            for i in archive.namelist()
            if i.startswith("DiLiGenT/pmsData/") and i.endswith("/Normal_gt.mat")
        )
    assert len(names) == 10
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(measure, names))
    write("diligent.csv", rows)
    diffs = np.array([r["normal_deg"] - r["flat_deg"] for r in rows])
    boot = np.random.default_rng(173).choice(diffs, (10000, len(rows))).mean(axis=1)
    print(
        "Mean difference vs flat and object bootstrap interval",
        diffs.mean(),
        np.quantile(boot, [0.025, 0.975]),
    )
