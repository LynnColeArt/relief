"""Score 512 composition independently of source-aligned detail on a common grid."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from bandwidth_lab import native_input
from chroma_lab import rgb
from diffusion_score import alignment, score, smooth
from identity_score import write
from locking_lab import graph, jobs, modes, shape_at
from observable import inputs
from ownership import infer
from ownership_votes import LUMA
from PIL import Image
from resolution_lab import SEED
from resolution_score import resize
from scipy.fft import dctn
from scipy.ndimage import find_objects
from transfer_lab import save


def owners(photo, shape):
    a = photo.clip(0, 1)
    linear = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    labels = infer(np.ascontiguousarray(linear, dtype="f"))[0][-1]
    return cv.resize(labels.astype("i"), shape[::-1], interpolation=cv.INTER_NEAREST)


def highpass(delta, labels=None, sigma=3.0):
    """Only subtract samples belonging to the same surface, even at silhouettes."""
    if labels is None:
        return delta - smooth(delta, sigma)
    out = np.zeros_like(delta)
    for k, sl in enumerate(find_objects(labels + 1)):
        if sl is None:
            continue
        mask = labels[sl] == k

        def blur(x):
            return cv.GaussianBlur(x, (0, 0), sigma, borderType=cv.BORDER_CONSTANT)

        local = delta[sl]
        avg = blur(local * mask) / np.maximum(blur(mask.astype(float)), 1e-12)
        out[sl][mask] = (local - avg)[mask]
    return out


def transplant(anchor, donor, labels=None):
    # Replace fine luma only. Keep generated anchor chroma until gamut clipping.
    delta = (donor - anchor) @ LUMA
    return (anchor + highpass(delta, labels)[:, :, None]).clip(0, 1)


def anchor_name(scene, enc, seed):
    suffix = "color" if enc == "color" else ""
    return f"{scene}-anchor{suffix}-{seed}.png"


def free_name(scene, enc):
    suffix = "color" if enc == "color" else ""
    return f"{scene}-hiuniform{suffix}-{SEED}.png"


def key(scene, enc, seed, size, arm):
    return f"{scene}-{enc}-{size}-{arm}-{seed}.png"


class Reference:
    def __init__(self, root, scene):
        self.photo = inputs(root, scene)[0]
        self.shape = self.photo.shape[:2]
        self.large = shape_at(self.shape, 1024)
        self.source = native_input(root, scene, self.large) @ LUMA
        self.coeff = dctn(self.source, norm="ortho")
        h, w = self.large
        self.freq = np.hypot(
            np.arange(h)[:, None] / (2 * h), np.arange(w)[None, :] / (2 * w)
        )
        self.inside = np.zeros(self.shape, bool)
        self.inside[12:-12, 12:-12] = True
        self.labels = owners(self.photo, self.large)

    def metrics(self, anchor, render):
        small = resize(render, self.shape)
        z = resize(render @ LUMA, self.large)
        y = small @ LUMA
        layout = alignment(anchor @ LUMA, y, 5, 8, self.inside)
        drift = np.sqrt(np.mean(smooth(small - anchor, 5) ** 2))
        fidelity = score(self.photo @ LUMA, y)
        large = score(self.source, z)
        row = {
            "retention": layout,
            "drift": drift,
            "layout": fidelity["layout"],
            "fine": fidelity["fine"],
            "fine1024": large["fine"],
            "texture": large["texture"],
        }
        coeff = dctn(z, norm="ortho")
        for k in (4, 8, 16):
            mask = (self.freq > 1 / (2 * k)) & (self.freq <= 1 / k)
            a, b = self.coeff[mask], coeff[mask]
            row[f"corr{k}"] = (a @ b) / max(
                np.linalg.norm(a) * np.linalg.norm(b), 1e-12
            )
            row[f"gain{k}"] = (a @ b) / max(a @ a, 1e-12)
        return row


def evaluate(root, ref, scene, enc, seed, size):
    folder = root / "g74/run"
    anchor = rgb(folder / anchor_name(scene, enc, seed))
    tag = {"scene": scene, "encoding": enc, "seed": seed, "size": size}

    def measure(arm, image):
        return dict(**tag, arm=arm, **ref.metrics(anchor, image))

    for arm in modes(seed, size):
        yield measure(arm, rgb(folder / key(scene, enc, seed, size, arm)))
    if size != 1024:
        return
    yield measure("anchor", anchor)
    if seed != SEED:
        return
    free = rgb(root / "g70/run" / free_name(scene, enc))
    yield measure("free", free)
    big = resize(anchor, ref.large)
    for name, donor in [
        ("direct", free),
        ("refine", rgb(folder / key(scene, enc, seed, size, "lock"))),
    ]:
        for suffix, labels in [
            ("global", None),
            ("owned", ref.labels),
            ("mirror", ref.labels[::-1, ::-1]),
        ]:
            arm = name + suffix
            image = transplant(big, donor, labels)
            p = folder / key(scene, enc, seed, size, arm)
            save(p, image)
            yield measure(arm, rgb(p))


def verify(root):
    folder = root / "g74/run"
    expected = {}
    for scene, enc, seed, size in jobs():
        anchor = anchor_name(scene, enc, seed)
        suffix = "color" if enc == "color" else ""
        old = root / "g66/run" / f"{scene}-uniform{suffix}-{seed}.png"
        if old.read_bytes() != (folder / anchor).read_bytes():
            raise ValueError(anchor)
        shape = shape_at(rgb(old).shape[:2], size)
        g = graph(scene, enc, seed, size, shape)
        expected[key(scene, enc, seed, size, "lock")] = (g, shape)
        if size == 1024:
            p = f"{scene}-d1024{suffix}.png"
            original = root / "g70/run" / f"{scene}-hiuniform{suffix}.png"
            if not np.array_equal(rgb(folder / p), rgb(original)):
                raise ValueError(p)
    seen = set()
    for f in folder.glob("*.json"):
        history = json.loads(f.read_text())
        g = history["prompt"][2]
        outputs = [
            Path(n["inputs"]["filename_prefix"]).name + ".png"
            for n in g.values()
            if n["class_type"] == "SaveImage"
        ]
        lock = next(p for p in outputs if "-lock-" in p)
        wanted, shape = expected[lock]
        if set(g) != set(wanted) or history["status"]["status_str"] != "success":
            raise ValueError(f)
        for i, node in wanted.items():
            if any(g[i][k] != node[k] for k in ("class_type", "inputs")):
                raise ValueError((f, i))
        for name in outputs:
            with Image.open(folder / name) as im:
                if im.size != shape[::-1]:
                    raise ValueError(name)
                im.verify()
            seen.add(name)
    if set(expected) - seen:
        raise ValueError(set(expected) - seen)
    print("Verified", len(seen), "renders")


def run(root):
    verify(root)
    refs = {}
    rows = []
    for scene, enc, seed, size in jobs():
        if scene not in refs:
            refs[scene] = Reference(root, scene)
        rows.extend(evaluate(root, refs[scene], scene, enc, seed, size))
    write(root / "g74/scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
