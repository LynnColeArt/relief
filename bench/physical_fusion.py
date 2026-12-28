"""Physical multilight stereo control. Structured-light disparity is scoring only."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import save
from s0 import nodes
from scale_fusion import display, fuse, metrics, samples, variants


def stereo(left, right):
    alg = cv.StereoSGBM_create(
        minDisparity=0,
        numDisparities=96,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=7,
        disp12MaxDiff=1,
        speckleWindowSize=35,
        speckleRange=2,
        mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return alg.compute(left, right).astype("f") / 16


def read(z, name, view, light):
    path = f"{name}/Illum{light}/Exp2/view{view}.png"
    return cv.imdecode(np.frombuffer(z.read(path), np.uint8), 1)


def sparse_probe(images, g, agreement):
    # Candidate moving light boundaries. Exclude persistent edges with
    # similar normalized brightness under all three lights.
    gray = np.stack([cv.cvtColor(a, cv.COLOR_BGR2GRAY) for a in images]).astype("f")
    gray /= np.maximum(np.mean(gray, axis=(1, 2), keepdims=True), 1)
    dim = (gray.min(0) + 0.08) / (gray.max(0) + 0.08)
    edge = cv.Canny(np.uint8(dim * 255), 35, 75) > 0
    usable = edge & (dim < 0.72) & agreement
    candidates = np.flatnonzero(agreement)
    rng = np.random.default_rng(352)
    random = np.zeros_like(usable)
    random.flat[rng.choice(candidates, usable.sum(), replace=False)] = True
    for label, mask in [("lighting_edges", usable), ("random", random)]:
        a = mask.astype("f")
        # Distance-weighted interpolation with a weak global fallback.
        dens = cv.GaussianBlur(a, (0, 0), 14)
        mean = g[mask].mean() if mask.any() else g.mean()
        value = (cv.GaussianBlur(g * a, (0, 0), 14) + 1e-5 * mean) / (dens + 1e-5)
        yield label, value, mask.mean()


def run(folder, out):
    node = nodes()
    scores = []
    panels = []
    for path in sorted(folder.glob("*.zip")):
        name = path.stem
        with ZipFile(path) as z:
            images = [read(z, name, 1, i) for i in (1, 2, 3)]
            disparities = []
            for i, im in enumerate(images, 1):
                disparities.append(
                    stereo(
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                        cv.cvtColor(read(z, name, 5, i), cv.COLOR_BGR2GRAY),
                    )
                )
            truth = (
                cv.imdecode(
                    np.frombuffer(z.read(name + "/disp1.png"), np.uint8), 0
                ).astype("f")
                / 3
            )
        # Trim matcher search margin, use even dimensions for DCT.
        h, w = truth.shape
        sl = np.s_[: h - h % 2, 96 : w - w % 2]
        valid = truth[sl] > 0
        depth = truth[sl].copy()
        if not valid.all():
            depth = cv.inpaint(depth, (~valid).astype("uint8"), 3, cv.INPAINT_NS)
        stack = np.stack([d[sl] for d in disparities])
        im = images[0][sl]
        rgb = im[:, :, ::-1].astype("f") / 255
        linear = np.ascontiguousarray(
            np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
            dtype="f",
        )
        n, c = np.empty((2, *depth.shape), "f")
        status = node._natural(
            depth.shape[1],
            depth.shape[0],
            linear,
            1,
            0,
            0.65,
            16,
            n,
            c,
            np.empty(3, "f"),
        )
        if status != b"ok":
            raise RuntimeError(status)
        agreement = (np.ptp(stack, axis=0) < 2) & (stack.min(0) >= 0)
        confidence = cv.GaussianBlur(agreement.astype("f"), (0, 0), 6)
        g = np.median(stack, axis=0)
        g = cv.inpaint(g, (g < 0).astype("uint8"), 3, cv.INPAINT_NS)
        g = cv.medianBlur(g, 5)
        shown = []
        results = dict(variants(n, g, confidence))
        for mode, result in results.items():
            scores.append(
                dict(
                    scene=name,
                    mode=mode,
                    valid=valid.mean(),
                    agreement=agreement.mean(),
                    **metrics(result, depth, n),
                )
            )
            if mode in ("natural", "split", "matched"):
                shown.append(display(result))
        for mode, value, coverage in sparse_probe(
            [v[sl] for v in images], g, agreement
        ):
            scores.append(
                dict(
                    scene=name,
                    mode=mode,
                    valid=valid.mean(),
                    agreement=coverage,
                    **metrics(fuse(n, value), depth, n),
                )
            )
        if name in ("Aloe", "Cloth1", "Plastic", "Wood1"):
            samples(node, out, name, results)
            panels.append((name, im[:, :, ::-1], display(depth - depth.mean()), *shown))
    save(out / "physical.csv", scores)
    gallery(out, panels)


def gallery(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    sheet = Image.new("RGB", (1250, 65 + 313 * len(panels)), "#112132")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, title in enumerate(
        [
            "Photo",
            "Reference disparity",
            "Natural Image",
            "Split bands",
            "Matched preview",
        ]
    ):
        d.text((15 + j * 247, 15), title, font=font, fill="white")
    for i, (name, *imgs) in enumerate(panels):
        y = 73 + 313 * i
        d.text((15, y - 24), name, font=font, fill="#ffcd82")
        for j, a in enumerate(imgs):
            img = Image.fromarray(a)
            img.thumbnail((232, 280))
            sheet.paste(img, (15 + j * 247, y))
    d.text(
        (15, sheet.height - 25),
        "Middlebury 2006 • Scharstein and Pal • Three lighting conditions, stereo geometry, individual display stretches",
        font=font,
        fill="white",
    )
    sheet.save(out / "physical.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.folder, args.output)
