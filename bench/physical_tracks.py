"""Cross-view tracking of illumination boundaries, using no dense stereo prior."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import save
from physical_fusion import read


def channels(z, scene, view):
    images = np.stack(
        [cv.cvtColor(read(z, scene, view, k), cv.COLOR_BGR2GRAY) for k in (1, 2, 3)]
    ).astype("f")
    images /= np.maximum(images.mean((1, 2), keepdims=True), 1.0)
    brightest = images.max(0)
    return (images + 0.08) / (brightest + 0.08), images[:1]


def tracks(a, b):
    # Correspond along rectified scanlines with a signed horizontal edge
    # and a normalized patch. Require the reverse search to agree.
    matches = []
    for left, right in zip(a, b):

        def features(img):
            sm = cv.GaussianBlur(img, (5, 5), 1.1)
            grad = cv.Sobel(sm, cv.CV_32F, 1, 0) / 8
            mag = abs(grad)
            keep = (mag > 0.055) & (mag == cv.dilate(mag, np.ones((1, 7), "uint8")))
            keep[:5] = keep[-5:] = False
            keep[:, :6] = keep[:, -6:] = False
            y, x = np.where(keep)
            windows = np.lib.stride_tricks.sliding_window_view(sm, (9, 11))[
                y - 4, x - 5
            ].reshape(len(x), 99)
            windows -= windows.mean(1, keepdims=True)
            windows /= np.maximum(np.linalg.norm(windows, axis=1, keepdims=True), 1e-5)
            return (
                x,
                grad[y, x],
                windows,
                np.searchsorted(y, np.arange(img.shape[0] + 1)),
            )

        x, g, w, l = features(left)
        u, h, v, r = features(right)
        for j in range(len(left)):
            a1 = slice(l[j], l[j + 1])
            b1 = slice(r[j], r[j + 1])
            if l[j] == l[j + 1] or r[j] == r[j + 1]:
                continue
            d = x[a1, None] - u[None, b1]
            ok = (d >= 0) & (d < 96) & (g[a1, None] * h[None, b1] > 0)
            similarity = np.where(ok, w[a1] @ v[b1].T, -1.0)
            for i, k in enumerate(similarity.argmax(1)):
                if similarity[i, k] < 0.92 or similarity[:, k].argmax() != i:
                    continue
                if (
                    len(similarity[i]) > 1
                    and similarity[i, k] - np.partition(similarity[i], -2)[-2] < 0.035
                ):
                    continue
                matches.append((j, x[l[j] + i], d[i, k]))
    return np.asarray(matches, dtype=int).reshape(-1, 3)


def run(folder, out):
    rows = []
    for path in sorted(folder.glob("*.zip")):
        with ZipFile(path) as z:
            name = path.stem
            a = channels(z, name, 1)
            b = channels(z, name, 5)
            truth = (
                cv.imdecode(
                    np.frombuffer(z.read(name + "/disp1.png"), np.uint8), 0
                ).astype("f")
                / 3
            )
        for method, left, right in zip(("illumination", "intensity"), a, b):
            points = tracks(left, right)
            if len(points):
                _, idx = np.unique(points[:, :2], axis=0, return_index=True)
                points = points[idx]
            y, x, d = points.T
            known = truth[y, x] > 0
            errors = abs(truth[y, x] - d)[known]
            rows.append(
                {
                    "scene": name,
                    "method": method,
                    "points": len(errors),
                    "within2": int((errors <= 2).sum()),
                    "within5": int((errors <= 5).sum()),
                    "total_error": errors.sum(),
                }
            )
    save(out / "tracks.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.folder, args.output)
