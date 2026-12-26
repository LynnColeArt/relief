"""Apply the fixed six-head substitutions to the existing render cohort."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from directions import SIDE, calibrate, load_model, trial
from multiscale_heads import project
from portrait.volume import corr
from probe import table
from scipy.ndimage import gaussian_filter, minimum_filter


@torch.inference_mode()
def run(args):
    net = load_model(args.weights)
    index, g, ops = calibrate(net)
    with args.review.open() as f:
        keys = [r["key"] for r in map(json.loads, f) if r["partition"] == "test"]
    rows = []
    for i, key in enumerate(keys):
        if i % 25 == 0:
            print(i, len(keys), flush=True)
        image = cv2.imread(
            str(args.heads / "data/flame-comfy-dns-1000-v2" / (key + "-source.png"))
        )
        x = net.image2tensor(image, SIDE)[0].cuda()
        outputs = {}
        for mode in ["native", "gaussian", "shift", "stencil", "reverse"]:
            y = trial(net, x, mode, index, g, ops)
            outputs[mode] = (
                torch.nn.functional.interpolate(
                    y[None, None], image.shape[:2], mode="bilinear", align_corners=True
                )[0, 0]
                .cpu()
                .numpy()
                .astype(float)
            )
        truth, mask, face, _ = project(args.heads, key)
        dy, dx = np.gradient(truth * len(mask))
        region = (
            face
            & minimum_filter(mask, size=33)
            & minimum_filter(np.hypot(dx, dy) < 2, size=9)
        )

        def detail(a, region=region):
            return (a - gaussian_filter(a, 4))[region]

        t = detail(truth)
        ref = outputs["native"]
        baseline = detail(ref)
        for mode, y in outputs.items():
            d = detail(y)
            rows.append(
                {
                    "key": key,
                    "mode": mode,
                    "truth_r": corr(y[mask], truth[mask]),
                    "face_r": corr(d, t),
                    "output_r": corr(y[mask], ref[mask]),
                    "detail_agreement": corr(d, baseline),
                }
            )
    table(args.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "heads", "review", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
