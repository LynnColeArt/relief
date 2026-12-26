"""Teacher agreement on square center crops of the existing Joint gallery."""

import argparse
from pathlib import Path

import cv2
import torch
from directions import SIDE, calibrate, load_model, trial
from probe import corr, table
from scipy.ndimage import gaussian_filter


@torch.inference_mode()
def run(args):
    net = load_model(args.weights)
    index, g, ops = calibrate(net)
    rows = []
    files = sorted(args.gallery.glob("*/source.jpg"), key=lambda f: int(f.parent.name))
    if not files:
        raise ValueError("No gallery images")
    for i, path in enumerate(files):
        if i % 50 == 0:
            print(i, len(files), flush=True)
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        side = min(h, w)
        y, x = (h - side) // 2, (w - side) // 2
        data = net.image2tensor(im[y : y + side, x : x + side], SIDE)[0].cuda()

        def detail(a):
            return (a - torch.from_numpy(gaussian_filter(a.numpy(), 4)))[
                16:-16, 16:-16
            ].flatten()

        ref = net(data)[0].cpu().double()
        high = detail(ref)
        for mode in ("gaussian", "shift", "stencil", "reverse"):
            z = trial(net, data, mode, index, g, ops).cpu().double()
            rows.append(
                {
                    "id": path.parent.name,
                    "mode": mode,
                    "output_r": corr(z.flatten(), ref.flatten()).item(),
                    "detail_agreement": corr(detail(z), high).item(),
                }
            )
    table(args.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "gallery", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
