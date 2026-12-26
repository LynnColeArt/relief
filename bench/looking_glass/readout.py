"""Read out signed corrugation height from frozen features, across phases."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from probe import CHECKPOINT, N, corr, table
from stimuli import SIDE, srgb
from torch.nn import functional as F


def sample(net, cycles, phase, light):
    # Horizontal variation only. Normalized height and fixed peak slope.
    x = np.arange(SIDE) - (SIDE - 1) / 2
    theta = x * 2 * np.pi * cycles / SIDE + phase
    slope = 0.48 * np.cos(theta)
    radiance = 0.10 + 0.72 * (1 - light * slope) / np.sqrt(2 * (1 + slope * slope))
    image = np.tile(srgb(radiance)[None, :, None], (SIDE, 1, 3))
    target = torch.tensor(np.sin(theta), device="cuda").view(N, 14).mean(1).repeat(N, 1)
    return net.image2tensor(image, SIDE)[0].cuda(), target[2:-2, 2:-2].flatten()


def features(net, x):
    values = {}

    def record(name):
        def hook(module, args, out):
            if out.ndim == 3:
                z = out[:, -N * N :].transpose(1, 2).reshape(len(x), -1, N, N)
            else:
                z = F.adaptive_avg_pool2d(out, (N, N))
            values[name] = (
                z[:, :, 2:-2, 2:-2]
                .permute(0, 2, 3, 1)
                .reshape(len(x), -1, z.shape[1])
                .double()
            )

        return hook

    record("pixels")(None, None, F.pixel_unshuffle(x[:, :1], 14))
    modules = {"patch": net.pretrained.patch_embed}
    modules.update({f"block{i}": b for i, b in enumerate(net.pretrained.blocks)})
    modules.update(
        {
            f"fusion{i}": getattr(net.depth_head.scratch, f"refinenet{i}")
            for i in (4, 3, 2, 1)
        }
    )
    final = net.depth_head.scratch
    modules.update(
        {
            "conv": final.output_conv1,
            "pre_relu": final.output_conv2[0],
            "penultimate": final.output_conv2[1],
            "projection": final.output_conv2[2],
        }
    )
    handles = [
        module.register_forward_hook(record(name)) for name, module in modules.items()
    ]
    try:
        depth = net(x)
    finally:
        for h in handles:
            h.remove()
    record("depth")(None, None, depth[:, None])
    return values


def fit(a, y):
    x = a.flatten(0, 1)
    mu = x.mean(0)
    x = x - mu
    gram = x.T @ x
    gram.diagonal().add_(0.001 * gram.trace() / len(gram))
    w = torch.linalg.solve(gram, x.T @ y.flatten())
    return lambda b: (b - mu) @ w


@torch.inference_mode()
def main(weights, out):
    from depth_anything_v2.dpt import DepthAnythingV2

    if hashlib.sha256(weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("unexpected checkpoint")
    net = DepthAnythingV2("vits", 64, [48, 96, 192, 384])
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval().cuda()
    rows = []
    for cycles in (3, 6, 12):
        # The opposite-light image at phase t is identical to the
        # training-light image at phase t+pi, with opposite height.
        phases = np.arange(4) * np.pi / 2
        specs = [(t, 1) for t in phases] + [
            (t + np.pi / 4, l) for l in (1, -1) for t in phases
        ]
        inputs, labels = zip(
            *(sample(net, cycles, t, l) for t, l in specs), strict=True
        )
        x, y = torch.cat(inputs), torch.stack(labels)
        assert torch.equal(x[8:], x[4:8].roll(2, 0))
        acts = features(net, x)
        d = acts["depth"][4:8, :, 0]
        centered = d - acts["depth"][:4, :, 0].mean(0)
        for key, z in acts.items():
            pred = fit(z[:4], y[:4])(z[4:])
            r = corr(pred, y[4:])
            rows.append(
                {
                    "cycles": cycles,
                    "layer": key,
                    "same_light": r[:4].mean().item(),
                    "opposite_light": r[4:].mean().item(),
                    "centered_r": corr(centered, y[4:8]).mean().item(),
                    "raw_abs": corr(d, y[4:8]).abs().mean().item(),
                    "raw_depth": corr(acts["depth"][4:8, :, 0], y[4:8]).mean().item(),
                }
            )
        print(cycles, rows[-1], flush=True)
    table(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.weights, args.out)
