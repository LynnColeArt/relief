"""Estimate per-pixel sensitivity of each projected value at a single source token."""

import argparse
from pathlib import Path

import numpy as np
import torch
from probe import table
from transport import KEYS, SIDE, B, N, load_model, projectors, read


def measure(net, x, project, draws):
    x = x.detach().requires_grad_()
    captured = {}
    handles = []

    def capture(i):
        def hook(module, args, out):
            for k, (b, h) in enumerate(KEYS):
                if b == i:
                    v = out[0, 1 + N * N // 2, 768 + 64 * h : 768 + 64 * (h + 1)]
                    captured[k] = project[k] @ v

        return hook

    try:
        for i in sorted({b for b, _ in KEYS}):
            handles.append(
                net.pretrained.blocks[i].attn.qkv.register_forward_hook(capture(i))
            )
        net(x)
    finally:
        for h in handles:
            h.remove()
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    power = []
    for k in range(len(KEYS)):
        total = x.new_zeros((SIDE, SIDE))
        for _ in range(draws):
            signs = torch.empty_like(captured[k]).bernoulli_(0.5).mul_(2).sub_(1)
            grad = (
                torch.autograd.grad(captured[k], x, signs, retain_graph=True)[0] / std
            )
            total += grad.square().sum((0, 1))
        power.append(total / draws)
    return torch.stack(power).cpu().numpy()


def run(args):
    net = load_model(args.weights).requires_grad_(False)
    torch.manual_seed(42)
    project = projectors(net)
    files = sorted(args.gallery.glob("*/source.jpg"), key=lambda p: int(p.parent.name))
    held = [p for i, p in enumerate(files) if i % 3]
    if len(held) != 189:
        raise ValueError("unexpected gallery")
    rows = []
    maps = []
    start = B * (N // 2)
    for path in held[::6]:
        print(path.parent.name, flush=True)
        x = net.image2tensor(read(path), SIDE)[0].cuda()
        a = measure(net, x, project, args.draws)
        a /= a.sum((1, 2), keepdims=True)
        patch = a[:, start : start + B, start : start + B]
        maps.append(patch)
        for (i, h), p in zip(KEYS, patch, strict=True):
            rows.append(
                {
                    "case": path.parent.name,
                    "head": f"{i}.{h}",
                    "inside": p.sum(),
                    "left": p[:, :3].sum(),
                    "right": p[:, -3:].sum(),
                    "top": p[:3].sum(),
                    "bottom": p[-3:].sum(),
                }
            )
    np.save(args.out / "sensitivity.npy", np.stack(maps))
    table(args.out / "sensitivity.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "gallery", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--draws", default=8, type=int)
    run(p.parse_args())
