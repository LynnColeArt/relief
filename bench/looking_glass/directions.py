"""Causal tests of stationary directional mixing in six frozen attention heads."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from probe import CHECKPOINT, N, corr, table
from stimuli import SIDE, Target, heads, srgb, targets

# Zero-based block and head, followed by image-right and image-down offsets.
OFFSETS = {
    (1, 1): (1, 0),
    (2, 3): (-1, 0),
    (3, 1): (0, 1),
    (3, 4): (0, -1),
    (3, 5): (-1, 0),
    (4, 5): (1, 0),
}
R = 3
MODES = (
    "gaussian",
    "shift",
    "reverse",
    "axis",
    "first_four",
    "last_two",
    "stencil",
    "even",
    "native",
)


def novel():
    y, x = np.mgrid[:SIDE, :SIDE] - (SIDE - 1) / 2
    for name, cx, cy, a, b, depth in [
        ("ellipse", -39, 30, 178, 117, 120),
        ("bumpy", 42, -26, 132, 170, 104),
    ]:
        u = (x - cx) / a
        v = (y - cy) / b
        f = np.sqrt(np.maximum(1 - u * u - v * v, 0))
        z = depth * f
        if name == "bumpy":
            z = z + 4 * np.sin(13 * u) * np.cos(9 * v) * f
        q, p = np.gradient(z)
        for i in range(16):
            theta = (i + 0.5) * np.pi / 8
            intensity = 0.1 + 0.72 * np.maximum(
                0,
                (1 - p * np.cos(theta) - q * np.sin(theta))
                / np.sqrt(2 * (1 + p * p + q * q)),
            )
            image = srgb(np.where(f > 0, intensity, 0.18))
            yield Target(f"{name}_{i}", np.repeat(image[..., None], 3, 2), z, f > 0.25)


def stencil(a):
    """Mean relative attention on interior queries. No wraparound."""
    n = N - 2 * R
    y, x = torch.meshgrid(
        torch.arange(R, N - R, device=a.device),
        torch.arange(R, N - R, device=a.device),
        indexing="ij",
    )
    d = torch.arange(-R, R + 1, device=a.device)
    offsets = (N * d[:, None] + d[None, :]).flatten()
    q = (N * y + x).reshape(n * n, 1)
    return a[q, q + offsets].mean(0).view(len(d), len(d))


def grid(device):
    y, x = torch.meshgrid(
        torch.arange(N, device=device), torch.arange(N, device=device), indexing="ij"
    )

    def index(dx, dy):
        return ((y + dy).clamp(0, N - 1) * N + (x + dx).clamp(0, N - 1)).flatten()

    xy = torch.stack([x.flatten(), y.flatten()], 1).float()
    g = (-0.5 * (xy[:, None] - xy[None]).square().sum(-1)).softmax(1)
    return index, g


def fixed(w, index):
    """Reference dense matrix for a compact stencil with replicated edges."""
    m = w.new_zeros(N * N, N * N)
    rows = torch.arange(N * N, device=w.device)
    for j in range(-R, R + 1):
        for i in range(-R, R + 1):
            m[rows, index(i, j)] += w[j + R, i + R]
    return m / w.sum()


def trial(net, x, mode, index, gaussian, ops, observed=None):
    hooks = []

    def install(block, keys):
        attn = net.pretrained.blocks[block].attn
        values = None

        def source(module, args, out):
            nonlocal values
            q, k, values = out.reshape(N * N + 1, 3, 6, 64).permute(1, 2, 0, 3)
            if observed is not None:
                a = ((q / 8) @ k.transpose(-1, -2)).softmax(-1)
                for key in keys:
                    observed[key] = stencil(a[key[1], 1:, 1:])

        def apply(module, args):
            if mode == "native":
                return None
            out = args[0].clone()
            view = out.view(N * N + 1, 6, 64)
            for key in keys:
                h = key[1]
                dx, dy = OFFSETS[key]
                v = values[h, 1:]
                first = key not in ((3, 5), (4, 5))
                if (
                    mode == "gaussian"
                    or (mode == "first_four" and not first)
                    or (mode == "last_two" and first)
                ):
                    t = gaussian @ v
                elif mode == "reverse":
                    t = v[index(-dx, -dy)]
                elif mode == "axis":
                    t = (v[index(dx, dy)] + v[index(-dx, -dy)]) * 0.5
                elif mode in ("shift", "first_four", "last_two"):
                    t = v[index(dx, dy)]
                elif mode in ("stencil", "even"):
                    t = ops[mode, key] @ v
                elif mode.startswith("rank"):
                    # Restore leading singular components of the *output*
                    # residual. A diagnostic requiring the learned operator.
                    rank = int(mode[4:])
                    g = gaussian @ v
                    delta = view[1:, h] - g
                    _, vec = torch.linalg.eigh(delta.T @ delta)
                    basis = vec[:, -rank:]
                    t = g + (delta @ basis) @ basis.T
                else:
                    raise ValueError(mode)
                view[1:, h] = t
            return (out,)

        hooks.append(attn.qkv.register_forward_hook(source))
        hooks.append(attn.proj.register_forward_pre_hook(apply))

    try:
        for block in sorted({i for i, h in OFFSETS}):
            install(block, [key for key in OFFSETS if key[0] == block])
        return net(x)[0]
    finally:
        for hook in hooks:
            hook.remove()


def load_model(weights):
    from depth_anything_v2.dpt import DepthAnythingV2

    if hashlib.sha256(weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("unexpected checkpoint")
    net = DepthAnythingV2("vits", 64, [48, 96, 192, 384])
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval().cuda()


def calibrate(net):
    index, g = grid("cuda")
    plane = net.image2tensor(next(targets()).image, SIDE)[0].cuda()
    observed = {}
    trial(net, plane, "native", index, g, {}, observed)
    ops = {("stencil", k): fixed(w, index) for k, w in observed.items()}
    return index, g, ops


@torch.inference_mode()
def run(args):
    net = load_model(args.weights)
    index, g = grid("cuda")
    args.out.mkdir()
    ops = {}
    cases = [next(targets()), *targets(sweep=True), *novel()]
    if args.heads:
        cases.extend(heads(args.heads))
    rows = []
    weights = []
    for case in cases:
        print(case.name, flush=True)
        x = net.image2tensor(case.image, SIDE)[0].cuda()
        observed = {}
        ref = trial(net, x, "native", index, g, ops, observed)
        torch.testing.assert_close(ref, net(x)[0], atol=0, rtol=0)
        for key, w in observed.items():
            if case.name == "plane":
                ops["stencil", key] = fixed(w, index)
                ops["even", key] = fixed((w + w.flip((0, 1))) / 2, index)
            weights.append(
                {
                    "case": case.name,
                    "block": key[0],
                    "head": key[1],
                    **{
                        f"d{i - R}_{j - R}": value
                        for j, row in enumerate(w.tolist())
                        for i, value in enumerate(row)
                    },
                }
            )
        if case.name == "plane":
            continue
        mask = torch.as_tensor(case.mask, device=x.device)
        truth = torch.as_tensor(case.truth, device=x.device, dtype=torch.float32)[mask]
        modes = list(MODES)
        if case.name in ("light_2", "light_4", "light_10"):
            modes.extend(f"rank{k}" for k in [1, 2, 4, 8, 16, 32, 64])
        maps = {"input": case.image, "truth": case.truth, "mask": case.mask}
        for mode in modes:
            full = ref if mode == "native" else trial(net, x, mode, index, g, ops)
            z = full[mask]
            rows.append(
                {
                    "case": case.name,
                    "mode": mode,
                    "truth_r": corr(z, truth).item(),
                    "output_r": corr(z, ref[mask]).item(),
                    "rmse": (z - ref[mask]).square().mean().sqrt().item(),
                }
            )
            if mode in ("native", "gaussian", "shift", "stencil", "reverse"):
                maps[mode] = full.cpu().numpy()
        if case.name in ("light_4", "ellipse_4", "bumpy_4", "head_01"):
            np.savez(args.out / (case.name + ".npz"), **maps)
        table(args.out / "directions.csv", rows)
        table(args.out / "stencils.csv", weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--heads", type=Path)
    run(p.parse_args())
