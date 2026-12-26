"""Separate signed and symmetric transport, then predict signed transport from pixels."""

import argparse
from pathlib import Path

import torch
from directions import OFFSETS, SIDE, N, grid, load_model, novel, targets
from probe import corr, table
from torch.nn import functional as F

KEYS = list(OFFSETS)
B = 14


def read(path):
    import cv2

    im = cv2.imread(str(path))
    h, w = im.shape[:2]
    n = min(h, w)
    y, x = (h - n) // 2, (w - n) // 2
    return im[y : y + n, x : x + n]


def luma(x):
    rgb = (
        x * x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        + x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    )
    return rgb, (
        rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
    ).sum(1)


def inputs(x):
    rgb, y = luma(x)
    p = F.pixel_unshuffle(y[:, None], B)[0].flatten(1).T
    mu = p.mean(1, keepdim=True)
    ac = p - mu
    norm = ac.square().mean(1, keepdim=True).sqrt()
    local = ac / (0.04 + norm)
    j, i = torch.meshgrid(
        torch.linspace(-1, 1, B, device=x.device),
        torch.linspace(-1, 1, B, device=x.device),
        indexing="ij",
    )
    basis = torch.stack([i, j, i * j, i.square(), j.square()]).flatten(1)
    moments = local @ basis.T / B**2
    stats = torch.cat([mu, norm, moments], 1)
    return {
        "mean": mu,
        "moments": stats,
        "pixels": p,
        "contrast": torch.cat([stats, local], 1),
        "rgb": F.pixel_unshuffle(rgb, B)[0].flatten(1).T,
    }


def parts(v, forward, backward):
    plus, minus = v[forward], v[backward]
    odd = (plus - minus) * 0.5
    even = (plus + minus) * 0.5
    return odd, even


def indices(device):
    index, _ = grid(device)
    return [(index(dx, dy), index(-dx, -dy)) for dx, dy in OFFSETS.values()]


def run(net, x, idx, mode="native", pred=None, capture=None):
    hooks = []

    def install(i):
        attn = net.pretrained.blocks[i].attn
        values = None

        def source(module, args, out):
            nonlocal values
            values = out[0, 1:, 768:].reshape(N * N, 6, 64)

        def project(module, args):
            if mode != "native":
                out = args[0].clone()
                fields = out.view(N * N + 1, 6, 64)[1:]
            for k, (block, head) in enumerate(KEYS):
                if block != i:
                    continue
                v = values[:, head]
                if capture is not None:
                    capture[k] = v
                if mode == "native":
                    continue
                f, b = idx[k]
                odd, even = parts(v, f, b)
                if mode == "shift":
                    y = v[f]
                elif mode == "center":
                    y = v
                elif mode == "even":
                    y = even
                elif mode == "first":
                    y = v + odd
                elif mode == "image_odd":
                    y = even + parts(pred[k], f, b)[0]
                elif mode == "image_delta":
                    y = v + pred[k, f] - pred[k]
                elif mode == "image_full":
                    y = pred[k, f]
                else:
                    raise ValueError(mode)
                fields[:, head] = y
            return None if mode == "native" else (out,)

        hooks.append(attn.qkv.register_forward_hook(source))
        hooks.append(attn.proj.register_forward_pre_hook(project))

    try:
        for i in sorted({i for i, _ in KEYS}):
            install(i)
        return net(x)[0]
    finally:
        for handle in hooks:
            handle.remove()


def train(net, paths, idx):
    # Stream normal equations with an intercept. Keep individual images private.
    sums = {}
    for path in paths:
        x = net.image2tensor(read(path), SIDE)[0].cuda()
        values = {}
        run(net, x, idx, capture=values)
        y = torch.cat([values[k] for k in range(6)], 1).double()
        for name, z in inputs(x).items():
            a = F.pad(z.double(), (0, 1), value=1)
            if name not in sums:
                sums[name] = [a.T @ a, a.T @ y]
            else:
                sums[name][0].add_(a.T @ a)
                sums[name][1].add_(a.T @ y)
    fits = {}
    for name, (gram, rhs) in sums.items():
        centered = gram[:-1, :-1].trace() - gram[-1, :-1].square().sum() / gram[-1, -1]
        gram.diagonal()[:-1].add_(0.001 * centered / (len(gram) - 1))
        fits[name] = torch.linalg.solve(gram, rhs).float()
    return fits


def projectors(net):
    # Frobenius energy after the head's share of W_O and LayerScale.
    matrices = []
    for i, h in KEYS:
        block = net.pretrained.blocks[i]
        w = block.attn.proj.weight[:, h * 64 : (h + 1) * 64]
        matrices.append(w * block.ls1.gamma[:, None])
    return torch.stack(matrices)


def energies(values, predictions, idx, project):
    def odd(y):
        return torch.stack([parts(a, *pair)[0] for a, pair in zip(y, idx, strict=True)])

    def energy(y):
        return ((y.transpose(1, 2) @ y) * gram).sum((1, 2))

    gram = project.transpose(1, 2) @ project
    target = odd(values)
    even = torch.stack(
        [parts(a, *pair)[1] for a, pair in zip(values, idx, strict=True)]
    )
    result = {"odd": energy(target), "curvature": energy(even - values)}
    for name, y in predictions.items():
        result[name] = energy(target - odd(y))
    return torch.stack(list(result.values()), 1).cpu().tolist(), list(result)


def predict(features, fits):
    return {
        name: (F.pad(x, (0, 1), value=1) @ fits[name])
        .view(N * N, 6, 64)
        .transpose(0, 1)
        for name, x in features.items()
    }


@torch.inference_mode()
def main(args):
    net = load_model(args.weights)
    idx = indices("cuda")
    project = projectors(net)
    args.out.mkdir()
    files = sorted(args.gallery.glob("*/source.jpg"), key=lambda p: int(p.parent.name))
    if len(files) != 284:
        raise ValueError("Expected the 284-image reference gallery")
    fits = train(net, files[::3], idx)
    print("fit", len(files[::3]), flush=True)
    rows = []
    probes = []

    def evaluate(key, image, mask=None, truth=None):
        x = net.image2tensor(image, SIDE)[0].cuda()
        v = {}
        ref = run(net, x, idx, capture=v)
        values = torch.stack([v[k] for k in range(6)])
        pred = predict(inputs(x), fits)
        scores, labels = energies(values, pred, idx, project)
        for (i, h), scores_h in zip(KEYS, scores, strict=True):
            probes.append(
                {
                    "case": key,
                    "head": f"{i}.{h}",
                    **dict(zip(labels, scores_h, strict=True)),
                }
            )
        if mask is None:
            mask = torch.ones_like(ref, dtype=torch.bool)
        else:
            mask = torch.as_tensor(mask, device=x.device)
            truth = torch.as_tensor(truth, device=x.device, dtype=torch.float32)[mask]
        for mode in (
            "native",
            "shift",
            "center",
            "even",
            "first",
            "image_odd",
            "image_delta",
            "image_full",
        ):
            y = ref if mode == "native" else run(net, x, idx, mode, pred["contrast"])
            rows.append(
                {
                    "case": key,
                    "mode": mode,
                    "output_r": corr(y[mask], ref[mask]).item(),
                    "truth_r": corr(y[mask], truth).item()
                    if truth is not None
                    else None,
                    "rmse": (y[mask] - ref[mask]).square().mean().sqrt().item(),
                }
            )

    for case in [*targets(sweep=True), *novel()]:
        evaluate(case.name, case.image, case.mask, case.truth)
    table(args.out / "analytic.csv", rows)
    for i, path in enumerate(files):
        if i % 3 == 0:
            continue
        if i % 25 == 0:
            print(i, flush=True)
        evaluate("ref_" + path.parent.name, read(path))
    table(args.out / "causal.csv", rows)
    table(args.out / "energy.csv", probes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "gallery", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
