"""Predict the signed value difference from facing or opposite strips alone."""

import argparse
from pathlib import Path

import torch
from probe import corr, table
from transport import (
    KEYS,
    OFFSETS,
    SIDE,
    B,
    N,
    energies,
    indices,
    load_model,
    luma,
    novel,
    projectors,
    read,
    run,
    targets,
)


def strips(x, sign):
    _, y = luma(x)
    patches = y.reshape(N, B, N, B).permute(0, 2, 1, 3).reshape(-1, B, B)
    result = []
    for dx, dy in OFFSETS.values():
        a = patches if dx else patches.transpose(-1, -2)
        if sign * (dx + dy) < 0:
            a = a.flip(-1)
        a = a[:, :, :3].flatten(1)
        mu = a.mean(1, keepdim=True)
        centered = a - mu
        std = centered.square().mean(1, keepdim=True).sqrt()
        result.append(
            torch.cat([mu, std, centered / (std + 0.04), torch.ones_like(mu)], 1)
        )
    return torch.stack(result)


@torch.inference_mode()
def main(args):
    net = load_model(args.weights)
    idx = indices("cuda")
    project = projectors(net)
    files = sorted(args.gallery.glob("*/source.jpg"), key=lambda p: int(p.parent.name))
    if len(files) != 284:
        raise ValueError("Expected the 284-image reference gallery")
    sides = {"near": 1, "far": -1}
    gram, rhs = {}, {}
    for path in files[::3]:
        x = net.image2tensor(read(path), SIDE)[0].cuda()
        v = {}
        run(net, x, idx, capture=v)
        y = torch.stack([v[k] for k in range(6)]).double()
        for name, sign in sides.items():
            a = strips(x, sign).double()
            at = a.transpose(1, 2)
            gram[name] = gram.get(name, 0) + at @ a
            rhs[name] = rhs.get(name, 0) + at @ y
    fits = {}
    for name, g in gram.items():
        diag = g.diagonal(dim1=1, dim2=2)[:, :-1]
        tr = diag.sum(1) - g[:, -1, :-1].square().sum(1) / g[:, -1, -1]
        diag.add_(0.001 * tr[:, None] / diag.shape[1])
        fits[name] = torch.linalg.solve(g, rhs[name]).float()
    rows = []

    def measure(key, image, case=None):
        x = net.image2tensor(image, SIDE)[0].cuda()
        v = {}
        ref = run(net, x, idx, capture=v)
        values = torch.stack([v[k] for k in range(6)])
        preds = {name: strips(x, sign) @ fits[name] for name, sign in sides.items()}
        scores, _ = energies(values, preds, idx, project)
        for j, (name, pred) in enumerate(preds.items()):
            y = run(net, x, idx, "image_odd", pred)
            mask = (
                torch.as_tensor(case.mask, device=x.device)
                if case
                else torch.ones_like(ref, dtype=torch.bool)
            )
            row = {
                "case": key,
                "side": name,
                "output_r": corr(y[mask], ref[mask]).item(),
                "truth_r": None,
            }
            if case:
                row["truth_r"] = corr(
                    y[mask],
                    torch.as_tensor(case.truth, dtype=torch.float32, device=x.device)[
                        mask
                    ],
                ).item()
            for (block, h), s in zip(KEYS, scores, strict=True):
                row[f"{block}.{h}"] = s[2 + j]
            rows.append(row)

    for case in [*targets(sweep=True), *novel()]:
        measure(case.name, case.image, case)
    for i, path in enumerate(files):
        if i % 3:
            measure("ref_" + path.parent.name, read(path))
        if i % 50 == 0:
            print(i, flush=True)
    table(args.out / "strips.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "gallery", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
