"""Inject value changes from matched perturbations of opposite patch edges."""

import argparse
from pathlib import Path

import torch
from directions import OFFSETS, SIDE, load_model, targets
from probe import corr, table
from transport import KEYS, B, N, indices, projectors, read, run


def noise_fields(seed, device):
    """Matched RGB perturbations in normalized input coordinates, without clipping."""
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn((1, 3, N, B, N, B), generator=generator, device=device)
    noise = (
        noise
        * noise.new_tensor([0.04 / 0.229, 0.04 / 0.224, 0.04 / 0.225])[
            None, :, None, None, None, None
        ]
    )
    fields = {}
    for axis, key in [(3, (0, 1)), (5, (1, 0))]:
        near = noise.clone()
        near.narrow(axis, 3, B - 3).zero_()
        fields[key] = near.reshape(1, 3, SIDE, SIDE)
        fields[tuple(-v for v in key)] = near.flip(axis).reshape(1, 3, SIDE, SIDE)
    return fields


def inject(net, x, delta):
    hooks = []

    def install(i):
        def add(module, args, out):
            copy = out.clone()
            values = copy[0, 1:, 768:].view(N * N, 6, 64)
            for k, (block, h) in enumerate(KEYS):
                if i == block:
                    values[:, h].add_(delta[k])
            return copy

        hooks.append(net.pretrained.blocks[i].attn.qkv.register_forward_hook(add))

    try:
        for i in sorted({b for b, _ in KEYS}):
            install(i)
        return net(x)[0]
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def main(args):
    net = load_model(args.weights)
    project = projectors(net)
    idx = indices("cuda")
    files = sorted(args.gallery.glob("*/source.jpg"), key=lambda f: int(f.parent.name))
    held = [p for i, p in enumerate(files) if i % 3]
    if len(held) != 189:
        raise ValueError("unexpected gallery")
    rows = []

    def evaluate(key, image, seed, case=None):
        x = net.image2tensor(image, SIDE)[0].cuda()
        v = {}
        ref = run(net, x, idx, capture=v)
        if seed == 0:
            torch.testing.assert_close(
                inject(net, x, torch.zeros_like(torch.stack(list(v.values())))),
                ref,
                atol=0,
                rtol=0,
            )
        perturbed = {}
        for edge, noise in noise_fields(seed, x.device).items():
            perturbed[edge] = {}
            run(net, x + noise, idx, capture=perturbed[edge])
        for label, sign in (("facing", 1), ("opposite", -1)):
            delta = torch.stack(
                [
                    perturbed[dx * sign, dy * sign][k] - v[k]
                    for k, (dx, dy) in enumerate(OFFSETS.values())
                ]
            )
            power = (
                (delta @ project.transpose(1, 2)).square().mean((1, 2)).sqrt().tolist()
            )
            y = inject(net, x, delta)
            record = {
                "case": key,
                "edge": label,
                "output_r": corr(y.flatten(), ref.flatten()).item(),
                "rmse": (y - ref).square().mean().sqrt().item(),
                "truth_r": None,
            }
            if case:
                mask = torch.as_tensor(case.mask, device=x.device)
                truth = torch.as_tensor(
                    case.truth, dtype=torch.float32, device=x.device
                )
                record["truth_r"] = corr(y[mask], truth[mask]).item()
            record.update(
                {f"{i}.{h}": a for (i, h), a in zip(KEYS, power, strict=True)}
            )
            rows.append(record)

    for i, case in enumerate(targets(sweep=True)):
        evaluate(case.name, case.image, i, case)
    for i, path in enumerate(held):
        if i % 30 == 0:
            print(i, flush=True)
        evaluate("ref_" + path.parent.name, read(path), i + 16)
    table(args.out / "edges.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "gallery", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
