"""Replace a fixed family of patch operators together on a second pass."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from probe import CHECKPOINT, LABELS, N, corr, kernels, table
from stimuli import SIDE, heads, targets


@torch.inference_mode()
def main(args):
    from depth_anything_v2.dpt import DepthAnythingV2

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("unexpected checkpoint")
    net = DepthAnythingV2("vits", 64, [48, 96, 192, 384])
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net.eval().cuda()
    choice = json.loads((args.out / "selection.json").read_text())
    blocks = {
        i: [h for h, name in enumerate(row) if name == "local"]
        for i, row in enumerate(choice)
        if "local" in row
    }
    family = [(i, h) for i, group in blocks.items() for h in group]
    if len(family) != 6:
        raise ValueError("Expected six local heads for the pinned calibration set")
    print(family)
    sweep = []
    rows = []
    inputs = list(targets())
    if args.heads:
        inputs.extend(heads(args.heads))
    inputs.extend(targets(sweep=True))
    for case in inputs:
        if (case.calibration and case.name != "sphere") or case.name == "paint":
            continue
        x = net.image2tensor(case.image, SIDE)[0].cuda()
        ops, _ = kernels(x)
        mask = torch.as_tensor(case.mask, device=x.device)
        truth = torch.as_tensor(case.truth, dtype=torch.float32, device=x.device)[mask]
        ref = net(x)[:, mask]
        trials = [
            (mode, 63) for mode in ("local", "keep_cls", "zero", "uniform", "replay")
        ]
        if case.name in ("relit", "sphere"):
            trials.extend(("local", bits) for bits in range(63))
        for mode, bits in trials:
            selected = {}
            for k, (i, h) in enumerate(family):
                if bits & (1 << k):
                    selected.setdefault(i, []).append(h)
            hooks = []

            def stage(index, mode=mode, ops=ops, hooks=hooks, selected=selected):
                subset = selected[index]

                def source(module, args, out):
                    nonlocal replacement
                    q, k, v = out.reshape(N * N + 1, 3, 6, 64).permute(1, 2, 0, 3)
                    if mode == "replay":
                        replacement = ((q / 8) @ k.transpose(-1, -2)).softmax(-1) @ v
                        replacement = replacement[subset, 1:]
                    elif mode == "keep_cls":
                        mass = ((q / 8) @ k.transpose(-1, -2)).softmax(-1)[
                            subset, 1:, :1
                        ]
                        local = ops[LABELS.index("local")] @ v[subset, 1:]
                        replacement = mass * v[subset, :1] + (1 - mass) * local
                    elif mode == "zero":
                        replacement = 0
                    else:
                        replacement = ops[LABELS.index(mode)] @ v[subset, 1:]

                def project(module, args):
                    out = args[0].clone()
                    out.view(N * N + 1, 6, 64)[1:, subset] = (
                        replacement if mode == "zero" else replacement.transpose(0, 1)
                    )
                    return (out,)

                replacement = None
                attn = net.pretrained.blocks[index].attn
                hooks.append(attn.qkv.register_forward_hook(source))
                hooks.append(attn.proj.register_forward_pre_hook(project))

            try:
                for index in selected:
                    stage(index)
                full = net(x)
                result = full[:, mask]
            finally:
                for hook in hooks:
                    hook.remove()
            if mode == "replay":
                torch.testing.assert_close(result, ref, rtol=0, atol=0)
            if case.name in ("relit", "sphere") and mode == "local":
                sweep.append(
                    {
                        "case": case.name,
                        "bits": bits,
                        "heads": " ".join(
                            f"{i}.{h}" for i, group in selected.items() for h in group
                        ),
                        "truth_r": corr(result, truth).item(),
                    }
                )
                if bits == 63:
                    np.save(
                        args.out / (case.name + "_local.npy"), full[0].cpu().numpy()
                    )
            if case.calibration or bits != 63:
                continue
            rows.append(
                {
                    "case": case.name,
                    "mode": mode,
                    "output_r": corr(result, ref).item(),
                    "truth_r": corr(result, truth).item(),
                    "rmse": (result - ref).square().mean().sqrt().item(),
                }
            )
    table(args.out / "group.csv", rows)
    table(args.out / "subsets.csv", sweep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--heads", type=Path)
    main(p.parse_args())
