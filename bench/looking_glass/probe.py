"""Attention trace, classical affinity competition and causal interventions."""

import argparse
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stimuli import SIDE, heads, targets
from torch.nn import functional as F

CHECKPOINT = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"
LABELS = ["uniform", "identity", "local", "wide", "intensity", "bilateral", "gradient"]
N = SIDE // 14


def relief(path):
    fn = ct.CDLL(str(path.resolve())).relief_natural
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        ct.c_uint8,
        ct.c_float,
        ct.c_float,
        ct.c_size_t,
        plane,
        plane,
        plane,
    ]
    fn.restype = ct.c_char_p

    def run(image, angle=None):
        x = image[:, :, ::-1].astype(np.float32) / 255
        rgb = np.ascontiguousarray(
            np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        )
        z, c = np.empty((2, SIDE, SIDE), np.float32)
        status = fn(
            SIDE,
            SIDE,
            rgb,
            int(angle is None),
            angle or 0,
            0.65,
            16,
            z,
            c,
            np.empty(3, np.float32),
        )
        if status != b"ok":
            raise RuntimeError(status)
        return z

    return run


def kernels(image):
    # Input is the preprocessed image. Undo ImageNet normalization before pooling.
    rgb = (
        image * image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        + image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    )
    gray = F.avg_pool2d(rgb.mean(1), 14)[0]
    y, x = torch.meshgrid(
        torch.arange(N, device=image.device, dtype=torch.float32),
        torch.arange(N, device=image.device, dtype=torch.float32),
        indexing="ij",
    )

    def squared(*features):
        a = torch.stack(features, -1).reshape(N * N, -1)
        return torch.cdist(a, a, compute_mode="donot_use_mm_for_euclid_dist").square()

    d = squared(x, y)
    photo = squared(gray) / (0.12**2)
    grad = squared(*torch.gradient(gray)) / (0.06**2)

    def gaussian(delta):
        return (-0.5 * delta).softmax(-1)

    return torch.stack(
        [
            torch.full_like(d, 1 / (N * N)),
            torch.eye(N * N, device=d.device),
            gaussian(d),
            gaussian(d / 36),
            gaussian(photo),
            gaussian(photo + d / 36),
            gaussian(grad),
        ]
    ), d.sqrt()


class Trace:
    """Read-only hooks. Validate attention reconstruction at the projection input."""

    def __init__(self, net, ops, dist, snapshot):
        self.net, self.ops, self.dist = net, ops, dist
        self.snapshot = snapshot
        self.handles = []
        self.rows = {}
        self.saved = {}
        self.layers = {}
        self.errors = []

    def __enter__(self):
        def capture(name):
            def hook(module, args, out):
                if isinstance(out, torch.Tensor):
                    self.layers[name] = (list(out.shape), out.square().mean().sqrt())
                    if self.snapshot and (
                        name.startswith(("depth_head.", "pretrained.blocks."))
                    ):
                        self.saved[name] = out.detach().cpu()

            return hook

        for name, module in self.net.named_modules():
            self.handles.append(module.register_forward_hook(capture(name)))
        for i, block in enumerate(self.net.pretrained.blocks):
            self.handles.append(block.attn.qkv.register_forward_hook(self.attention(i)))
            self.handles.append(block.attn.proj.register_forward_pre_hook(self.verify))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def attention(self, i):
        def hook(module, args, out):
            _, tokens, width = out.shape
            assert tokens == N * N + 1 and width == 3 * 384
            q, k, v = out.reshape(tokens, 3, 6, 64).permute(1, 2, 0, 3)
            a = ((q / 8) @ k.transpose(-1, -2)).softmax(-1)
            self.expected = (a @ v).transpose(0, 1).reshape(1, tokens, 384)
            if self.snapshot:
                self.saved[f"attention.{i}"] = a.cpu()
            patch = a[:, 1:, 1:]
            # Hellinger affinity after conditioning on image keys.
            mass = patch.sum(-1, keepdim=True)
            p = patch / mass.clamp_min(1e-30)
            affinity = (p.sqrt().flatten(1) @ self.ops.sqrt().flatten(1).T) / (N * N)
            self.rows[i] = torch.cat(
                [
                    a[:, 1:, 0].mean(1, keepdim=True),
                    (p * self.dist).sum(-1).mean(1, keepdim=True),
                    affinity,
                ],
                1,
            )

        return hook

    def verify(self, module, args):
        self.errors.append((self.expected - args[0]).abs().max())


def replace(index, mode, ops, choice):
    # The six batch items test six separate single-head interventions.
    # Keep the CLS query intact. For a filter, replace all patch rows,
    # eliminating patch-to-CLS attention and preserving learned values.
    def qkv(module, args, out):
        v = out[0].reshape(N * N + 1, 3, 6, 64)[1:, 2].transpose(0, 1)
        nonlocal_values[0] = ops[choice[index]] @ v

    def proj(module, args):
        out = args[0].clone()
        if mode == "joint":
            out[:, 1:] = nonlocal_values[0].transpose(0, 1).reshape(1, N * N, 384)
        else:
            view = out.view(6, N * N + 1, 6, 64)
            ix = torch.arange(6, device=out.device)
            view[ix, 1:, ix, :] = 0 if mode == "zero" else nonlocal_values[0]
        return (out,)

    nonlocal_values = [None]
    return qkv, proj


def intervene(net, x, ops, choice, blocks, mode):
    handles = []
    try:
        for i in blocks:
            attn = net.pretrained.blocks[i].attn
            qkv, proj = replace(i, mode, ops, choice)
            if mode != "zero":
                handles.append(attn.qkv.register_forward_hook(qkv))
            handles.append(attn.proj.register_forward_pre_hook(proj))
        return net(x)
    finally:
        for handle in handles:
            handle.remove()


def corr(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    denom = a.norm(dim=-1) * b.norm(dim=-1)
    return (a * b).sum(-1) / denom.masked_fill(denom == 0, float("nan"))


def table(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    from depth_anything_v2.dpt import DepthAnythingV2

    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT:
        raise ValueError("unexpected checkpoint")
    net = DepthAnythingV2("vits", 64, [48, 96, 192, 384])
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net.eval().cuda()
    solve = relief(args.lib)
    out = args.out
    out.mkdir(exist_ok=False)
    inputs = list(targets())
    if args.heads:
        inputs.extend(heads(args.heads))
    layers, attn, tests, summary = [], [], [], []
    calibration = []
    choice = None
    for case in inputs:
        print(case.name, flush=True)
        image = case.image
        x = net.image2tensor(image, SIDE)[0].cuda()
        ops, dist = kernels(x)
        ref = net(x)
        snapshot = case.name == "sphere" and args.snapshot
        with Trace(net, ops, dist, snapshot) as trace:
            seen = net(x)
        torch.testing.assert_close(ref, seen, rtol=0, atol=0)
        err = torch.stack(trace.errors).max().item()
        if len(trace.errors) != 12 or err > 1e-4:
            raise ValueError(err)
        if snapshot:
            torch.save(trace.saved, out / "sphere.pt")
        for name, (shape, rms) in trace.layers.items():
            layers.append(
                {
                    "case": case.name,
                    "module": name,
                    "shape": str(shape),
                    "rms": rms.item(),
                }
            )
        measures = torch.stack([trace.rows[i] for i in range(12)])
        if case.calibration:
            calibration.append(measures[:, :, 2:])
        elif choice is None:
            choice = torch.stack(calibration).mean(0).argmax(-1)
            (out / "selection.json").write_text(
                json.dumps([[LABELS[j] for j in row] for row in choice.tolist()])
            )
        for i, block in enumerate(measures.tolist()):
            for h, values in enumerate(block):
                attn.append(
                    {
                        "case": case.name,
                        "block": i,
                        "head": h,
                        **dict(zip(["cls", "radius", *LABELS], values, strict=True)),
                    }
                )
        z = solve(image)
        mask = torch.as_tensor(case.mask, device=x.device)
        truth = torch.as_tensor(case.truth, device=x.device, dtype=torch.float32)[mask]
        base = ref[:, mask]
        old = torch.as_tensor(z, device=x.device)[mask]
        item = {
            "case": case.name,
            "calibration": int(case.calibration),
            "trace_max": (seen - ref).abs().max().item(),
            "attention_max": err,
            "network_r": corr(base, truth).item(),
            "relief_r": corr(old, truth).item(),
            "network_sd": base.std().item(),
            "relief_sd": old.std().item(),
        }
        maps = {
            "input": image[:, :, ::-1],
            "truth": case.truth,
            "mask": case.mask,
            "network": ref[0].cpu().numpy(),
            "relief": z,
        }
        if not case.calibration:
            batch = x.expand(6, -1, -1, -1).contiguous()
            control = net(batch)
            item["batch_max"] = (control - ref).abs().max().item()
            original = control[:, mask]
            for mode in ("zero", "filter", "uniform"):
                selected = torch.zeros_like(choice) if mode == "uniform" else choice
                results = []
                for i in range(12):
                    changed = intervene(net, batch, ops, selected, [i], mode)[:, mask]
                    results.append(
                        torch.stack(
                            [
                                corr(changed, original),
                                corr(changed, truth),
                                (changed - original).square().mean(-1).sqrt(),
                            ],
                            1,
                        )
                    )
                for i, block in enumerate(torch.stack(results).tolist()):
                    for h, (r, t, rmse) in enumerate(block):
                        tests.append(
                            {
                                "case": case.name,
                                "block": i,
                                "head": h,
                                "mode": mode,
                                "output_r": r,
                                "truth_r": t,
                                "rmse": rmse,
                            }
                        )
            all_heads = intervene(net, x, ops, choice, range(12), "joint")
            maps["all_filters"] = all_heads[0].cpu().numpy()
            item["joint_r"] = corr(all_heads[:, mask], base).item()
            item["joint_truth"] = corr(all_heads[:, mask], truth).item()
        else:
            item.update(joint_r=None, joint_truth=None, batch_max=None)
        summary.append(item)
        np.savez(out / (case.name + ".npz"), **maps)
        table(out / "scores.csv", summary)
        if tests:
            table(out / "interventions.csv", tests)
        table(out / "affinity.csv", attn)
        table(out / "layers.csv", layers)
    print("done", len(tests), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "lib", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--heads", type=Path)
    p.add_argument("--snapshot", action="store_true")
    run(p.parse_args())
