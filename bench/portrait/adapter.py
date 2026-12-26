"""Smoke-test a depth-preserving input adapter on the local Union conditioning stem."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


class GeometryInput(nn.Module):
    """Wrap the input convolution; the original depth path stays frozen."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.detail = nn.Conv2d(
            2,
            base.out_channels,
            3,
            padding=1,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        nn.init.zeros_(self.detail.weight)

    def forward(self, geometry):
        depth = geometry[:, :1].expand(-1, 3, -1, -1)
        signed = (geometry[:, 1:] - 128 / 255) * 2
        return self.base(depth) + self.detail(signed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    prefix = "controlnet_cond_embedding."
    with safe_open(args.checkpoint, framework="pt", device="cpu") as f:
        tensors = {
            k.removeprefix(prefix): f.get_tensor(k).float()
            for k in f.keys()  # noqa: SIM118 - safe_open is not iterable.
            if k.startswith(prefix)
        }
    conv = nn.Conv2d(3, 16, 3, padding=1)
    conv.load_state_dict({k: tensors["conv_in." + k] for k in ("weight", "bias")})

    def remainder(x):
        for index in range(6):
            name = f"blocks.{index}."
            x = F.conv2d(
                F.silu(x),
                tensors[name + "weight"],
                tensors[name + "bias"],
                stride=1 + index % 2,
                padding=1,
            )
        return F.conv2d(
            F.silu(x), tensors["conv_out.weight"], tensors["conv_out.bias"], padding=1
        )

    with (args.folder / "geometry/review.jsonl").open() as fp:
        row = next(r for r in map(json.loads, fp) if r["partition"] == "train")
    image = np.array(Image.open(args.folder / "geometry" / row["conditioning_image"]))
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255
    wrapper = GeometryInput(conv)
    with torch.no_grad():
        baseline = remainder(conv(x[:, :1].expand(-1, 3, -1, -1)))
    y = remainder(wrapper(x))
    torch.testing.assert_close(y, baseline, atol=0, rtol=0)
    y.square().mean().backward()
    norms = wrapper.detail.weight.grad.norm(dim=(0, 2, 3), p=2)
    if not (torch.isfinite(norms) & (norms > 0)).all():
        raise ValueError("inactive branch")
    report = {
        "key": row["key"],
        "feature_shape": list(y.shape),
        "trainable": wrapper.detail.weight.numel(),
        "max_delta": (baseline - y.detach()).abs().max().item(),
        "gradient_norms": norms.tolist(),
    }
    (args.folder / "stem.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
