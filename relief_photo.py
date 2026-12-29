"""Render PNG/JPEG depth maps with the built Relief bridge, without a ComfyUI server."""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


def bridge():
    file = Path(__file__).resolve().parent / "zig-out/ComfyUI-Relief/__init__.py"
    if not file.exists():
        raise RuntimeError(
            "Build the bridge with zig build comfy -Doptimize=ReleaseFast"
        )
    spec = importlib.util.spec_from_file_location("relief_photo_nodes", file)
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)
    return node


def spectral(node, distance):
    color = np.empty((*distance.shape, 3), np.uint8)
    node._spectral(distance.size, np.ascontiguousarray(distance, dtype="f"), color)
    return color / 255


def experimental(node, image):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
    try:
        from geometry_fit import reconstruct
        from junction_audit import stage
        from ownership_votes import encode, owned
        from persistent_edges import bounded
    finally:
        sys.path.pop(0)
    h, w = image.shape[1:3]
    if max(h, w) < 512 or min(h, w) * 512 / max(h, w) < 48:
        raise ValueError(
            "Joint requires a long side of at least 512 and a resized short side of at least 48"
        )
    levels = {s: stage(node, image[0], s) for s in (256, 384, 512)}
    source = np.rint(image[0].numpy() * 255).astype("uint8")
    _, maps, model = reconstruct(node, source, image, levels)
    print(
        f"experimental joint: {model['proposal']} {model['parameters']}, "
        f"vote coverage {model['single_support']:.1%} -> {model['multi_support']:.1%}, "
        f"opposed {model['opposed']:.1%}"
    )
    maps["bounded"] = bounded(maps, levels)
    maps["owned"] = owned(maps, levels)
    result = {}
    for key in ("joint", "protected", "surface", "single", "bounded", "owned"):
        # Use the same float32 distance plane as the bench PNG encoder.
        distance = np.asarray(1 - maps[key].clip(0, 1), dtype="f")
        result[key] = 1 - distance
        result[key + "_spectral"] = spectral(node, distance)
    for key in ("bounded", "owned"):
        mono = np.rint(result[key] * 255).astype(float) / 255
        result[key + "_luma"] = encode(mono, result[key + "_spectral"])["luma"]
    return result


def render(node, image, mode, side, geometry):
    if mode == "joint":
        return experimental(node, image)

    if mode == "natural":
        solver = node.ReliefNatural()
        result = solver.reconstruct(image, "sRGB", "auto", -135, 0.65, 16, side)
    else:
        if mode == "portrait" or (mode == "fusion" and geometry == "portrait"):
            solver = node.ReliefPortrait()
            result = solver.reconstruct(image, "sRGB", 0.09, 0.045, side)
        else:
            solver = node.ReliefScene()
            result = solver.reconstruct(image, "sRGB", 400, 0.65, side)
        if mode == "fusion":
            print(geometry, result[-1])
            solver = node.ReliefExperimentalFusion()
            result = solver.reconstruct(image, depth=result[0])
    print(mode, result[-1])
    maps = {
        key: value[0].numpy()
        for key, value in zip(solver.RETURN_NAMES[:-1], result[:-1], strict=True)
    }
    if mode == "natural":
        z = maps["depth"][..., 0]
        maps["spectral_preview"] = spectral(node, 1 - z)
    return maps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new or empty output directory")
    parser.add_argument(
        "--mode",
        choices=["natural", "scene", "portrait", "fusion", "joint"],
        default="natural",
    )
    parser.add_argument(
        "--geometry",
        choices=["scene", "portrait"],
        default="scene",
        help="Fusion geometry",
    )
    parser.add_argument("--max-side", type=int, default=512)
    args = parser.parse_args()
    if args.mode == "joint" and args.max_side != 512:
        parser.error("experimental joint is calibrated for --max-side 512")
    if not 16 <= args.max_side <= 2048:
        parser.error("max-side must be 16 through 2048")
    try:
        with Image.open(args.input, formats=["JPEG", "PNG"]) as source:
            rgb = (
                np.asarray(ImageOps.exif_transpose(source).convert("RGB"), dtype="f")
                / 255
            )
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("use an empty output directory")
        maps = render(
            bridge(),
            torch.from_numpy(rgb)[None],
            args.mode,
            args.max_side,
            args.geometry,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        for name, values in maps.items():
            if (
                values.ndim == 3
                and name not in ("normals", "spectral_preview")
                and not name.endswith(("_spectral", "_luma"))
            ):
                values = values[..., 0]
            Image.fromarray(np.rint(values.clip(0, 1) * 255).astype("uint8")).save(
                args.output / (name + ".png")
            )
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
