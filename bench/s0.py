"""Replay the mixed-scene development suite against the built ComfyUI nodes."""

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from s0_fixtures import cases

PACKAGE = Path("zig-out/ComfyUI-Relief/__init__.py")


def nodes():
    spec = importlib.util.spec_from_file_location("relief_nodes", PACKAGE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(m, rgb):
    """Only the byte image crosses the automatic inference boundary."""
    image = torch.from_numpy(rgb.astype(np.float32) / 255)[None]
    h, w = rgb.shape[:2]
    row = np.linspace(0.825, 0.175, h, dtype=np.float32)
    maps = {
        "flat": np.full((h, w), 0.5, np.float32),
        "row": np.broadcast_to(row[:, None], (h, w)),
    }
    log = {}

    def call(name, fn, *args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        log[name] = {
            "ms": round(1000 * (time.perf_counter() - start), 2),
            "status": result[-1],
        }
        maps[name] = 1 - result[0][0, :, :, 0].numpy()
        return result

    scene, _, prior, _ = call(
        "scene", m.ReliefScene().reconstruct, image, "sRGB", 400, 0.65, 512
    )
    maps["prior"] = 1 - prior[0, :, :, 0].numpy()
    call("isolated", m.ReliefScene().reconstruct, image, "sRGB", 400, 0, 512)
    _, owners, _, _, _ = call(
        "ownership",
        m.ReliefOwnership().reconstruct,
        image,
        scene,
        "sRGB",
        400,
        0.1,
        0.3,
    )
    call("architecture", m.ReliefArchitecture().refine, image, scene, "sRGB", 0)
    portrait, _, mask, _ = call(
        "portrait", m.ReliefPortrait().reconstruct, image, "sRGB", 0.09, 0.045, 512
    )
    b3 = call(
        "b3",
        m.ReliefOwnership().reconstruct,
        image,
        portrait,
        "sRGB",
        400,
        0.1,
        0.3,
        0.25,
        reassign_passes=4,
    )[0]
    call(
        "bands",
        m.ReliefMultiscale().reconstruct,
        image,
        b3,
        mask,
        "sRGB",
        3,
        "separated",
    )
    # Capture Natural before the node's per-frame display stretch.
    height, confidence = np.empty((2, h, w), np.float32)
    stats = np.empty(3, np.float32)
    linear = m._resized_rgb(image[0], "sRGB", h, w)
    start = time.perf_counter()
    status = m._natural(w, h, linear, 1, 0, 0.65, 16, height, confidence, stats)
    if status != b"ok":
        raise RuntimeError(status)
    log["natural"] = {
        "ms": round(1000 * (time.perf_counter() - start), 2),
        "stats": stats.tolist(),
    }
    return (
        maps,
        {
            "height": height,
            "confidence": confidence,
            "mask": mask[0].numpy(),
            "owners": np.rint(255 * owners[0].numpy()).astype(np.uint8),
        },
        log,
    )


def known_mask(m, f):
    """Diagnostic upper-input control. Never mix into automatic results."""
    image = torch.from_numpy(f.rgb.astype(np.float32) / 255)[None]
    mask = torch.from_numpy((f.ids != 0).astype(np.float32))[None]
    depth = m.ReliefPortrait().reconstruct(image, "sRGB", 0.09, 0.045, 512, mask)[0]
    return 1 - depth[0, :, :, 0].numpy()


def margins(d, probes):
    def sample(x, y):
        return float(np.median(d[y - 3 : y + 4, x - 3 : x + 4]))

    return {key: sample(*far) - sample(*near) for key, (near, far) in probes.items()}


def cuts(d):
    return (np.abs(np.diff(d, axis=0)) > 0.08, np.abs(np.diff(d, axis=1)) > 0.08)


def dilate(mask):
    h, w = mask.shape
    p = np.pad(mask, 1)
    return np.logical_or.reduce(
        [p[i : i + h, j : j + w] for i in range(3) for j in range(3)]
    )


def fraction(matches, targets):
    n = sum(int(a.sum()) for a in targets)
    return (
        sum(int((dilate(b) & a).sum()) for a, b in zip(targets, matches)) / n
        if n
        else None
    )


def score(f, d):
    if not np.all(np.isfinite(d) & (d >= 0) & (d <= 1)):
        raise ValueError("Invalid distance")
    delta = np.array(list(margins(d, f.probes).values()))
    expected = np.array(list(margins(f.distance, f.probes).values()))
    if not np.all(expected > 0.02) and not np.all(expected == 0):
        raise ValueError("Check probe orientation and placement")
    ordered = expected > 0.02
    a, b = cuts(f.distance), cuts(d)
    return {
        "correct": int(sum(ordered & (delta > 0.02))),
        "reversed": int(sum(ordered & (delta < -0.02))),
        "unresolved": int(sum(ordered & (abs(delta) <= 0.02))),
        "false_orders": int(sum(~ordered & (abs(delta) > 0.02))),
        "mae": float(np.mean(abs(d - f.distance))),
        "cut_recall": fraction(b, a),
        "cut_precision": fraction(a, b),
    }


def gray(d):
    return Image.fromarray(np.rint(255 * (1 - d)).astype(np.uint8))


def export(m, path, d):
    gray(d).save(path.with_suffix(".png"))
    color = np.empty((*d.shape, 3), np.uint8)
    m._spectral(d.size, np.ascontiguousarray(d, dtype=np.float32), color)
    spectral = path.with_name(path.name + "-spectral.png")
    Image.fromarray(color).save(spectral)
    with Image.open(spectral) as im:
        np.testing.assert_array_equal(im, color)
    with Image.open(path.with_suffix(".png")) as im:
        assert np.max(abs(np.asarray(im) / 255 - (1 - d))) <= 0.5 / 255 + 1e-7


def findings(out):
    rows = [
        (
            "basket",
            "Basket   /   Changing only the mask",
            ["source", "truth", "portrait", "known_mask_portrait"],
            [
                "Source",
                "Known depth",
                "Portrait · automatic",
                "Portrait · true silhouette",
            ],
        ),
        (
            "corridor",
            "Corridor   /   Removing the vertical prior",
            ["source", "truth", "scene", "isolated"],
            ["Source", "Known depth", "Scene · default", "Scene · vertical zero"],
        ),
        (
            "moved",
            "Moved post   /   Spectral export",
            ["source", "truth-spectral", "scene-spectral", "isolated-spectral"],
            ["Source", "Known depth", "Scene · default", "Scene · vertical zero"],
        ),
    ]
    board = Image.new("RGB", (1376, 1068), "#141d28")
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    for i, (name, heading, keys, labels) in enumerate(rows):
        y = 16 + i * 352
        pen.text((24, y), heading, font=title, fill="#86d7cd")
        for j, (key, label) in enumerate(zip(keys, labels)):
            x = 24 + j * 336
            with Image.open(out / name / (key + ".png")) as im:
                board.paste(
                    im.resize((320, 240), Image.Resampling.LANCZOS), (x, y + 44)
                )
            pen.text((x, y + 294), label, font=font)
    board.save(out / "findings.png")


def gallery(out, rows):
    cols = ["source", "truth", "isolated", "scene", "ownership", "bands", "natural"]
    labels = [
        "RGB input",
        "Known depth",
        "Junctions only",
        "Scene",
        "Ownership",
        "Portrait → Bands",
        "Natural · local",
    ]
    board = Image.new("RGB", (7 * 328 + 16, 100 + len(rows) * 278), "#141d28")
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype("DejaVuSans.ttf", 19)
    pen.text(
        (16, 14),
        "RELIEF    /    S0      •      White = near      /      Natural uses one shared local height scale",
        font=font,
    )
    for j, label in enumerate(labels):
        pen.text((16 + j * 328, 61), label, font=font, fill="#86d7cd")
    for i, name in enumerate(rows):
        y = 94 + i * 278
        for j, key in enumerate(cols):
            with Image.open(out / name / (key + ".png")) as im:
                board.paste(
                    im.resize((320, 240), Image.Resampling.LANCZOS), (16 + j * 328, y)
                )
        pen.text((16, y + 244), name, font=font)
    board.save(out / "comparison.png")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    out.mkdir(parents=True)
    m = nodes()
    manifest = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "zig": subprocess.check_output(["zig", "version"], text=True).strip(),
        "host": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "timing": "single node call in ms, Natural native call only",
        "threads": torch.get_num_threads(),
        "options": {
            "merge_scale": 400,
            "vertical": [0, 0.65],
            "encoding": "sRGB",
            "max_side": 512,
            "natural_radius": 16,
            "natural_convexity": 0.65,
            "lighting": "auto",
            "portrait_contrast": 0.09,
            "portrait_detail": 0.045,
            "bands": "separated",
            "noise_seed": 17,
        },
        "numpy": np.__version__,
        "torch": torch.__version__,
        "split": "development",
        "cases": {},
    }
    scores = []
    diagnostics = []
    pairs = []
    for name, f in cases():
        folder = out / name
        folder.mkdir()
        Image.fromarray(f.rgb).save(folder / "source.png")
        maps, extra, log = run(m, f.rgb)
        if name in ("basket", "plain", "noise", "relit"):
            maps["known_mask_portrait"] = known_mask(m, f)
        np.savez_compressed(
            folder / "planes.npz",
            z=f.z,
            normal=f.normal,
            ids=f.ids,
            truth=f.distance,
            **maps,
            **extra,
        )
        Image.fromarray(extra["owners"]).save(folder / "owners.png")
        height = extra["height"]
        gray(np.clip(0.5 - height / 8, 0, 1)).save(folder / "natural.png")
        if "known_mask_portrait" in maps:
            foreground = f.ids != 0
            mask = extra["mask"] >= 0.5
            diagnostics.append(
                {
                    "case": name,
                    "mask_iou": (foreground & mask).sum() / (foreground | mask).sum(),
                    "front_height_std": height[255:315, 155:355].std(),
                    "background_height_std": height[40:330, 20:75].std(),
                    "background_scene_std": maps["scene"][40:330, 20:75].std(),
                }
            )
        for method, d in dict(truth=f.distance, **maps).items():
            export(m, folder / method, d)
            scores.append(dict(case=name, method=method, **score(f, d)))
            for key, value in margins(d, f.probes).items():
                pairs.append(
                    {"case": name, "method": method, "probe": key, "margin": value}
                )
        manifest["cases"][name] = {
            "camera": f.camera,
            "probes": f.probes,
            "log": log,
            "sha256": hashlib.sha256((folder / "source.png").read_bytes()).hexdigest(),
        }
        print(name, log["scene"]["status"], log["architecture"]["status"], flush=True)
    write_csv(out / "basket.csv", diagnostics)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "pairs.csv", pairs)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    findings(out)
    gallery(out, ["basket", "plain", "relit", "corridor", "moved", "bare"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
