"""Compare ordinary denoising with latent masking and a no-sampling VAE reference."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_score import corr, hp, write
from PIL import Image, ImageDraw, ImageFont
from transport_lab import SEEDS, byte, execute, experiment, geometry
from transport_score import gather, gray, load, masks


def protect(appearance, owner, known):
    # Do not protect unknown pixels or deliberately select the scored patches.
    support = np.zeros_like(known)
    for label in (1, 2):
        support |= (
            cv.erode(
                (known & (owner == label)).astype("uint8"), np.ones((15, 15), "uint8")
            )
            > 0
        )
    magnitude = cv.GaussianBlur(abs(hp(gray(appearance))), (0, 0), 2)
    strong = (magnitude > 0.032) & support
    region = cv.dilate(strong.astype("f"), np.ones((13, 13), "uint8"))
    return cv.GaussianBlur(region, (0, 0), 2) * support


def graph(seed):
    w = experiment("reveal", seed, ("appearance",))
    for node in w.values():
        args = node["inputs"]
        if args.get("image") == "reveal-appearance.png":
            args["image"] = "archive.png"
        if node["class_type"] == "KSampler":
            latent = args["latent_image"]
            args["latent_image"] = ["203", 0]
        if node["class_type"] == "SaveImage":
            args["filename_prefix"] = f"transport/protected-{seed}"
    w["93"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": latent, "vae": ["8", 2]},
    }
    w["94"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["93", 0], "filename_prefix": f"transport/vae-{seed}"},
    }
    del w["12"]  # Empty latent is unused by both image-initialized branches.
    w["201"] = {"class_type": "LoadImage", "inputs": {"image": "noise.png"}}
    w["202"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["201", 0], "channel": "red"},
    }
    w["203"] = {
        "class_type": "SetLatentNoiseMask",
        "inputs": {"samples": latent, "mask": ["202", 0]},
    }
    return w


def reveal_gallery(out, seed):
    folder = out / "run"
    columns = [
        ("reveal-appearance", "Reference"),
        (f"recent-{seed}", "Last view only"),
        (f"archive-{seed}", "With memory"),
        (f"protected-{seed}", "Protected in sampler"),
        (f"archive-post-{seed}", "After RGB transfer"),
    ]
    page = Image.new("RGB", (5 * 228 + 12, 624), "#112330")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    for i, (name, title) in enumerate(columns):
        x = 12 + 228 * i
        draw.text((x, 12), title, font=font, fill="white")
        with Image.open(folder / f"{name}.png") as im:
            page.paste(im.resize((217, 248), Image.Resampling.LANCZOS), (x, 42))
            for j, (cx, cy) in enumerate([(166, 138), (89, 393)]):
                tile = im.crop((cx - 86, cy - 62, cx + 86, cy + 62))
                page.paste(
                    tile.resize((217, 156), Image.Resampling.LANCZOS),
                    (x, 300 + j * 162),
                )
    page.save(out / f"reveal-{seed}.jpg", quality=96)


def run(out, server):
    folder = out / "run"
    images = {p: load(folder, p + "-appearance") for p in ("cover", "rest")}
    _, known = gather(images, "reveal", ["cover", "rest"])
    owner = geometry("reveal")[0]
    protected = protect(load(folder, "archive"), owner, known)
    cv.imwrite(str(folder / "noise.png"), byte(1 - protected))
    rows = []
    for seed in SEEDS:
        w = graph(seed)
        (folder / f"protect-{seed}.json").write_text(json.dumps(w, indent=2))
        if server:
            execute(server, w, folder)
        reveal_gallery(out, seed)
        truth = hp(gray(load(folder, "reveal-appearance")))
        for stage in ["archive", "protected", "vae", "archive-post"]:
            render = load(folder, f"{stage}-{seed}")
            for name, region in {**masks("reveal"), "surface": owner > 0}.items():
                rows.append(
                    {
                        "seed": seed,
                        "method": stage,
                        "area": name,
                        "protection": protected[region].mean(),
                        "correlation": corr(truth[region], hp(gray(render))[region]),
                        "rgb_change": abs(render - load(folder, "archive"))[
                            region
                        ].mean(),
                    }
                )
    write(out / "protected.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.server)
