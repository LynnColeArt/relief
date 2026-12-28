"""Cross-light separation and fixed-seed controls. Run from the Relief checkout."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from fixed_diffusion import PROMPTS, SEEDS, execute, graph

# Keep the display range and lighting fixed across the factorial.
GAINS = {"full": (1, 1), "broad": (1, 0.35), "detail": (0.45, 1), "weak": (0.45, 0.35)}
ARMS = (*GAINS, "spectral", "decoded", "gated", "base", "appearance", "raw", "ungated")
TEXT = dict(
    zip(
        PROMPTS,
        [
            "a photograph of an aloe plant in a pot",
            "a photograph of stacked terracotta pots",
            "a photograph of rocks",
            "a photograph of folded fabric",
        ],
        strict=True,
    )
)


def blur(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma)


def separate(images):
    """Estimate evidence for geometry from changes in log contrast across lights."""
    log = np.log(0.015 + images**2.2)
    luminance = log.mean(-1)
    hp = np.stack([x - blur(x, 5) for x in luminance])
    varying = blur(hp.var(0), 2)
    stationary = blur(hp.mean(0) ** 2, 2)
    weight = varying / (varying + 0.22 * stationary + 0.0004)
    # Spatially stable RGB detail remains in an appearance-only path.
    common = np.median(log, axis=0)
    base = blur(log[0], 6)
    appearance = base + common - blur(common, 6)

    def rgb(x):
        return np.maximum(0, np.exp(x) - 0.015) ** (1 / 2.2)

    return weight, rgb(base), rgb(appearance)


def spectral_pair(m, a):
    from scipy.spatial import cKDTree

    def encode(field):
        result = np.empty((*field.shape, 3), np.uint8)
        m._spectral(field.size, np.ascontiguousarray(1 - field, dtype="f"), result)
        return result

    palette = encode(np.arange(256, dtype="f") / 255)
    color = encode(a.astype("f") / 255)
    index = cKDTree(palette).query(color)[1]
    return color, index.astype("uint8")


def byte(a):
    return np.rint(255 * np.clip(a, 0, 1)).astype("uint8")


def prepare(data, out):
    from s0 import nodes

    m = nodes()
    for scene in PROMPTS:

        def load(label, scene=scene):
            return cv.imread(str(out / f"{scene}-{label}.png"), 0) / 255.0

        def save(label, a, scene=scene):
            if a.ndim == 3:
                a = cv.cvtColor(a, cv.COLOR_RGB2BGR)
            if not cv.imwrite(str(out / f"{scene}-{label}.png"), a):
                raise OSError(label)

        with ZipFile(data / f"{scene}.zip") as z:
            images = []
            for light in (1, 2, 3):
                raw = z.read(f"{scene}/Illum{light}/Exp2/view1.png")
                im = cv.imdecode(np.frombuffer(raw, np.uint8), 1)[:, 96:, ::-1]
                images.append(cv.resize(im, (448, 512), interpolation=cv.INTER_CUBIC))
        images = np.stack(images).astype("f") / 255
        assert np.array_equal(
            byte(images[0]), cv.imread(str(out / f"{scene}-source.png"))[:, :, ::-1]
        )
        gate, base, appearance = separate(images)
        save("base", byte(base))
        save("appearance", byte(appearance))
        save("evidence", byte(gate))
        g = load("prior") * 32
        rgb = images[0]
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        angle = m._fusion_light(g, linear, load("weight"))
        h, w = g.shape
        z, c = np.empty((2, h, w), "f")
        status = m._natural(
            w,
            h,
            linear,
            int(angle is None),
            angle or 0.0,
            0.65,
            16,
            z,
            c,
            np.empty(3, "f"),
        )
        if status != b"ok":
            raise RuntimeError(status)
        b = m._fusion_low(g - g.mean())
        fine = z - m._fusion_low(z)
        scale = max(0.05, np.quantile(abs(b + fine), 0.995))

        def display(a, scale=scale):
            return byte(0.5 + 0.5 * a / scale)

        for key, (bg, fg) in GAINS.items():
            save(key, display(bg * b + fg * fine))
        gated = gate * fine
        save("gated", display(b + gated - m._fusion_low(gated)))
        color, decoded = spectral_pair(m, display(b + fine))
        save("spectral", color)
        save("decoded", decoded)
        print(
            scene,
            angle,
            gate.mean(),
            np.max(cv.absdiff(decoded, display(b + fine))),
            flush=True,
        )


def workflow(scene, seed, arms):
    w = {k: v for k, v in graph(scene, seed, []).items() if int(k) >= 8}
    w["10"]["inputs"]["text"] = TEXT[scene]

    def add(i, kind, **kwargs):
        w[str(i)] = {"class_type": kind, "inputs": kwargs}

    for arm in arms:
        i = 20 + 10 * ARMS.index(arm)
        latent = ["12", 0]
        init = {
            "base": "base",
            "appearance": "appearance",
            "raw": "source",
            "ungated": "appearance",
        }.get(arm)
        guided = init is not None
        if guided:
            add(i + 5, "LoadImage", image=f"{scene}-{init}.png")
            add(i + 6, "VAEEncode", pixels=[str(i + 5), 0], vae=["8", 2])
            latent = [str(i + 6), 0]
        control = "gated" if guided else arm
        if arm == "ungated":
            control = "full"
        add(i, "LoadImage", image=f"{scene}-{control}.png")
        add(
            i + 1,
            "ControlNetApplyAdvanced",
            positive=["10", 0],
            negative=["11", 0],
            control_net=["9", 0],
            image=[str(i), 0],
            strength=1.0,
            start_percent=0.0,
            end_percent=1.0,
        )
        add(
            i + 2,
            "KSampler",
            model=["8", 0],
            positive=[str(i + 1), 0],
            negative=[str(i + 1), 1],
            latent_image=latent,
            seed=seed,
            steps=20,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            denoise=0.45 if guided else 1.0,
        )
        add(i + 3, "VAEDecode", samples=[str(i + 2), 0], vae=["8", 2])
        add(
            i + 4,
            "SaveImage",
            images=[str(i + 3), 0],
            filename_prefix=f"identity/{scene}-{arm}-{seed}",
        )
    return w


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.data:
        from fixed_diffusion import prepare as stereo_inputs

        stereo_inputs(args.data, args.out)
        prepare(args.data, args.out)
    for scene in PROMPTS:
        for seed in SEEDS:
            w = workflow(scene, seed, ARMS)
            (args.out / f"{scene}-{seed}.json").write_text(json.dumps(w, indent=2))
            todo = [
                arm
                for arm in ARMS
                if not (args.out / f"{scene}-{arm}-{seed}.png").exists()
            ]
            if args.server and todo:
                execute(args.server, workflow(scene, seed, todo), args.out)
