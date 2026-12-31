"""Compare frequency separation to matched gain and measure generation transfer."""

import argparse
from pathlib import Path

import numpy as np
from chart_bands import separate
from chroma_lab import rgb
from diffusion_score import smooth
from fixed_diffusion import SEEDS
from identity_score import write
from ownership_votes import LUMA
from peak_lab import PROMPTS
from s0 import nodes
from terrain_chart import fine, natural
from volume_lab import read


def evaluate(root):
    node = nodes()
    run = root / "g62/run"
    tests, generated = [], []
    for scene in PROMPTS:
        source = read(
            root / "g/input/field.png"
            if scene == "field"
            else root / "g42/src" / f"{scene}.jpg"
        )
        n = natural(node, source)
        meta = np.load(run / f"{scene}.npz")
        y, top = meta["y"], meta["top"]
        row = np.arange(len(n))[:, None]
        gap = np.minimum(row - y, top - row)
        fade = np.sin(np.pi / 2 * np.clip((gap - 3) / 12, 0, 1)) ** 2
        base = rgb(run / f"{scene}-axis.png")[:, :, 0]
        body = rgb(run / f"{scene}-chart.png")[:, :, 0] - base
        mask = gap > 5
        target = fine(n)[mask]
        # Same quantized geometry source across all four combinations.
        for soft in (False, True):
            detail = 0.022 * (np.tanh(fine(n)) if soft else np.clip(fine(n), -2, 2))
            for blur in (False, True):
                broad = separate(body, np.zeros_like(n), fade) if blur else body
                z = base + broad + fade * detail
                image = np.rint(255 * z.clip(0, 1)) / 255
                tests.append(
                    {
                        "scene": scene,
                        "soft": int(soft),
                        "blur": int(blur),
                        "native": np.corrcoef(target, fine(image)[mask])[0, 1],
                        "broad": np.corrcoef(
                            smooth(body, 8)[mask], smooth(image - base, 8)[mask]
                        )[0, 1],
                    }
                )
        for arm in ("axis", "chart", "detail", "both", "split"):
            for enc in ("", "color"):
                for seed in SEEDS:
                    key = arm + enc
                    folder = {
                        "axis": root / "g58/run",
                        "split": run.parent / "split",
                    }.get(arm, run)
                    f = folder / f"{scene}-{key}-{seed}.png"
                    if not f.exists():
                        continue
                    a = rgb(f) @ LUMA
                    detail = fine(a)

                    # Local texture placement without requiring matched lighting sign.
                    def power(v, mask=mask):
                        return np.sqrt(smooth(fine(v) ** 2, 4))[mask]

                    generated.append(
                        {
                            "scene": scene,
                            "arm": key,
                            "seed": seed,
                            "signed": np.corrcoef(target, detail[mask])[0, 1],
                            "texture": np.corrcoef(power(n), power(a))[0, 1],
                            "source_texture": np.corrcoef(
                                power(source @ LUMA), power(a)
                            )[0, 1],
                        }
                    )
    write(run.parent / "stats/factorial.csv", tests)
    if len(generated) == 150:
        write(run.parent / "stats/generated.csv", generated)
    print(len(generated), "of 150 generations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
