"""G26–28. Separate fit stability, visible boundaries and a display-only layer prior."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from chroma_lab import rgb
from diffusion_score import smooth
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES, run
from identity_score import write
from ownership_votes import LUMA, encode
from s0 import export, nodes
from transfer_lab import appearance, save

ARMS = ("local", "localcolor", "layers", "layerscolor")


def boundaries(y):
    """Support for persistent steps. Adjacent stripes cancel in the wider bands."""
    votes = []
    for s in (2, 5, 10):
        dy, dx = np.gradient(smooth(y, s))
        votes.append(s * np.stack((dy, dx)))
    # Keep the weakest projection onto the broad gradient direction.
    unit = votes[-1] / np.maximum(np.hypot(*votes[-1]), 1e-8)
    shared = np.minimum.reduce([(v * unit).sum(0) for v in votes])
    return smooth((shared / 0.04).clip(0, 1), 3)


def strata(y):
    """Conservative open-view hypothesis. Return two traces or abstain."""
    h, w = y.shape
    # Find sustained texture onset under a bright quiet canopy.
    texture = smooth(abs(y - smooth(y, 2)), 6)
    quiet = (texture < 0.02) & (y > 0.5)
    if quiet[: h // 4].mean() < 0.85:
        return None
    lower = (texture > 0.04).argmax(0)
    valid = (lower > h * 0.3) & (lower < h * 0.92)
    if valid.mean() < 0.8:
        return None
    x = np.arange(w)
    lower = np.interp(x, x[valid], lower[valid])
    if np.std(lower) > 0.1 * h:
        return None
    lower = smooth(lower[None], 5)[0]
    # Search above the texture transition for a distinct falling edge.
    row = np.arange(h)[:, None]
    search = (row < lower - 6) & (row > lower - h * 0.25)
    drop = -np.gradient(smooth(y, 3), axis=0)
    strength = np.where(search, drop, 0)
    valid = strength.max(0) > 0.005
    if valid.mean() < 0.6:
        return None
    upper = np.interp(x, x[valid], strength.argmax(0)[valid])
    return smooth(upper[None], 3)[0], lower


def channels(y, stability, base, oriented):
    visible = boundaries(y)
    # G25 already carries the stability attenuation. Restore only disputed
    # content at persistent steps, leaving the geometry estimate untouched.
    local = oriented + visible * (1 - stability) * (base - oriented)
    traces = strata(y)
    if traces is None:
        return visible, local, local, traces
    ridge, front = traces
    row = np.arange(len(y))[:, None]
    sky = smooth((row < ridge).astype(float), 1.5)
    distant = smooth((row < front).astype(float), 3)
    # Display prior in white-near coordinates. Compress broad variation in
    # the upper layers while preserving within-layer high frequencies.
    broad = smooth(local, 6)
    target = 0.34 - 0.24 * sky
    guide = local + distant * (target - 0.82 * broad)
    return visible, local, guide.clip(0, 1), traces


def prepare(previous, out):
    node = nodes()
    rows = []
    for scene in SCENES:
        source = rgb(previous / f"{scene}-source.png")
        save(out / f"{scene}-source.png", source)
        y = source @ LUMA
        risk, base, oriented = [
            rgb(previous / f"{scene}-{a}.png")[..., 0]
            for a in ("risk", "base", "oriented")
        ]
        visible, local, guide, traces = channels(y, 1 - risk, base, oriented)
        save(out / f"{scene}-visible.png", visible)
        save(out / f"{scene}-stable.png", 1 - risk)
        if traces is not None:
            np.savetxt(
                out / f"{scene}-traces.csv",
                np.array(traces).T,
                delimiter=",",
                header="upper,lower",
                comments="",
            )
        for arm, z in (("local", local), ("layers", guide)):
            path = out / f"{scene}-{arm}"
            export(node, path, np.ascontiguousarray(1 - z, dtype="f"))
            mono = rgb(path.with_suffix(".png"))[..., 0]
            spectral = rgb(out / f"{scene}-{arm}-spectral.png")
            save(out / f"{scene}-{arm}color.png", encode(mono, spectral)["luma"])
            rows.append(
                {
                    "scene": scene,
                    "arm": arm,
                    "traces": int(traces is not None),
                    "disputed_visible": ((risk > 0.5) & (visible > 0.5)).mean(),
                    "mean_change_levels": 255 * abs(mono - oriented).mean(),
                }
            )
        # Follow-up routing rule. Preserve G25 exactly on abstention.
        if traces is None:
            for suffix in ("", "color"):
                copyfile(
                    previous / f"{scene}-oriented{suffix}.png",
                    out / f"{scene}-selected{suffix}.png",
                )
        else:
            copyfile(out / f"{scene}-layers.png", out / f"{scene}-selected.png")
            local_palette = rgb(out / f"{scene}-local-spectral.png")
            depth = rgb(out / f"{scene}-layers.png")[..., 0]
            save(
                out / f"{scene}-selectedcolor.png", encode(depth, local_palette)["luma"]
            )
    write(out / "channels.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    p.add_argument("--rescore", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.rescore:
        prepare(a.previous, a.out)
    if a.server or a.rescore:
        run(a.out, a.server, ARMS, seeds=SEEDS, report="composition.csv")
        appearance(a.out, ARMS)
