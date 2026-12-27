"""Single-anchor signed surface experiments on synthetic monochrome patches."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
from mono_geometry import circles
from mono_lab import render
from mono_shape import compare, connected
from orientation import links, moment, solve
from PIL import Image, ImageDraw, ImageFont
from s0 import write_csv
from s0_fixtures import basket

ROWS, COLS = 4, 6
N = ROWS * COLS
Y, X = np.divmod(np.arange(N), COLS)
GRID = [
    (i, j)
    for i, j in itertools.combinations(range(N), 2)
    if abs(X[i] - X[j]) + abs(Y[i] - Y[j]) == 1
]
ALL = list(itertools.combinations(range(N), 2))
RING = [(i, (i + 1) % N) for i in range(N)]
CASES = [
    "shared",
    "frontal_band",
    "quarter_turn",
    "reverse_one",
    "reverse_strip",
    "reverse_half",
    "drift",
    "half_twist",
    "scattered",
    "partial",
    "shadow",
    "brush",
]


def scene(case, seed, turn=None, *, with_tilt=False):
    rng = np.random.default_rng(seed)
    signs = rng.permutation(np.tile([-1, 1], N // 2))
    az = rng.uniform(0, 360)
    angle = np.full(N, az)
    tilt = np.full(N, rng.uniform(27, 62))
    if turn is not None:
        angle[X >= 3] += turn
    elif case == "frontal_band":
        tilt[X == 2] = 0
    elif case == "quarter_turn":
        angle[X >= 3] += 90
    elif case == "reverse_one":
        angle[0] += 180
    elif case == "reverse_strip":
        angle[X == 5] += 180
    elif case == "reverse_half":
        angle[X >= 3] += 180
    elif case == "drift":
        angle += 15 * (X + Y)
    elif case == "half_twist":
        angle += np.arange(N) * 180 / N
    elif case == "scattered":
        angle += rng.uniform(-35, 35, N)
    elif case not in ("shared", "partial", "shadow", "brush"):
        raise ValueError(case)
    surfaces = []
    vectors = []
    for i, (a, t) in enumerate(zip(np.radians(angle), np.radians(tilt))):
        light = np.array([np.cos(a) * np.sin(t), np.sin(a) * np.sin(t), np.cos(t)])
        finish = case if case in ("shadow", "brush") else "clean"
        im = render("convex" if signs[i] == 1 else "concave", light, finish)
        mask = None
        if case == "partial":
            y, x = np.mgrid[-64:65, -64:65]
            phi = rng.uniform(0, 2 * np.pi)
            mask = x * np.cos(phi) + y * np.sin(phi) < rng.uniform(2, 32)
            im = np.where(mask, im, 0).astype(np.uint8)
        surfaces.append(im)
        vectors.append(moment(im, (64, 64, 54), mask))
    result = np.array(surfaces), np.array(vectors), signs, angle
    return (*result, tilt) if with_tilt else result


def predictions(case, vec, truth, local_only=False):
    local = RING if case == "half_twist" else GRID
    for method, neighbors in [
        ("local", local),
        ("dense", ALL),
        ("tree", local),
        ("star", ALL),
    ]:
        if local_only and method != "local":
            continue
        edges = links(vec, neighbors)
        for anchor in range(N):
            use = [e for e in edges if anchor in e[:2]] if method == "star" else edges
            fit = solve(
                N, use, anchor, int(truth[anchor]), check_cycles=method != "tree"
            )
            yield method, anchor, use, fit


def trials(case, seed, turn=None):
    _, vec, truth, _ = scene(case, seed, turn)
    rows = []
    for method, anchor, use, fit in predictions(case, vec, truth, turn is not None):
        right = int((fit.signs == truth).sum() - 1)
        wrong = int((fit.signs == -truth).sum())
        unknown = N - 1 - right - wrong
        rows.append(
            {
                "case": case,
                "seed": seed,
                "turn": turn,
                "method": method,
                "anchor": anchor,
                "edges": len(use),
                "components": fit.components,
                "conflicts": fit.conflicts,
                "blocked": fit.blocked,
                "correct": right,
                "wrong": wrong,
                "unknown": unknown,
                "relative_rmse": np.sqrt((4 * wrong + unknown) / (N - 1)),
            }
        )
    return rows


def report(out):
    out.mkdir(parents=True)
    raw = []
    for seed in range(12):
        for case in CASES:
            raw.extend(trials(case, seed))
        for turn in range(0, 181, 5):
            raw.extend(r for r in trials("step", seed, turn) if r["method"] == "local")
        print("completed", seed, flush=True)
    write_csv(out / "trials.csv", raw)
    groups = {}
    for row in raw:
        key = row["case"], row["method"], row["turn"]
        groups.setdefault(key, []).append(row)
    summary = []
    for (case, method, turn), group in groups.items():

        def mean(field, group=group):
            return float(np.mean([r[field] for r in group]))

        summary.append(
            {
                "case": case,
                "method": method,
                "turn": turn,
                "runs": len(group),
                "correct": mean("correct"),
                "wrong": mean("wrong"),
                "unknown": mean("unknown"),
                "conflicted_fraction": np.mean([r["conflicts"] > 0 for r in group]),
                "pooled_rmse": np.sqrt((4 * mean("wrong") + mean("unknown")) / (N - 1)),
            }
        )
    write_csv(out / "summary.csv", summary)


def basket_trial(out):
    """Transfer the supplied sign between two automatically detected arcs."""
    f = basket()
    im = np.asarray(Image.fromarray(f.rgb).convert("L"))
    yy, xx = np.indices(im.shape)
    candidates = []
    for _, x, y, r in circles(im):
        patch = (x, y, r)
        active = connected(im, patch)
        if (
            active.mean() <= 0.35
            or compare(im, patch, mask=active)["blind"][0] != "unsigned"
        ):
            continue
        rr = (xx - x) ** 2 + (yy - y) ** 2
        mask = rr < (0.70 * r) ** 2
        mask[mask] = active
        cap = np.sqrt(np.maximum(0, r * r - rr))
        candidates.append((x, mask, cap, moment(im, patch, mask)))
    candidates.sort(key=lambda a: a[0])
    if len(candidates) != 2:
        raise ValueError("Expected two supported basket arcs")
    vectors = np.array([item[-1] for item in candidates])
    edge = links(vectors, [(0, 1)])
    fit = solve(2, edge, 0, 1)
    _, mask, cap, _ = candidates[1]
    # For scoring only, remove depth offsets on the common measured region.
    valid = mask & (f.ids == 4)
    z = -f.z[valid]
    z -= z.mean()
    pred = cap[valid] - cap[valid].mean()

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    record = {
        "right_sign": int(fit.signs[1]),
        "cosine": float(
            vectors[0] @ vectors[1] / np.prod(np.linalg.norm(vectors, axis=1))
        ),
        "coverage": float(valid.sum() / (f.ids == 4).sum()),
        "purity": float(valid.sum() / mask.sum()),
        "flat": rms(z),
        "estimated": rms(fit.signs[1] * pred - z),
        "inverted": rms(-pred - z),
    }
    (out / "basket.json").write_text(json.dumps(record, indent=2))
    return record


def gallery(out):
    board = Image.new("RGB", (1560, 1488), "#101b28")
    pen = ImageDraw.Draw(board)

    def label(x, y, text, size=20, color="#eaf1f7", bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        pen.text((x, y), text, font=font, fill=color)

    label(36, 24, "How far can one known orientation travel?", 34, bold=True)
    label(
        36,
        85,
        "24 surfaces   /   The yellow ring marks the one known sign. Counts exclude that surface.",
        22,
    )
    colors = ["#ffce60", "#62d9be", "#ff826a", "#697788"]
    for j, (header, x) in enumerate(
        [
            ("Lighting", 36),
            ("Observed gray", 339),
            ("True relief", 738),
            ("Inferred signs", 1137),
        ]
    ):
        label(x, 139, header, 22, "#92cbea", True)
    y, x = np.mgrid[-64:65, -64:65] / 54
    shape = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    for row, (case, name, description) in enumerate(
        [
            ("shared", "Common light", "One connected group"),
            ("drift", "Gradual change", "15° per grid step"),
            ("quarter_turn", "90° change", "Separate lighting groups"),
            ("reverse_half", "180° change", "No cycle conflict"),
            ("reverse_one", "Anchor light flipped", "No cycle conflict"),
        ]
    ):
        frames, vec, truth, _ = scene(case, 0)
        edges = links(vec, GRID)
        signs = solve(N, edges, 0, int(truth[0])).signs
        top = 196 + row * 245
        label(36, top + 18, name, 22, bold=True)
        label(36, top + 55, description, 19)
        for j, (val, txt) in enumerate(
            [
                (sum(signs == truth) - 1, "correct"),
                (sum(signs == -truth), "wrong"),
                (sum(signs == 0), "unresolved"),
            ]
        ):
            label(36, top + 99 + 29 * j, f"{val:2d}  {txt}", 19, colors[j + 1])

        def point(i, top=top):
            return (1164 + int(X[i]) * 63, top + 23 + int(Y[i]) * 56)

        for i, j, _ in edges:
            pen.line([point(i), point(j)], fill="#7991a2", width=3)
        for i, im in enumerate(frames):
            for offset, data in [(339, im), (738, 127 + truth[i] * shape * 126)]:
                tile = Image.fromarray(data.astype(np.uint8)).resize(
                    (48, 48), Image.Resampling.LANCZOS
                )
                board.paste(tile, (offset + int(X[i]) * 63, top + int(Y[i]) * 56))
            px, py = point(i)
            color = colors[
                0 if i == 0 else 3 if not signs[i] else 1 if signs[i] == truth[i] else 2
            ]
            pen.ellipse(
                (px - 20, py - 20, px + 20, py + 20),
                fill="#101b28",
                outline=color,
                width=3,
            )
            char = {1: "+", -1: "−", 0: "?"}[int(signs[i])]
            pen.text(
                (px, py - 1),
                char,
                font=ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
                anchor="mm",
                fill=color,
            )
    label(
        36,
        1431,
        "+  dome       −  bowl       ?  unresolved       /       Node colors show correctness against the synthetic reference.",
        20,
    )
    board.save(out / "graph.png")


def interactive(out):
    import base64
    import io

    def png(a):
        stream = io.BytesIO()
        Image.fromarray(a.astype(np.uint8)).resize(
            (96, 96), Image.Resampling.LANCZOS
        ).save(stream, "PNG")
        return base64.b64encode(stream.getvalue()).decode("ascii")

    data = {}
    y, x = np.mgrid[-64:65, -64:65] / 54
    cap = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    for case in CASES:
        frames, vec, truth, _ = scene(case, 0)
        row = {
            "frames": [png(frame) for frame in frames],
            "truth": truth.tolist(),
            "reference": [png(127 + 126 * s * cap) for s in truth],
        }
        for method, anchor, use, fit in predictions(case, vec, truth):
            row.setdefault(method, []).append(
                {
                    "signs": fit.signs.tolist(),
                    "conflicts": fit.conflicts,
                    "edges": [[i, j] for i, j, _ in use],
                }
            )
        data[case] = row
    template = Path(__file__).with_name("orientation.html").read_text()
    (out / "explorer.html").write_text(
        template.replace("DATA_HERE", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    report(out)
    gallery(out)
    interactive(out)
    basket_trial(out)
    (out / "revision.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    )
