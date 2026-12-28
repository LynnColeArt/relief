"""Score generated appearance, including untrusted changes in material coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from change_evidence import Edit, Ledger, project_observation
from identity_score import corr, hp, write
from intent_chain import workflow
from PIL import Image, ImageDraw, ImageFont
from surface_atlas import ACCIDENTS, EVENTS, INK, MARKS, Atlas, V, remap, scene
from transport_score import gray, load


def measure(out, n=50):
    folder = out / "run"
    initial = load(folder, "initial")
    atlas = Atlas(initial)
    ledger = Ledger(atlas, np.where(V <= 332, 1, 2).astype("uint8"))
    print(
        "bytes",
        atlas.nbytes,
        sum(a.nbytes for a in vars(ledger).values() if isinstance(a, np.ndarray)),
    )
    rows = []
    for t in range(1, n + 1):
        with Image.open(folder / f"frame-{t:02}.png") as im:
            actual = json.loads(im.info["prompt"])
            for k, node in workflow(t).items():
                assert all(node[x] == actual[k][x] for x in ("class_type", "inputs"))
        if t in EVENTS:
            name, active = EVENTS[t]
            ledger.commit(
                Edit(
                    2 if name == "stone" else 1,
                    ledger.revision,
                    MARKS[name],
                    INK if active else None,
                )
            )
        state = scene(t)
        owner, _, uv, light, multi = state
        frame = load(folder, f"frame-{t:02}")
        observation, valid = project_observation(frame, state, atlas.known.shape)
        before = atlas.trusted.copy()
        candidates = ledger.observe(observation, valid)
        atlas.update(frame, owner, uv, light)
        assert np.array_equal(atlas.trusted, before)
        # Fixed material windows independent of the sampler and evidence detector.
        u, v = uv.transpose(2, 0, 1)
        face = (owner == 1) & (abs(u - 132) < 72) & (abs(v - 66) < 60)
        label = (owner == 2) & (abs(u - 110) < 31) & (abs(v - 449) < 27)
        ref = remap(atlas.trusted, uv) * light[..., None]
        ref[owner == 0] = 0.35
        a = hp(gray(ref))
        b = hp(gray(frame))
        row = {
            "frame": t,
            "seed": 1701 + 7919 * t,
            "multi": multi,
            "face_n": face.sum(),
            "label_n": label.sum(),
            "injected": int(t in ACCIDENTS),
            "revision": ledger.revision,
        }
        for name, region in [("face", face), ("label", label)]:
            row[name] = corr(a[region], b[region]) if region.sum() > 500 else ""
        # Red dominance in the actual generated image, before the ledger sees it.
        red = (frame[..., 2] - np.maximum(frame[..., 0], frame[..., 1])) > 0.25
        for name, mask in MARKS.items():
            region = (owner != 0) & (remap(mask.astype("f"), uv) > 0.5)
            row[name + "_n"] = region.sum()
            row[name + "_red"] = red[region].mean() if region.sum() > 100 else ""
            row[name + "_trusted"] = atlas.edited[mask].mean()
            row[name + "_candidate"] = candidates[mask].mean()
            row[name + "_chroma"] = (ledger.hits[mask] >= 3).mean()
        row["other_candidate"] = candidates[
            atlas.known & ~np.logical_or.reduce(list(MARKS.values()))
        ].mean()
        rows.append(row)
    write(out / "frames.csv", rows)


def panels(out):
    folder = out / "run"
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    sheet = Image.new("RGB", (1060, 354), "#0f2335")
    draw = ImageDraw.Draw(sheet)
    for j, (t, title) in enumerate(
        [
            (39, "After undo"),
            (40, "Paint + injected copy"),
            (41, "Injection stopped"),
            (50, "After another fold"),
        ]
    ):
        x = 10 + 262 * j
        draw.text((x, 11), f"{t}    {title}", font=font, fill="#ffca79")
        with Image.open(folder / f"frame-{t:02}.png") as im:
            sheet.paste(im.resize((252, 288), Image.Resampling.LANCZOS), (x, 40))
    sheet.save(out / "decision.jpg", quality=97)
    for tag, times in [
        ("timeline", [1, 10, 15, 20, 25, 30, 35, 40, 45, 50]),
        ("edits", [1, 8, 10, 20, 30, 39, 40, 41, 49, 50]),
    ]:
        page = Image.new("RGB", (1110, 594), "#0f2335")
        draw = ImageDraw.Draw(page)
        for i, t in enumerate(times):
            x = 10 + i % 5 * 220
            y = 39 + i // 5 * 292
            title = f"{t:02}   "
            if t in ACCIDENTS:
                title += "Both marks"
            elif t in (15, 25, 35, 45):
                title += "Fold"
            elif 32 <= t < 40:
                title += "Paint removed"
            elif t >= 40:
                title += "Repainted"
            elif t >= 8:
                title += "Paint only"
            else:
                title += "Initial view"
            draw.text((x, y - 27), title, font=font, fill="#ffca79")
            with Image.open(folder / f"frame-{t:02}.png") as im:
                page.paste(im.resize((210, 240), Image.Resampling.LANCZOS), (x, y))
        page.save(out / f"{tag}.jpg", quality=96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    measure(args.out)
    panels(args.out)
