"""Score target-locality and exercise material history on generated proposals."""

import argparse
import json
from pathlib import Path

import numpy as np
from change_evidence import project_observation
from identity_score import corr, hp, write
from PIL import Image, ImageDraw, ImageFont
from surface_admission import History
from surface_atlas import H, U, V, W, reference, scene
from transport_lab import SEEDS
from transport_score import gray, load


def history(out):
    folder = out / "run"
    original, known = reference(load(folder, "prompt-source"))
    generated, seen = project_observation(load(folder, "first-1701"), scene(20), (H, W))
    _, covered = project_observation(load(folder, "covered"), scene(15), (H, W))
    # No original values under the new patch. Adoption is a design action.
    new = seen & ~covered & (V < 333)
    base = original.copy()
    base[new] = 0
    book = History(base, np.where(V <= 332, 1, 2))
    adopted = book.apply(0, 1, new, generated)
    under = (abs(U - 121) < 30) & (abs(V - 478) < 5)
    second = book.apply(adopted, 2, under, np.array([0.1, 0.1, 0.8]))
    saved = book.rgb.copy()
    third = book.undo_local(adopted)
    assert np.array_equal(book.rgb[under], saved[under]) and np.array_equal(
        book.rgb[new], base[new]
    )
    book.checkout(second)
    assert np.array_equal(book.rgb, saved)
    # A competing branch can instead accept the measured region.
    book.checkout(0)
    alternate = book.apply(0, 1, new & known, original)
    book.checkout(third)
    assert not book.authored[new].any()
    book.checkout(alternate)
    assert np.array_equal(book.rgb[new & known], original[new & known])
    assert not book.authored[under].any()
    checks = []
    for revision in (0, adopted, second, third, alternate):
        book.checkout(revision)
        checks.append(
            {
                "revision": revision,
                "parent": book.nodes[revision][0] if revision else "",
                "authored": book.authored.sum(),
                "stone": book.authored[under].sum(),
            }
        )
    write(out / "history.csv", checks)


def gallery(folder, out, columns, crop=False):
    page = Image.new(
        "RGB", (len(columns) * 207 + 9, 3 * (430 if crop else 266) + 42), "#112330"
    )
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 15)
    for j, (key, title) in enumerate(columns):
        x = 9 + 207 * j
        draw.text((x, 10), title, font=font, fill="white")
        for i, seed in enumerate(SEEDS):
            y = 58 + (430 if crop else 266) * i
            if not j:
                draw.text((x, y - 23), f"Seed {seed}", font=font, fill="#ffca79")
            name = key if key in ["covered", "prompt-source"] else f"{key}-{seed}"
            with Image.open(folder / f"{name}.png") as im:
                page.paste(im.resize((198, 226), Image.Resampling.LANCZOS), (x, y))
                if crop:
                    page.paste(
                        im.crop((65, 60, 239, 200)).resize(
                            (198, 159), Image.Resampling.LANCZOS
                        ),
                        (x, y + 230),
                    )
    page.save(out, quality=97)


def run(out):
    folder = out / "run"
    rows = []
    src = load(folder, "prompt-source")
    owner = scene(0)[0]
    for seed in SEEDS:
        for name in ("neutral", "stone", "cloth", "scoped", "tinted"):
            frame = load(folder, f"{name}-{seed}")
            red = frame[..., 2] - frame[..., :2].max(-1) > 0.2
            fg = owner == 2
            cloth = owner == 1
            rows.append(
                {
                    "seed": seed,
                    "kind": name,
                    "stone_red": red[fg].mean(),
                    "cloth_red": red[cloth].mean(),
                    "spill": abs(frame[cloth] - src[cloth]).mean(),
                    "detail": corr(hp(gray(src))[cloth], hp(gray(frame))[cloth]),
                }
            )
    write(out / "prompt.csv", rows)
    history(out)
    gallery(
        folder,
        out / "prompt.jpg",
        [
            ("prompt-source", "Original"),
            ("neutral", "Neutral"),
            ("cloth", "Red fabric prompt"),
            ("stone", "Red stone prompt"),
            ("scoped", "Stone mask"),
            ("tinted", "Mask + color prior"),
        ],
    )
    gallery(
        folder,
        out / "reveal.jpg",
        [
            ("reuse", "Generated fill"),
            ("biased", "Shared shadow"),
            ("checked", "Contradiction held"),
            ("temporary", "Temporary fill"),
            ("observed", "Clean observations"),
            ("prompt-source", "Reference"),
        ],
        True,
    )
    count = 0
    for p in folder.glob("*.json"):
        expected = json.loads(p.read_text())
        if "status" in expected:
            continue
        with Image.open(p.with_suffix(".png")) as im:
            actual = json.loads(im.info["prompt"])
            for k, n in expected.items():
                assert all(actual[k][a] == n[a] for a in ("class_type", "inputs")), p
        count += 1
    print(count, "validated")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
