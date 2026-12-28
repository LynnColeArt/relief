"""Blind challenge selection on the first-reveal chart and Middlebury stereo."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from admission_reveal import FACE
from identity_score import write
from next_observation import choose, complement, directions
from surface_atlas import reference
from transport_score import load
from transport_stereo import sample


def trial(texture, condition, seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices(texture.shape[:2], dtype="f")
    x -= x.mean()
    y -= y.mean()
    a, b = rng.uniform(0, 2 * np.pi, 2)
    offset = rng.uniform(-18, 18, 2)
    width = rng.uniform(10, 21, 2)

    def stripe(angle, i, control):
        # Intersection of an extruded strip with the receiver along parallel rays.
        distance = (x - 48 * control[0]) * np.cos(angle) + (
            y - 48 * control[1]
        ) * np.sin(angle)
        return np.clip((width[i] - abs(distance - offset[i])) / 3 + 0.5, 0, 1)

    def observe(action):
        light, camera = action[:2], action[2:]
        value = texture.copy()
        if condition in ("shadow", "mixed", "locked", "threshold", "decoy"):
            if condition == "locked" or (
                condition == "threshold" and np.linalg.norm(light) < 0.2
            ):
                light = np.zeros(2)
            value *= 1 - 0.47 * stripe(a, 0, light)[..., None]
        if condition in ("reflection", "mixed", "decoy"):
            # View-dependent reflection of a bright strip. Decoy is displaced toward the edge.
            if condition == "decoy":
                camera = camera + 0.85 * np.array([np.cos(b), np.sin(b)])
            value += 0.23 * stripe(b, 1, camera)[..., None]
        return np.clip(value + rng.normal(0, 0.008, value.shape).astype("f"), 0, 1)

    initial = np.stack([observe(np.zeros(4)) for _ in range(3)])
    center = np.median(initial, axis=0)
    stable = np.ptp(initial, axis=0).max(2) <= 0.08
    probes = np.array([[observe(-d), observe(d)] for d in np.eye(4) * 0.07])
    actions = directions()
    pick, _ = choose(probes, stable, actions)

    # Retry silence at a wider baseline, with a separate noise stream so
    # the scored captures remain identical across policies.
    retry = pick
    if pick is None:
        original = rng
        rng = np.random.default_rng(1000 + seed)
        wide = np.array([[observe(-d), observe(d)] for d in np.eye(4) * 0.30])
        retry, _ = choose(wide, stable, actions)
        rng = original
    conflicts = np.stack([abs(observe(d) - center).max(2) > 0.08 for d in actions])
    first = conflicts[pick] if pick is not None else np.zeros_like(stable)
    second = complement(probes, stable & ~first, actions, pick)
    both = first if second is None else first | conflicts[second]

    # Only the scorer sees the reference and counterfactual outcomes.
    wrong = stable & (abs(center - texture).max(2) > 0.10)
    good = stable & ~wrong

    def score(conflict):
        return np.array([(conflict & wrong).sum(), (conflict & good).sum()])

    results = np.stack([score(mask) for mask in conflicts])
    best = results[:, 0].argmax()
    for policy, counts in [
        ("light_x", results[0]),
        ("camera_x", results[8]),
        ("uniform", results.mean(0)),
        ("adaptive", results[pick] if pick is not None else [0, 0]),
        ("oracle", results[best]),
        ("multiscale", results[retry] if retry is not None else [0, 0]),
        ("fixed_pair", score(conflicts[0] | conflicts[8])),
        ("adaptive_pair", score(both)),
    ]:
        yield {
            "condition": condition,
            "seed": seed,
            "policy": policy,
            "wide_policy_pick": retry if retry is not None else -1,
            "first_pick": pick if pick is not None else -1,
            "second_pick": second if second is not None else -1,
            "wrong": wrong.sum(),
            "good": good.sum(),
            "exposed": counts[0],
            "collateral": counts[1],
        }


def photos(path):
    """Choose an alternate illumination using only camera 1 as a scout."""
    with ZipFile(path) as z:

        def read(name):
            raw = z.read(f"{path.stem}/{name}.png")
            return cv.imdecode(
                np.frombuffer(raw, np.uint8), cv.IMREAD_UNCHANGED
            ).astype("f")

        dl, dr = [read(f"disp{i}") / 3 for i in (1, 5)]

        def images(view):
            return np.stack(
                [read(f"Illum{i}/Exp2/view{view}")[..., :3] / 255 for i in (1, 2, 3)]
            )

        scout = images(1)
        valid = (scout.max(3) < 0.98) & (scout.mean(3) > 0.08)
        common = valid.all(0) & (dl > 0)
        gains = np.median(np.log(scout[:, common] + 0.01), axis=1)

        def balance(rgb):
            values = np.maximum(
                (rgb + 0.01) * np.exp(gains[0] - gains)[:, None, None, :] - 0.01, 0
            )
            return values / (0.03 + values.sum(3, keepdims=True))

        pilot = balance(scout)[:, common]

        def rates(values, base):
            return (abs(values - values[base]).max(2) > 0.04).mean(1)

        scores = [rates(pilot, i) for i in range(3)]
        choices = [
            max((j for j in range(3) if j != i), key=s.__getitem__)
            for i, s in enumerate(scores)
        ]
        target = images(5)
    x = np.indices(dr.shape, dtype="f")[1]
    new = (dr > 0) & (sample(dl, x + dr) - dr >= 3) & (x + dr < dr.shape[1] - 1)
    usable = new & ((target.max(3) < 0.98) & (target.mean(3) > 0.08)).all(0)
    if not usable.any():
        return
    held = balance(target)[:, usable]
    for i, pick in enumerate(choices):
        result = rates(held, i)
        other = 3 - i - pick
        yield {
            "scene": path.stem,
            "base": i + 1,
            "choice": pick + 1,
            "n": usable.sum(),
            "scout": scores[i][pick],
            "alternative": scores[i][other],
            "adaptive": result[pick],
            "fixed": result[(i + 1) % 3],
            "uniform": result.sum() / 2,
            "oracle": result.max(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("zig-out/physical"))
    parser.add_argument("--run", type=Path, default=Path("zig-out/admission/run"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth, known = reference(load(args.run, "prompt-source"))
    assert known[FACE].all()
    texture = truth[FACE].reshape(119, 143, 3)
    conditions = [
        "shadow",
        "reflection",
        "mixed",
        "decoy",
        "clean",
        "locked",
        "threshold",
    ]
    write(
        args.out / "challenge.csv",
        [row for c in conditions for s in range(32) for row in trial(texture, c, s)],
    )
    write(
        args.out / "scout.csv",
        [row for p in sorted(args.data.glob("*.zip")) for row in photos(p)],
    )
