"""Newly exposed surface, evidence ablations and return at a later pose."""

import argparse
from pathlib import Path

import numpy as np
from admission_sampler import submit, view
from change_evidence import project_observation
from identity_score import corr, hp, write
from surface_admission import Evidence, State
from surface_atlas import H, U, V, W, reference, scene
from transport_lab import SEEDS, remap
from transport_score import gray, load

SHAPE = (H, W)
FACE = (abs(U - 132) < 72) & (abs(V - 66) < 60)


def captures(truth, known, condition):
    rng = np.random.default_rng(612)
    for i, t in enumerate([10, 20, 30]):
        owner, depth, uv, _, n = scene(t)
        gain = 0.78 + 0.15 * np.cos(uv[..., 0] / 60 + i * 2.1)
        signal = remap(truth, uv) * gain[..., None]
        x = uv[..., 0]
        if condition == "moving":
            signal[abs(x - (70 + 65 * i)) < 13] *= 0.53
        if condition == "stationary":
            signal[abs(x - 135) < 20] *= 0.53
        if condition == "glare" and i == 1:
            signal[abs(x - 135) < 20] += 0.25
        signal = np.clip(signal + rng.normal(0, 0.008, signal.shape), 0, 1)
        rgb, mask = project_observation(signal, (owner, depth, uv, gain, n), SHAPE)
        yield rgb, mask & known


def confirmation(truth, known, shadow):
    owner, depth, uv, _, n = scene(40)
    gain = 0.8 + 0.1 * np.sin(uv[..., 1] / 48)
    signal = remap(truth, uv) * gain[..., None]
    if shadow:
        signal[abs(uv[..., 0] - 135) < 20] *= 0.53
    signal = np.clip(
        signal + np.random.default_rng(513).normal(0, 0.008, signal.shape), 0, 1
    )
    rgb, valid = project_observation(signal, (owner, depth, uv, gain, n), SHAPE)
    return rgb, valid & known


def run(out, server):
    folder = out / "run"
    initial, seen = project_observation(load(folder, "covered"), scene(15), SHAPE)
    truth, known = reference(load(folder, "prompt-source"))
    region = FACE & ~seen & known
    rows = []
    checks = []
    for seed in SEEDS:
        first, valid = project_observation(
            load(folder, f"first-{seed}"), scene(20), SHAPE
        )
        for condition in ["clean", "moving", "stationary", "glare"]:
            bank = Evidence(SHAPE)
            bank.propose(initial, seen)
            bank.propose(first, valid)
            for _ in range(50):
                bank.propose(first, valid)
            proposed, status = bank.resolve()
            assert not (status == State.CONSENSUS).any()
            for i, (rgb, mask) in enumerate(captures(truth, known, condition)):
                if not bank.capture(rgb, mask, i, i):
                    raise ValueError("Unexpected duplicate capture")
                result, status = bank.resolve()
                accepted = region & (status == State.CONSENSUS)
                wrong = np.max(abs(result - truth), axis=-1) > 0.10
                rows.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "observations": i + 1,
                        "n": region.sum(),
                        "accepted": accepted.sum(),
                        "disputed": (status[region] == State.DISPUTED).sum(),
                        "wrong": (accepted & wrong).sum(),
                    }
                )
            if seed == SEEDS[0]:
                for shadow, changed in [(True, False), (True, True), (False, True)]:
                    challenge = confirmation(truth, known, shadow)
                    final, flags = bank.confirm(*challenge, 4, 4, changed_setup=changed)
                    accepted = region & (flags == State.VERIFIED)
                    wrong = np.max(abs(final - truth), axis=-1) > 0.10
                    checks.append(
                        {
                            "condition": condition,
                            "shadow": shadow,
                            "changed": changed,
                            "n": region.sum(),
                            "accepted": accepted.sum(),
                            "wrong": (accepted & wrong).sum(),
                        }
                    )
            if condition == "stationary":
                fresh, fresh_valid = confirmation(truth, known, False)
                final, flags = bank.confirm(
                    fresh, fresh_valid, 4, 4, changed_setup=True
                )
                # Only confirmed material is durable. Rendering can use a fallback.
                if seed == SEEDS[0]:
                    verified = flags == State.VERIFIED
                    np.savez_compressed(
                        out / "identity.npz",
                        verified=verified,
                        rgb=np.where(verified[..., None], final, 0),
                        state=flags,
                    )
                temporary = final.copy()
                use = (flags != State.VERIFIED) & fresh_valid
                temporary[use] = fresh[use]
                for name, image in [
                    ("biased", result),
                    ("checked", final),
                    ("temporary", temporary),
                ]:
                    submit(folder, server, name, seed, *view(image, bank.filled, 50))
            if condition == "clean":
                for name, image, coverage in [
                    ("reuse", proposed, bank.filled),
                    ("observed", result, bank.filled | (status == State.CONSENSUS)),
                ]:
                    submit(folder, server, name, seed, *view(image, coverage, 50))
    write(out / "simulated.csv", rows)
    write(out / "checks.csv", checks)
    scores = []
    owner, _, uv, light, _ = scene(50)
    roi = (owner == 1) & (remap(region.astype("f"), uv) > 0.99)
    target = remap(truth, uv) * light[..., None]
    for seed in SEEDS:
        for arm in ("reuse", "observed", "biased", "checked", "temporary"):
            for stage in ("init", "render"):
                path = f"{arm}-{seed}" + ("-init" if stage == "init" else "")
                frame = load(folder, path)
                scores.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "stage": stage,
                        "face": corr(hp(gray(frame))[roi], hp(gray(target))[roi]),
                        "mae": np.mean(abs(frame[roi] - target[roi])),
                    }
                )
    write(out / "reveal.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.out, args.server)
