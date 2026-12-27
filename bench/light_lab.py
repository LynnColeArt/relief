"""Measure silent errors, audit-site selection and continuous shape transfer."""

import argparse
from pathlib import Path

import numpy as np
from illumination import (
    FACES,
    audit_site,
    direct,
    extend,
    fuse,
    illumination_edges,
    planes,
    shadow,
    unit,
)
from orientation import links, solve
from orientation_lab import GRID, N, X, Y, scene
from s0 import write_csv


def direction(degrees, tilt):
    a = np.radians(degrees)
    t = np.radians(tilt)
    return np.array([np.cos(a) * np.sin(t), np.sin(a) * np.sin(t), np.cos(t)])


def post_image(L, rng, missing=False):
    # Orthographic projection of a radius-3 vertical cylinder onto a horizontal plane.
    y, x = np.mgrid[-32:33, -32:33]
    u, v = -16 * L[:2] / L[2]
    t = np.clip((x * u + y * v) / max(1e-9, u * u + v * v), 0, 1)
    occluded = (x - t * u) ** 2 + (y - t * v) ** 2 <= 9
    value = np.where(occluded & (not missing), 0.14, 0.60)
    value[x * x + y * y <= 9] = 0.96
    return np.clip(value + rng.normal(0, 0.018, value.shape), 0, 1)


def face_values(L, rng, albedo=None):
    if albedo is None:
        albedo = np.ones(len(FACES))
    return np.clip(
        (0.08 + 0.70 * np.maximum(0, FACES @ L)) * albedo
        + rng.normal(0, 0.004, len(FACES)),
        0,
        1,
    )


def instruments(angles, tilt, rng, mode, phase=0):
    records = []
    for i, angle in enumerate(angles):
        # Tests with incorrect light association reverse the indicated sensor
        # at a random site, independent of the sign or observed cap.
        mismatch = rng.random() < 0.25
        S = direction(
            angle + 180 * (mismatch and mode in ("bad_post", "both_wrong")), tilt
        )
        P = direction(
            angle + 180 * (mismatch and mode in ("bad_faces", "both_wrong")), tilt
        )
        albedo = rng.uniform(0.65, 1.35, 5) if mode == "unequal" else None
        s = shadow(post_image(S, rng, missing=mode == "no_post"))
        p = unit(planes(face_values(P, rng, albedo))[:2])
        if mode == "sparse" and (X[i] + Y[i] + phase) % 2:
            s, p = np.zeros(2), np.zeros(2)
        records.append((s, p, fuse(s, p)))
    return np.array(records).transpose(1, 0, 2)


def count(truth, estimate, anchor):
    right = int((truth == estimate).sum()) - 1
    wrong = int((truth == -estimate).sum())
    return right, wrong, N - 1 - right - wrong


CASES = (
    "shared",
    "reverse_one",
    "reverse_strip",
    "reverse_half",
    "quarter_turn",
    "drift",
    "scattered",
)
MODES = ("clean", "no_post", "unequal", "bad_post", "bad_faces", "both_wrong", "sparse")


def graph_lab(out):
    rows = []
    audits = []
    sensors = []
    positions = np.column_stack([X, Y])
    distances = ((positions[:, None] - positions) ** 2).sum(axis=2)
    for seed in range(12):
        for case in CASES:
            _, vectors, truth, angles, tilts = scene(case, seed, with_tilt=True)
            tilt = tilts[0]
            if case == "reverse_one":
                # Move the exceptional light independently of the sensor errors.
                other = np.random.default_rng(seed + 9).integers(N)
                vectors[[0, other]] = vectors[[other, 0]]
                angles[[0, other]] = angles[[other, 0]]
                truth[[0, other]] = truth[[other, 0]]
            baseline = links(vectors, GRID)
            for mode in MODES:
                refs = instruments(
                    angles, tilt, np.random.default_rng(seed + 120), mode, seed % 2
                )
                methods = dict(zip(("post", "faces", "fused"), refs))
                methods["harmonic"] = extend(methods["fused"], GRID)
                if mode == "sparse":
                    light = methods["fused"]
                    valid = np.linalg.norm(light, axis=1) > 0
                    methods["nearest"] = light[
                        np.argmin(np.where(valid, distances, np.inf), axis=1)
                    ]
                for method, L in methods.items():
                    expected = np.array([unit(direction(a, tilt)[:2]) for a in angles])
                    valid = np.linalg.norm(L, axis=1) > 0
                    errors = np.degrees(
                        np.arccos(
                            np.clip((L[valid] * expected[valid]).sum(axis=1), -1, 1)
                        )
                    )
                    sensors.append(
                        {
                            "seed": seed,
                            "case": case,
                            "mode": mode,
                            "cue": method,
                            "accepted": len(errors),
                            "wrong_half": int((errors > 90).sum()),
                            "mean_degrees": float(errors.mean())
                            if len(errors)
                            else None,
                        }
                    )
                votes = {method: direct(vectors, L) for method, L in methods.items()}
                edges = {k: illumination_edges(v, GRID) for k, v in votes.items()}
                for anchor in range(N):
                    sign = int(truth[anchor])
                    base = solve(N, baseline, anchor, sign).signs
                    estimates = {
                        key: solve(N, e, anchor, sign).signs for key, e in edges.items()
                    }
                    # The directed estimates do not need a graph or an anchor.
                    local = votes["fused"].copy()
                    local[anchor] = sign
                    estimates["direct"] = local
                    filled = votes["harmonic"].copy()
                    filled[anchor] = sign
                    estimates["field"] = filled
                    # Anchor veto: a known disagreement blocks global transfer.
                    if votes["fused"][anchor] not in (0, sign):
                        veto = np.zeros_like(local)
                        veto[anchor] = sign
                    else:
                        veto = local
                    estimates["veto"] = veto
                    estimates["base"] = base
                    for method, pred in estimates.items():
                        right, wrong, unknown = count(truth, pred, anchor)
                        rows.append(
                            {
                                "seed": seed,
                                "case": case,
                                "mode": mode,
                                "anchor": anchor,
                                "method": method,
                                "correct": right,
                                "wrong": wrong,
                                "unresolved": unknown,
                            }
                        )
                    # The baseline and site chooser see no second orientation.
                    # Read the requested sign only after freezing the site.
                    site = audit_site(base, vectors, methods["fused"], anchor)
                    if site is not None:
                        wrong = base == -truth
                        far = np.argmax(distances[anchor])
                        audits.append(
                            {
                                "seed": seed,
                                "case": case,
                                "mode": mode,
                                "anchor": anchor,
                                "query": site,
                                "errors": int(wrong.sum()),
                                "correct_cues": int((votes["fused"] == truth).sum()),
                                "observed": int(bool(votes["fused"][site])),
                                "unanchored_errors": int(
                                    (estimates["direct"] == -truth).sum()
                                ),
                                "challenge": int(wrong[site]),
                                "random": float(wrong.sum() / (N - 1)),
                                "farthest": int(wrong[far]),
                            }
                        )
    write_csv(out / "graph.csv", rows)
    write_csv(out / "audit.csv", audits)
    write_csv(out / "sensors.csv", sensors)
    summarize(
        out,
        "graph",
        rows,
        ("case", "mode", "method"),
        ("correct", "wrong", "unresolved"),
    )
    summarize(
        out,
        "audit",
        audits,
        ("case", "mode"),
        ("challenge", "random", "farthest", "observed"),
    )
    summarize(
        out,
        "sensors",
        sensors,
        ("case", "mode", "cue"),
        ("accepted", "wrong_half", "mean_degrees"),
    )


def curvature_lab(out):
    from illumination import principal_candidates, tensor_path

    y, x = np.mgrid[-16:17, -16:17] / 16
    xy = np.column_stack((x.ravel(), y.ravel()))
    rows = []
    for seed in range(12):
        rng = np.random.default_rng(330 + seed)
        for case in (
            "dome",
            "cylinder",
            "saddle",
            "transition",
            "aligned",
            "hidden_flip",
        ):
            angles = np.linspace(-0.65, 0.65, 17)
            if case in ("aligned", "hidden_flip"):
                angles *= 0
            L = direction(0, 32)
            for noise in ("exact", "noisy", "plane_light"):
                truth = []
                candidates = []
                light = planes(face_values(L, rng)) if noise == "plane_light" else L
                for k, phi in enumerate(angles):
                    rotation = np.array(
                        [[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]]
                    )
                    transverse = {
                        "dome": 0.27,
                        "saddle": -0.27,
                        "cylinder": 0,
                        "transition": 0.27 if k < 8 else -0.27,
                        "aligned": -0.27,
                        "hidden_flip": 0.27 if k < 8 else -0.27,
                    }[case]
                    H = rotation @ np.diag([0.53, transverse]) @ rotation.T
                    slopes = xy @ H
                    image = 0.09 + 0.62 * (L[2] + slopes @ L[:2]) / np.sqrt(
                        1 + (slopes**2).sum(axis=1)
                    )
                    if noise != "exact":
                        image += rng.normal(0, 0.002, image.shape)
                    truth.append(H)
                    candidates.append(principal_candidates(image, xy, light, 0.09))
                # One independently known transverse sign fixes the first patch.
                known = np.sign(truth[0][1, 1])
                anchored = [p.copy() for p in candidates]
                anchored[0] = [
                    (h, c + int(known != 0 and h[1, 1] * known < 0))
                    for h, c in anchored[0]
                ]
                for mode, seq, w in [
                    ("local", candidates, 0),
                    ("chain", candidates, 0.08),
                    ("one_sign", anchored, 0.08),
                ]:
                    fit = tensor_path(seq, w)
                    for k in range(1, len(angles)):
                        err = fit[k] - truth[k]
                        dh = 0.5 * ((xy @ err) * xy).sum(axis=1)
                        rows.append(
                            {
                                "seed": seed,
                                "case": case,
                                "noise": noise,
                                "mode": mode,
                                "index": k,
                                "tensor_error": float(np.linalg.norm(err)),
                                "height_rmse": float(np.sqrt(np.mean(dh**2))),
                                "true_min": float(np.linalg.eigvalsh(truth[k])[0]),
                                "fit_min": float(np.linalg.eigvalsh(fit[k])[0]),
                            }
                        )
    write_csv(out / "curvature.csv", rows)
    summarize(
        out,
        "curvature",
        rows,
        ("case", "noise", "mode"),
        ("tensor_error", "height_rmse"),
    )


def summarize(out, name, rows, keys, fields):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for key, group in groups.items():
        stats = dict(zip(keys, key))
        stats["count"] = len(group)
        for field in fields:
            values = [r[field] for r in group if r[field] is not None]
            stats[field] = float(np.mean(values)) if values else None
        result.append(stats)
    write_csv(out / (name + "_summary.csv"), result)


if __name__ == "__main__":
    import subprocess

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True)
    graph_lab(out)
    curvature_lab(out)
    (out / "revision.txt").write_text(
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
    )
