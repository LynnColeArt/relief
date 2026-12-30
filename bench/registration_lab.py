"""G18. Measure errors of camera registration away from local motion."""

import argparse
from pathlib import Path

import numpy as np
from active_lab import CENTER, patches, render
from active_view import directions, register
from identity_score import write


def run(root, out):
    rows = []
    corners = np.float64(
        [[16, 16, 1], [112, 16, 1], [16, 112, 1], [112, 112, 1], [*CENTER, 1]]
    )
    for scene, ref in patches(root):
        for d in (0, 8):
            for k, action in enumerate(directions()):
                obs, truth = render(ref, d, action, 6, 8090 + k)
                m = register(ref, obs)
                error = (
                    np.linalg.norm(corners @ (m - truth).T, axis=1)
                    if m is not None
                    else None
                )
                rows.append(
                    {
                        "scene": scene,
                        "shift": d,
                        "angle": k * 45,
                        "ok": int(m is not None),
                        "raw": np.linalg.norm(
                            corners @ (truth - np.eye(2, 3)).T, axis=1
                        ).mean(),
                        "center": error[-1] if m is not None else "",
                        "worst": error.max() if m is not None else "",
                    }
                )
    write(out / "registration.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
