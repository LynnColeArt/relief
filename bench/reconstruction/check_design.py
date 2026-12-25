"""Independent posterior checks and misspecification controls."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from adaptive import SD, L, N, X, Y, infer, trajectory
from dense import render, surface, write


def verify():
    rng = np.random.default_rng(991)
    u = rng.normal(size=(1, N, 6))
    u -= u.mean(1, keepdims=True)
    prior = rng.normal(size=(1, 6))
    cov = np.eye(6)[None] * 0.01
    measured = []
    values = rng.normal(size=N)

    def read(i):
        measured.append(i)
        return values[i]

    expected = int((u[0] ** 2).sum(1).argmax())
    for n, (estimate, _) in enumerate(trajectory((u, prior, cov, np.zeros(1)), read)):
        assert len(set(measured)) == len(measured) == n
        if not n:
            np.testing.assert_allclose(estimate, u[0] @ prior[0])
            continue
        assert measured[-1] == expected
        # Independent batch ridge regression with an unpenalized constant.
        design = np.column_stack((u[0], np.ones(N)))
        matrix = np.vstack((design[measured] / SD, np.eye(6, 7) * 10))
        target = np.r_[values[measured] / SD, prior[0] * 10]
        solution = np.linalg.lstsq(matrix, target, rcond=None)[0]
        np.testing.assert_allclose(estimate, design @ solution, atol=1e-9)
        variance = ((design @ np.linalg.inv(matrix.T @ matrix)) * design).sum(1)
        variance[measured] = -1
        expected = int(variance.argmax())

    field = np.cos(2 * np.pi * X / 8).ravel()
    basis = np.zeros((2, N, 6))
    basis[:, :, 0] = field
    a = np.zeros((2, 6))
    a[:, 0] = [1, -1]
    sites = []

    def probe(i):
        sites.append(i)
        return 42 - field[i]

    paths = list(
        trajectory((basis, a, np.zeros((2, 6, 6)), np.zeros(2)), probe, budget=2)
    )
    assert sites == [0, 4]
    np.testing.assert_allclose(paths[1][0], 41)
    np.testing.assert_allclose(paths[2][0], 42 - field)


def control(job):
    i, noise = job
    z, p, q = surface(i, seed=591736)
    k = 2 * np.pi / 32
    phase = np.random.default_rng(573 + i).uniform(0, 2 * np.pi)
    angle = k * (3 * X - 2 * Y) + phase
    z += 0.06 * np.cos(angle)
    p -= 0.06 * 3 * k * np.sin(angle)
    q += 0.06 * 2 * k * np.sin(angle)
    image = render(p, q, L) + np.random.default_rng(311000 + i).normal(
        0, noise, z.shape
    )
    values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
    return [
        {
            "trial": i,
            "sigma": noise,
            "count": n,
            "r2": 1 - (estimate - z.ravel()).var() / z.var(),
            "risk": risk,
        }
        for n, (estimate, risk) in enumerate(
            trajectory(infer(image, noise), values.__getitem__)
        )
    ]


def audit_support():
    """Diagnostic only. Check the frequencies offered by the image screen."""
    import csv

    from adaptive import proposals
    from dense import OUT

    with (OUT / "adaptive.csv").open() as stream:
        for row in csv.DictReader(stream):
            sd = float(row["sigma"])
            if row["method"] != "adaptive" or row["count"] != "16" or sd < 0.03:
                continue
            i = int(row["trial"])
            z, p, q = surface(i, seed=591736)
            im = render(p, q, L) + np.random.default_rng(311000 + i).normal(
                0, sd, z.shape
            )
            basis = proposals(im)[0]
            # Orthogonal projection onto each six-dimensional span.
            energy = ((basis.swapaxes(1, 2) @ z.ravel()) ** 2).sum(1) * 2 / N
            covered = np.isclose(energy.max(), (z * z).sum())
            assert covered == (float(row["r2"]) >= 0.99)


if __name__ == "__main__":
    verify()
    audit_support()
    with ProcessPoolExecutor(3) as pool:
        write(
            "adaptive-control.csv",
            [
                r
                for rows in pool.map(
                    control, [(i, s) for s in [0.005, 0.03] for i in range(30)]
                )
                for r in rows
            ],
        )
