"""Independent rendering, derivative and acquisition checks."""

import csv
from pathlib import Path

import numpy as np
from chirp import run
from chirp_trials import scene
from continuous import fields, outside_band, system


def derivatives():
    for family in ("mixed", "stretch", "bend"):
        z, image, d, m = scene(7, family, 4, 0)
        height, dz, intensity, j, *_ = fields(m)
        np.testing.assert_allclose(height, z, atol=1e-12)
        np.testing.assert_allclose(intensity, image.ravel(), atol=1e-12)
        sites = [0, 127, 483, 800, 985]

        def objective(a, obs=image, depth=d, sites=sites):
            return system(a, obs.ravel(), 0.02, sites, depth[sites])

        _, _, rhs = objective(m)
        for i in range(m.size):
            plus = m.copy()
            minus = m.copy()
            plus.flat[i] += 1e-6
            minus.flat[i] -= 1e-6
            ph, _, pi, *_ = fields(plus)
            mh, _, mi, *_ = fields(minus)
            np.testing.assert_allclose((ph - mh) / 2e-6, dz[i], atol=1e-7)
            np.testing.assert_allclose((pi - mi) / 2e-6, j[i], atol=1e-7)
            diff = (objective(plus)[0] - objective(minus)[0]) / 4e-6
            np.testing.assert_allclose(diff, -rhs[i], atol=2e-5)
        flat = m.copy()
        flat[:, 4:] = 0
        for idx in (0, 2):
            np.testing.assert_allclose(
                fields(flat)[idx], fields(flat[:, :4])[idx], atol=1e-12
            )
    assert outside_band(np.array([[0.0, 1.0, 12.0, 0.0, 4.0, 5.0, 0.0]]))
    assert not outside_band(m)


def verify_path(index, family, strength, noise, method):
    with Path("bench/results/chirps.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (
                int(r["trial"]),
                r["family"],
                int(r["strength"]),
                float(r["sigma"]),
                r["method"],
            )
            == (index, family, strength, noise, method)
        ]
    assert len(rows) == 21
    z, im, d, _ = scene(index, family, strength, noise)
    sites = []

    def probe(site):
        assert site not in sites
        sites.append(site)
        return d[site]

    path = list(run(im, noise, probe))
    expected = next((n for n, r in enumerate(rows) if int(r["ready"])), 20)
    assert len(sites) == expected and len(path) == expected + 1
    for (field, _, risk, _, site), row in zip(path, rows[: len(path)], strict=True):
        assert site == int(row["site"])
        np.testing.assert_allclose(
            [1 - (field - z).var() / z.var(), risk],
            [float(row["r2"]), float(row["risk"])],
            atol=1e-8,
        )


if __name__ == "__main__":
    derivatives()
    for job in [
        (0, "mixed", 1, 0.005, "adaptive"),
        (4, "stretch", 2, 0.02, "adaptive"),
        (1003, "mixed", 4, 0.02, "holdout"),
    ]:
        verify_path(*job)
