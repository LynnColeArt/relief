"""Independent rendering, derivative and acquisition checks."""

import csv
from pathlib import Path

import numpy as np
from continuous import fields, outside_band, system
from local_trials import scene
from localized import run


def derivatives():
    for radius in (1.5, 5, 12):
        z, image, d, _, _, m = scene(7, radius, 0)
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
        assert not outside_band(m)
        m[0, 9] = -1
        assert outside_band(m)


def verify_path(local):
    archive = "packet-local" if local else "packets"
    with Path(f"bench/results/{archive}.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if int(r["trial"]) == 0
            and float(r["radius"]) == 2
            and float(r["sigma"]) == 0.01
        ]
    assert len(rows) == 21
    z, im, d, feature, roi, _ = scene(0, 2, 0.01)
    sites = []

    def probe(site):
        assert site not in sites
        sites.append(site)
        return d[site] + 3.0

    path = list(run(im, 0.01, probe, local=local))
    expected = next((n for n, r in enumerate(rows) if int(r["ready"])), 20)
    assert len(sites) == expected and len(path) == expected + 1
    for (field, _, risk, ready, site), row in zip(path, rows[: len(path)], strict=True):
        assert site == int(row["site"]) and ready == bool(int(row["ready"]))
        e = field - z
        e -= e.mean()
        np.testing.assert_allclose(
            [
                risk,
                1 - e.var() / z.var(),
                1 - e[roi] @ e[roi] / (feature[roi] @ feature[roi]),
            ],
            [float(row[k]) for k in ("risk", "r2", "local")],
            atol=1e-8,
        )


if __name__ == "__main__":
    derivatives()
    verify_path(False)
    verify_path(True)
    print("Packet derivatives and offset-invariant acquisition paths verified.")
