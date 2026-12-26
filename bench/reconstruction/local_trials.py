"""Two overlapping packets. Only the renderer and scorer know their parameters."""

import localized
import numpy as np
from adaptive import SD, L, N, X, Y
from dense import render


def scene(i, radius, noise, kind="transverse"):
    rng = np.random.default_rng(259000 + i)
    params = []
    z, p, q = np.zeros((3, 32, 32))
    x = X - 15.5
    y = Y - 15.5
    for j, (amp, u, v, w) in enumerate(
        [(0.36, 4.0, 0.0, radius), (0.19, 1.0, 3.0, 12.0)]
    ):
        phi = rng.uniform(-np.pi, np.pi)
        cx, cy = rng.uniform(-7, 7, 2)
        u += rng.uniform(-0.4, 0.4)
        if j:
            v += rng.uniform(-0.4, 0.4)
        elif kind == "oblique":
            v = 2.0
        xx, xy, yy = rng.uniform(-0.75, 0.75, 3)
        t = (
            2
            * np.pi
            * (
                (u * x + v * y) / 32
                + (0.5 * xx * x * x + xy * x * y + 0.5 * yy * y * y) / 1024
            )
            + phi
        )
        envelope = amp * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / w**2)
        h = envelope * np.cos(t)
        slope = -envelope * np.sin(t) * 2 * np.pi / 32
        z += h
        p += slope * (u + (xx * x + xy * y) / 32) - h * (x - cx) / w**2
        q += slope * (v + (xy * x + yy * y) / 32) - h * (y - cy) / w**2
        params.append(
            [amp * np.cos(phi), -amp * np.sin(phi), u, v, xx, xy, yy, cx, cy, np.log(w)]
        )
        if j == 0:
            detail = h.ravel()
            region = ((x - cx) ** 2 + (y - cy) ** 2 <= (2 * w) ** 2).ravel()
    im = render(p, q, L) + np.random.default_rng(260000 + i).normal(0, noise, z.shape)
    depths = z.ravel() + np.random.default_rng(261000 + i).normal(0, SD, N)
    return z.ravel(), im, depths, detail, region, np.array(params)


def trial(job):
    i, radius, noise, kind, method = job
    z, im, d, feature, roi, _ = scene(i, radius, noise, kind)
    order = (
        np.random.default_rng(262000 + i).permutation(N) if method == "random" else None
    )
    path = localized.run(
        im,
        noise,
        d.__getitem__,
        trace=True,
        budget=20,
        order=order,
        local=method == "local",
    )
    rows = []
    mask = np.ones(N, bool)
    for n, (field, modes, risk, ready, site) in enumerate(path):
        if n:
            assert mask[site]
            mask[site] = False
        error = field - z
        error -= error.mean()
        rows.append(
            {
                "trial": i,
                "radius": radius,
                "sigma": noise,
                "kind": kind,
                "method": method,
                "n": n,
                "site": site,
                "risk": risk,
                "ready": int(ready),
                "r2": 1 - error.var() / z.var(),
                "local": 1 - (error[roi] ** 2).mean() / (feature[roi] ** 2).mean(),
                "withheld": 1 - error[mask].var() / z[mask].var(),
                "found": len(modes),
            }
        )
    assert len(rows) == 21
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    from dense import write

    with ProcessPoolExecutor(6) as pool:
        rows = []
        for method, kind, levels, radii, start, count in [
            (
                "adaptive",
                "transverse",
                [0.02, 0.005, 0.01],
                [12, 8, 5, 3, 2, 1.5],
                0,
                20,
            ),
            ("adaptive", "oblique", [0.02], [12, 5, 3, 2, 1.5], 0, 15),
            ("random", "transverse", [0.02], [12, 5, 3, 2], 0, 15),
            (
                "holdout",
                "transverse",
                [0.02, 0.005, 0.01],
                [12, 8, 5, 3, 2, 1.5],
                1000,
                20,
            ),
        ]:
            for sd in levels:
                for w in radii:
                    paths = list(
                        pool.map(
                            trial,
                            [
                                (i, w, sd, kind, method)
                                for i in range(start, start + count)
                            ],
                        )
                    )
                    rows.extend(r for p in paths for r in p)
                    write("packets.csv", rows)
                    print(
                        method,
                        kind,
                        sd,
                        w,
                        [
                            (
                                sum(p[n]["r2"] >= 0.99 for p in paths),
                                sum(p[n]["local"] >= 0.99 for p in paths),
                            )
                            for n in [0, 8, 12, 16, 20]
                        ],
                        flush=True,
                    )

        jobs = [
            (i, w, sd, "transverse", "local")
            for sd in [0.005, 0.01, 0.02]
            for w in [12, 8, 5, 3, 2, 1.5]
            for i in range(20)
        ]
        jobs.extend(
            (i, w, 0.02, "transverse", "local")
            for w in [12, 5, 3, 2]
            for i in range(1000, 1020)
        )
        write("packet-local.csv", [r for group in pool.map(trial, jobs) for r in group])
