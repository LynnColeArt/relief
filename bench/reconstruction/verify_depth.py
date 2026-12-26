"""Validate a Schur-complement score against direct stacked least squares."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from adaptive import OUT, SD, N
from depth_discovery import Audit, revisit
from depth_trials import scene
from discovery import fit
from expand import dictionary


def check(record):
    _, _, image, values = scene(record["key"])
    modes = record["modes"]
    sites = record["sites"]
    model = Audit(image, record["key"][1], modes)
    model.linearize(record["seed"])
    z = values[sites]
    w, a, _, b, c, p = model.posterior(sites, z)
    # Form all data rows directly, keeping a separate unpenalized intercept.
    data = np.vstack((model.j.T, model.base[:, sites].T / SD))
    data = np.column_stack((data, np.r_[np.zeros(N), np.ones(len(z)) / SD]))
    target = np.r_[model.r, z / SD]
    q = np.linalg.qr(data, mode="reduced")[0]
    residual = target - q @ (q.T @ target)
    _, _, dx, dy = dictionary()
    # Recover the image Jacobian at the same linearization point.
    _, _, _, g, h = fit(image.ravel(), model.ids, record["seed"])
    for k in [0, 1, 20, 100, len(w) - 2]:
        j = model.indices[k]
        pair = np.vstack(
            ((dx[j] * g + dy[j] * h).T / model.noise, model.extra[k][:, sites].T / SD)
        )
        filtered = pair - q @ (q.T @ pair)
        matrix = np.block(
            [[data, pair], [np.zeros((2, data.shape[1])), 10 * np.eye(2)]]
        )
        beta = np.linalg.lstsq(matrix, np.r_[target, 0, 0], rcond=None)[0]
        np.testing.assert_allclose(beta[-2:], b[k], atol=1e-10)
        np.testing.assert_allclose(beta[:-3], a - b[k] @ p[k], atol=1e-10)
        reduced = np.eye(2) + 0.01 * filtered.T @ filtered
        gain = beta[-2:] @ filtered.T @ residual
        logbf = 0.5 * (gain - np.linalg.slogdet(reduced)[1])
        np.testing.assert_allclose(
            np.log(w[k] / w[-1] * (len(w) - 1)), logbf, atol=1e-8
        )
        np.testing.assert_allclose(0.01 * np.linalg.inv(reduced), c[k], atol=1e-10)
    # Reuse existing depths. No repeated sensor query, even under a shift.
    for challenge in (True, False):
        results = []
        for shift in [0.0, 42.0]:
            queried = []

            def read(i, queried=queried, shift=shift):
                assert i not in sites and i not in queried
                queried.append(i)
                return values[i] + shift

            start = np.array(record["seed"]) @ model.base + shift
            estimate, extra, count = revisit(
                image,
                model.noise,
                modes,
                start,
                {s: values[s] + shift for s in sites},
                read,
                challenge=challenge,
            )
            assert count == len(queried) <= 2 + int(challenge)
            results.append((queried, extra, estimate - shift))
        assert results[0][:2] == results[1][:2]
        np.testing.assert_allclose(results[0][2], results[1][2], atol=1e-9)


def verify_stops(job):
    record, summary = job
    z, _, image, values = scene(record["key"])
    sites = record["sites"]
    modes = record["modes"]
    freq, b, *_ = dictionary()
    start = np.array(record["seed"]) @ b[[freq.index(tuple(m)) for m in modes]].reshape(
        -1, N
    )
    for challenge in (False, True):
        queried = []

        def read(i, queried=queried):
            assert i not in sites and i not in queried
            queried.append(i)
            return values[i]

        estimate, _, n = revisit(
            image,
            record["key"][1],
            modes,
            start,
            {s: values[s] for s in sites},
            read,
            challenge=challenge,
        )
        prefix = "challenge_" if challenge else ""
        assert len(queried) == n == int(summary[prefix + "added"])
        np.testing.assert_allclose(
            1 - (estimate - z).var() / z.var(),
            float(summary[prefix + "score"]),
            atol=1e-9,
        )


if __name__ == "__main__":
    paths = json.loads((OUT / "depth-paths.json").read_text())
    for r in [x for x in paths if x["sites"]][::27]:
        check(r)

    with (OUT / "depth-summary.csv").open() as f:
        summary = {
            (int(r["trial"]), int(r["u"]), int(r["v"])): r
            for r in csv.DictReader(f)
            if r["method"] == "adaptive"
        }
    jobs = [
        (r, summary[i, u, v]) for r in paths for i, sd, u, v in [r["key"]] if r["sites"]
    ]
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(verify_stops, jobs))
