"""Independent point-depth track for the transverse mixture."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dense import OUT, light, render, run, score, summary, surface, write


def evaluate(job):
    i, jitter = job
    truth, p, q = surface(i, seed=810231)
    rng = np.random.default_rng(18100 + i)
    y, x = np.indices(truth.shape)
    keep = (y % 4 == 0) & (x % 4 == 0)
    noise = rng.normal(0, 0.005, truth.shape)[keep].reshape(8, 8)
    if jitter:
        # One independent position per 4 × 4 cell on the identical surface.
        ry, rx = np.indices((8, 8))
        keep[:] = False
        keep[
            4 * ry + rng.integers(4, size=ry.shape),
            4 * rx + rng.integers(4, size=rx.shape),
        ] = True
    anchors = np.where(keep, truth + noise[y // 4, x // 4], 0)
    sy, sx = np.where(keep)
    dx, dy = abs(x[:, :, None] - sx), abs(y[:, :, None] - sy)
    nearest = np.argmin(
        np.minimum(dx, 32 - dx) ** 2 + np.minimum(dy, 32 - dy) ** 2, axis=2
    )
    seed = anchors[keep][nearest]
    l = light(90)
    image = render(p, q, l)
    rows = []
    for name in ["seed", "geometry", "refined"]:
        info = {}
        if name == "seed":
            h = seed
        else:
            fit = run(
                image,
                l,
                seed=seed,
                anchors=(anchors, keep.astype(float) / 0.005**2),
                sigma=0.01,
                delta=3,
                regularization=10,
                valid=np.full(x.shape, name == "refined"),
            )
            h = fit["fields"][0]
            info = summary(fit["reports"][0])
        e = h - truth
        s = score(h, truth, p, q)
        rows.append(
            dict(
                trial=i,
                layout="jitter" if jitter else "grid",
                method=name,
                measured=np.sqrt(np.mean(e[keep] ** 2)),
                withheld=np.sqrt(np.mean(e[~keep] ** 2)),
                hit=0.8 <= s["gain"] <= 1.2 and abs(s["phase"] or 0) <= 15,
                **s,
                **info,
            )
        )
    if not jitter:
        single = run(image, l, seed="linear")
        unaided = single["fields"][0]
        s = score(unaided, truth, p, q)
        rows.append(
            dict(
                trial=i,
                layout="none",
                method="single",
                hit=0.8 <= s["gain"] <= 1.2 and abs(s["phase"] or 0) <= 15,
                **s,
                **summary(single["reports"][0]),
            )
        )
    if i in (0, 100):
        fields = {
            "truth": truth.tolist(),
            "image": image.tolist(),
            "z": h.tolist(),
            "mask": keep.tolist(),
        }
        if not jitter:
            fields["unaided"] = unaided.tolist()
        (OUT / f"anchor-{i}-{int(jitter)}.json").write_text(json.dumps(fields))
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        write(
            "transverse.csv",
            [
                r
                for group in pool.map(
                    evaluate, [(i, j) for i in range(200) for j in (False, True)]
                )
                for r in group
            ],
        )
