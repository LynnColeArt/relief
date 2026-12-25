"""Frozen phase replay and precision sensitivity. Keep separate from tuning."""

from concurrent.futures import ThreadPoolExecutor

from dense import light, render, run, score, summary, surface, write


def evaluate(job):
    trial, angle = job
    truth, p, q = surface(trial, seed=810231)
    l = light(angle)
    image = render(p, q, l)
    rows = []
    for mode in ["fused", "generic", "mixed"] if trial < 6 else ["fused"]:
        obs = image.astype("f4") if mode == "mixed" else image
        result = run(obs, l, seed="linear", fused=mode != "generic")
        z = result["fields"][0]
        if mode == "mixed":
            z = z.astype("f4").astype("f8")
        row = score(z, truth, p, q)
        rows.append(
            dict(
                trial=trial,
                angle=angle,
                mode=mode,
                hit=0.8 <= row["gain"] <= 1.2 and abs(row["phase"] or 0) <= 15,
                **row,
                **summary(result["reports"][0]),
            )
        )
    return rows


if __name__ == "__main__":
    jobs = [(i, a) for i in range(100) for a in (0, 60, 90)]
    with ThreadPoolExecutor(4) as pool:
        write("frozen.csv", [r for group in pool.map(evaluate, jobs) for r in group])
