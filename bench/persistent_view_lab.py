"""G22 and G23. Same views for memory comparison, same budget for policies."""

import argparse
from pathlib import Path

import numpy as np
from active_lab import CENTER, patches
from active_view import decide, directions, sensitivity, templates
from alias_lab import patterns
from identity_score import write
from persistent_views import Evidence, plan
from travel_lab import sample


def run(root, out):
    depths = np.arange(0.5, 8.5, 0.5)
    cost = np.repeat(np.arange(1, 5), 8)
    records = []
    for name, ref in [*patterns(), *patches(root)]:
        models = [
            row
            for step in range(1, 5)
            for row in templates(ref, CENTER, directions(), step * depths)
        ]
        power = sensitivity(models)
        for d in [0, 0.5, 1, 2, 4, 6, 8]:
            for seed in (1001, 1002, 1003):
                cache = {}

                def get(index, ref=ref, d=d, seed=seed, models=models, cache=cache):
                    if index not in cache:
                        cache[index] = sample(ref, d, seed, models, index)
                    return cache[index]

                history = Evidence(len(depths))
                fixed = [0, 2, 13]
                for i in fixed:
                    history.add(i, get(i))
                for label, state in [
                    ("last", decide([get(fixed[-1])])[0]),
                    ("memory", history.state()),
                ]:
                    records.append(
                        {
                            "scene": name,
                            "shift": d,
                            "seed": seed,
                            "policy": label,
                            "state": state,
                            "cost": 4,
                            "views": 3,
                            "remaining": ""
                            if label == "last"
                            else history.possible.sum(),
                            "actions": "0 2 13",
                        }
                    )
                for policy in ("fixed", "gain", "priced"):
                    evidence = Evidence(len(depths))
                    remaining = 6
                    available = np.ones(len(cost), bool)
                    used = []
                    for k in range(3):
                        index = (
                            [0, 10, 21][k]
                            if policy == "fixed"
                            else plan(
                                power,
                                evidence,
                                cost,
                                available & (cost <= remaining),
                                policy,
                            )
                        )
                        if index is None:
                            break
                        remaining -= cost[index]
                        used.append(index)
                        available[index] = False
                        evidence.add(index, get(index))
                        if evidence.state() != "unknown":
                            break
                    records.append(
                        {
                            "scene": name,
                            "shift": d,
                            "seed": seed,
                            "policy": policy,
                            "state": evidence.state(),
                            "cost": 6 - remaining,
                            "views": len(used),
                            "remaining": evidence.possible.sum(),
                            "actions": " ".join(map(str, used)),
                        }
                    )
    write(out / "memory.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.root, a.out)
