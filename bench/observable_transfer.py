"""G69. Spatial fidelity, same-band response and controls saved by the sampler."""

import argparse
import json
from pathlib import Path

import numpy as np
from diffusion_score import score
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from identity_score import write
from observable import ARMS, BANDS, inputs, octaves
from observable_fusion import ARMS as FUSED
from observable_random import ARMS as RANDOM
from observable_random import PAIRED
from observable_score import audit, luma, projection
from ownership_votes import LUMA


def verify(run):
    arms = (*ARMS, *(a + "color" for a in ARMS), *FUSED, *RANDOM, *PAIRED)
    audit(run, arms)
    expected = set()
    for scene in SCENES:
        for arm in arms:
            seeds = (
                SEEDS
                if arm in (*FUSED, "base", "basecolor")
                else SEEDS[-1:]
                if arm in (*RANDOM, *PAIRED)
                else SEEDS[:2]
            )
            expected.update(f"{scene}-{arm}-{seed}" for seed in seeds)
    saved = set()
    for f in run.glob("*.json"):
        graph = json.loads(f.read_text())["prompt"][2]
        for node in graph.values():
            if node["class_type"] != "SaveImage":
                continue
            key = Path(node["inputs"]["filename_prefix"]).name
            if key.endswith("-map"):
                continue
            decode = graph[node["inputs"]["images"][0]]
            sampler = graph[decode["inputs"]["samples"][0]]["inputs"]
            net = graph[sampler["positive"][0]]["inputs"]
            path = graph[net["image"][0]]["inputs"]["image"]
            if (
                key != f"{Path(path).stem}-{sampler['seed']}"
                or not (run / (key + ".png")).exists()
            ):
                raise ValueError(key)
            saved.add(key)
    if saved != expected:
        raise ValueError(saved ^ expected)
    print("Audited", len(saved), "generations")


def evaluate(root):
    run = root / "g66/run"
    verify(run)
    metrics, rows = [], []
    for scene in SCENES:
        source = inputs(root, scene)[0] @ LUMA
        for enc in ("", "color"):
            baseline = luma(run / f"{scene}-base{enc}.png")
            for seed in SEEDS:
                ref = luma(run / f"{scene}-base{enc}-{seed}.png")
                for arm in ("base", "uniform", "adaptive"):
                    key = f"{scene}-{arm}{enc}"
                    v = luma(run / f"{key}-{seed}.png")
                    tag = {
                        "scene": scene,
                        "seed": seed,
                        "encoding": enc or "mono",
                        "arm": arm,
                    }
                    metrics.append(dict(**tag, **score(source, v)))
                    if arm == "base":
                        continue
                    detail = octaves(luma(run / (key + ".png")) - baseline)
                    response = octaves(v - ref)
                    for k in BANDS:
                        stats = projection(detail[k], response[k])
                        rows.append(
                            dict(
                                **tag,
                                band=k,
                                input_rms=detail[k].std(),
                                response_rms=response[k].std(),
                                locked=response[k].std()
                                * np.sqrt(max(0, stats["aligned"] - stats["placebo"])),
                                **stats,
                            )
                        )
    write(run.parent / "stats/fidelity.csv", metrics)
    write(run.parent / "stats/response.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    evaluate(p.parse_args().root)
