"""Replay fixed-noise ControlNet ablations in an isolated ComfyUI instance."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import cv2 as cv
import numpy as np

PROMPTS = {
    "Aloe": "a single green aloe plant in a terracotta pot on a table, patterned wallpaper behind it, indoor still life photograph",
    "Flowerpots": "many stacked upside down terracotta flower pots, warm burnt orange unglazed clay, close up photograph",
    "Rocks2": "a pile of rough layered slate rocks, gray and brown stones, close up still life photograph",
    "Cloth3": "close up photograph of draped bright turquoise blue fabric with ornate paisley motifs, soft folds",
}
SEEDS = (1701, 6019, 23887)
CONTROLS = {
    "text": None,
    "natural": ["5", 0],
    "geometry": ["6", 4],
    "split": ["6", 0],
    "spectrum": ["6", 1],
    "matched": ["6", 2],
    "matched_rgb": ["6", 3],
    "scene": ["7", 0],
    "scene_rgb": ["7", 1],
}
CHECKPOINT = "v1-5-pruned-emaonly.safetensors"
CONTROL = "control_v11f1p_sd15_depth_fp16.safetensors"


def prepare(folder, out):
    from physical_fusion import read, stereo
    from scale_fusion import center, display

    for scene in PROMPTS:
        with ZipFile(folder / (scene + ".zip")) as z:
            left = [read(z, scene, 1, i) for i in (1, 2, 3)]
            ds = np.stack(
                [
                    stereo(
                        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                        cv.cvtColor(read(z, scene, 5, i), cv.COLOR_BGR2GRAY),
                    )
                    for i, im in enumerate(left, 1)
                ]
            )[:, :, 96:]
        prior = np.median(ds, axis=0)
        prior = cv.medianBlur(
            cv.inpaint(prior, (prior < 0).astype("uint8"), 3, cv.INPAINT_NS), 5
        )
        support = cv.GaussianBlur(
            ((ds.min(0) >= 0) & (np.ptp(ds, axis=0) < 2)).astype("f"), (0, 0), 6
        )
        # All branches receive the same registered framing.
        for label, a in [
            ("source", left[0][:, 96:]),
            ("prior", display(center(prior))),
            ("weight", np.uint8(255 * support)),
        ]:
            if not cv.imwrite(
                str(out / f"{scene}-{label}.png"),
                cv.resize(a, (448, 512), interpolation=cv.INTER_CUBIC),
            ):
                raise OSError(label)


def graph(scene, seed, arms):
    workflow = {}

    def add(idx, kind, **inputs):
        workflow[str(idx)] = {"class_type": kind, "inputs": inputs}

    for i, suffix in enumerate(["source", "prior", "weight"], 1):
        add(i, "LoadImage", image=f"{scene}-{suffix}.png")
    add(4, "ImageToMask", image=["3", 0], channel="red")
    add(
        5,
        "ReliefNatural",
        image=["1", 0],
        encoding="sRGB",
        lighting="auto",
        azimuth=-135.0,
        convexity=0.65,
        radius=16,
        max_side=512,
    )
    for idx, options in [(6, {"depth": ["2", 0], "support": ["4", 0]}), (7, {})]:
        add(
            idx,
            "ReliefExperimentalFusion",
            image=["1", 0],
            lighting="guided",
            span=32.0,
            detail=1.0,
            **options,
        )
    return sample_graph(workflow, scene, seed, arms, CONTROLS, PROMPTS[scene], 448, 512)


def sample_graph(workflow, scene, seed, arms, controls, prompt, width, height):
    """Attach paired samplers to either computed or pre-rendered control maps."""

    def add(idx, kind, **inputs):
        workflow[str(idx)] = {"class_type": kind, "inputs": inputs}

    add(8, "CheckpointLoaderSimple", ckpt_name=CHECKPOINT)
    add(9, "ControlNetLoader", control_net_name=CONTROL)
    add(
        10,
        "CLIPTextEncode",
        clip=["8", 1],
        text=prompt + ", natural lighting, intricate surface details, sharp focus",
    )
    add(
        11,
        "CLIPTextEncode",
        clip=["8", 1],
        text="text, watermark, illustration, cartoon, blurry, low quality",
    )
    add(12, "EmptyLatentImage", width=width, height=height, batch_size=1)
    for arm in arms:
        i = 20 + 5 * list(controls).index(arm)
        pos, neg = ["10", 0], ["11", 0]
        if controls[arm]:
            add(
                i,
                "ControlNetApplyAdvanced",
                positive=pos,
                negative=neg,
                control_net=["9", 0],
                image=controls[arm],
                strength=1.0,
                start_percent=0.0,
                end_percent=1.0,
            )
            pos, neg = [str(i), 0], [str(i), 1]
            add(
                i + 4,
                "SaveImage",
                images=controls[arm],
                filename_prefix=f"relief_evaluation/{scene}-{arm}-map",
            )
        add(
            i + 1,
            "KSampler",
            model=["8", 0],
            positive=pos,
            negative=neg,
            latent_image=["12", 0],
            seed=seed,
            steps=20,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            denoise=1.0,
        )
        add(i + 2, "VAEDecode", samples=[str(i + 1), 0], vae=["8", 2])
        add(
            i + 3,
            "SaveImage",
            images=[str(i + 2), 0],
            filename_prefix=f"relief_evaluation/{scene}-{arm}-{seed}",
        )
    return workflow


def execute(server, workflow, out):
    try:
        req = Request(
            server + "/prompt",
            data=json.dumps({"prompt": workflow}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=30) as response:
            pid = json.load(response)["prompt_id"]
    except HTTPError as e:
        raise RuntimeError(e.read().decode()[:1800]) from e
    print("Submitted", pid, flush=True)
    while True:
        time.sleep(1)
        with urlopen(server + "/history/" + pid, timeout=30) as response:
            record = json.load(response).get(pid)
        if record:
            break
    (out / (pid + ".json")).write_text(json.dumps(record))
    if record["status"]["status_str"] != "success":
        raise RuntimeError(str(record["status"]["messages"])[-2000:])
    for key, node in workflow.items():
        if node["class_type"] == "SaveImage":
            im = record["outputs"][key]["images"][0]
            name = Path(node["inputs"]["filename_prefix"]).name + ".png"
            with urlopen(
                server
                + "/view?filename="
                + im["filename"]
                + "&subfolder="
                + im["subfolder"]
                + "&type=output",
                timeout=30,
            ) as response:
                (out / name).write_bytes(response.read())
    print("Complete", pid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--server")
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.data:
        prepare(args.data, args.out)
    for scene in PROMPTS:
        for seed in SEEDS:
            workflow = graph(scene, seed, CONTROLS)
            (args.out / f"{scene}-{seed}.json").write_text(
                json.dumps(workflow, indent=2)
            )
            if args.server:
                arms = [
                    a
                    for a in CONTROLS
                    if not (args.out / f"{scene}-{a}-{seed}.png").exists()
                ]
                if arms:
                    execute(args.server, graph(scene, seed, arms), args.out)
                if args.pilot:
                    break
        if args.pilot:
            break
