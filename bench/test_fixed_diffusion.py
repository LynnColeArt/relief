import json
import unittest
from pathlib import Path

import numpy as np
from diffusion_score import score
from fixed_diffusion import CONTROLS, SEEDS, graph


class TestDiffusion(unittest.TestCase):
    def test_paired_noise(self):
        for seed in SEEDS:
            workflow = graph("Aloe", seed, CONTROLS)
            samplers = [
                n["inputs"] for n in workflow.values() if n["class_type"] == "KSampler"
            ]
            self.assertEqual(len(samplers), len(CONTROLS))
            for s in samplers:
                self.assertEqual(s["seed"], seed)
                self.assertEqual(s["latent_image"], ["12", 0])
                self.assertEqual(s["denoise"], 1)

    def test_saved_pair(self):
        workflow = graph("Aloe", SEEDS[0], ["split", "spectrum"])
        path = Path(__file__).resolve().parents[1] / "comfy/experimental.json"
        ui = json.loads(path.read_text())
        nodes = {str(node["id"]): node for node in ui["nodes"]}
        self.assertEqual(set(nodes), set(workflow) - {"5", "7"})
        for key, node in nodes.items():
            expected = workflow[key]
            self.assertEqual(node["type"], expected["class_type"])
            for port in node["inputs"]:
                if port["link"]:
                    _, src, slot, dst, idx, _ = ui["links"][port["link"] - 1]
                    self.assertEqual((dst, node["inputs"][idx]), (int(key), port))
                    self.assertEqual([str(src), slot], expected["inputs"][port["name"]])
            if node["type"] == "KSampler":
                self.assertEqual(
                    node["widgets_values"],
                    [SEEDS[0], "fixed", 20, 7, "euler", "normal", 1],
                )

    def test_alignment(self):
        a = np.random.default_rng(42).random((128, 128), dtype=np.float32)
        for value in score(a, a).values():
            self.assertAlmostEqual(value, 1.0, places=5)
        self.assertLess(score(a, np.roll(a, 32, axis=1))["fine"], 0.5)
