"""End-to-end smoke tests using the built native bridge."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import relief_photo


class PhotoCLI(unittest.TestCase):
    def test_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "flat.png"
            Image.new("RGB", (512, 384), "gray").save(src)
            dest = Path(tmp) / "maps"
            with (
                patch.object(
                    sys,
                    "argv",
                    ["relief_photo.py", str(src), str(dest), "--mode", "joint"],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                relief_photo.main()
            for name in ("joint", "protected", "surface", "single", "bounded", "owned"):
                with Image.open(dest / f"{name}_spectral.png") as im:
                    self.assertEqual(im.size, (512, 384))
                    self.assertEqual(im.mode, "RGB")
                self.assertTrue((dest / f"{name}.png").is_file())

            for key in ("bounded", "owned"):
                with (
                    Image.open(dest / f"{key}.png") as mono,
                    Image.open(dest / f"{key}_luma.png") as color,
                ):
                    self.assertEqual(color.mode, "RGB")
                    self.assertLessEqual(
                        abs(
                            np.asarray(color) @ [0.299, 0.587, 0.114] - np.asarray(mono)
                        ).max(),
                        0.5,
                    )

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rgb = Image.fromarray(
                np.random.default_rng(1).integers(0, 256, (96, 128, 3), dtype=np.uint8)
            )
            for mode, geometry, ext, files in [
                (
                    "natural",
                    "scene",
                    "png",
                    ["depth", "normals", "confidence", "spectral_preview"],
                ),
                (
                    "scene",
                    "scene",
                    "jpg",
                    ["depth", "spectral_preview", "region_prior"],
                ),
                ("portrait", "scene", "png", ["depth", "subject", "spectral_preview"]),
                (
                    "fusion",
                    "scene",
                    "jpg",
                    [
                        "split",
                        "split_spectral",
                        "matched",
                        "matched_spectral",
                        "support",
                        "geometry",
                    ],
                ),
                ("fusion", "portrait", "png", ["matched", "matched_spectral"]),
            ]:
                src = root / ("source." + ext)
                rgb.save(src)
                dest = root / (mode + geometry)
                argv = [
                    "relief_photo.py",
                    str(src),
                    str(dest),
                    "--mode",
                    mode,
                    "--max-side",
                    "80",
                    "--geometry",
                    geometry,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    relief_photo.main()
                    for file in files:
                        with Image.open(dest / (file + ".png")) as im:
                            self.assertEqual(im.size, (80, 60))
                            self.assertEqual(
                                im.mode,
                                "RGB"
                                if "spectral" in file or file == "normals"
                                else "L",
                            )
                    with (
                        self.assertRaises(SystemExit),
                        contextlib.redirect_stderr(io.StringIO()),
                    ):
                        relief_photo.main()
