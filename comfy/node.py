"""Single-exposure shape from shading for ComfyUI."""

import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np
import torch


def _load_solver():
    name = {"win32": "relief_comfy.dll", "darwin": "librelief_comfy.dylib"}.get(
        sys.platform, "librelief_comfy.so"
    )
    solve = ct.CDLL(str(Path(__file__).with_name(name))).relief_solve
    plane = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    output = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    solve.argtypes = [
        ct.c_size_t, ct.c_size_t, plane, plane, ct.c_size_t, ct.c_double,
        plane, output, output,
    ]
    solve.restype = ct.c_char_p
    return solve


_solve = _load_solver()


class ReliefFromShading:
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("depth", "normals", "absolute_error", "status")
    DESCRIPTION = (
        "Fit a diffuse surface under one directional light. White is near. "
        "Azimuth rotates clockwise from right. Tilt is measured from the camera."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "encoding": (["sRGB", "linear"],),
            "azimuth": ("FLOAT", {"default": -135.0, "min": -180.0, "max": 180.0}),
            "tilt": ("FLOAT", {"default": 55.0, "min": 1.0, "max": 89.0}),
            "smoothing": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.001}),
            "steps": ("INT", {"default": 12, "min": 1, "max": 200}),
            "max_side": ("INT", {"default": 256, "min": 16, "max": 2048}),
        }}

    def reconstruct(self, image, encoding, azimuth, tilt, smoothing, steps, max_side):
        if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[1:3]) < 2:
            raise ValueError("Relief requires RGB images at least 2 × 2")
        a, t = map(math.radians, (azimuth, tilt))
        light = np.array([math.cos(a) * math.sin(t), math.sin(a) * math.sin(t), -math.cos(t)])
        batch, h, w, _ = image.shape
        scale = min(1.0, max_side / max(h, w))
        h, w = max(2, round(h * scale)), max(2, round(w * scale))
        depth = np.empty((batch, h, w), dtype=np.float32)
        normals = np.empty((batch, h, w, 3), dtype=np.float32)
        error = np.empty_like(depth)
        z = np.empty((h, w), dtype=np.float64)
        statuses = []
        for i, frame in enumerate(image):
            rgb = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
            if not np.isfinite(rgb).all():
                raise ValueError("Relief requires finite RGB values")
            rgb = rgb.clip(0, 1)
            if encoding == "sRGB":
                rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            if scale < 1:
                luminance = torch.nn.functional.interpolate(
                    torch.from_numpy(luminance)[None, None], (h, w), mode="area"
                )[0, 0].numpy()
            intensity = np.ascontiguousarray(luminance, dtype=np.float64)
            status = _solve(w, h, intensity, light, steps, smoothing, z, normals[i], error[i]).decode()
            if status not in ("converged", "iteration_limit", "stalled"):
                raise RuntimeError(f"Relief frame {i}: {status}")
            statuses.append(status)
            span = np.ptp(z)
            depth[i] = (z.max() - z) / span if span > 1e-8 else 0.5

        def gray(values):
            return torch.from_numpy(values).unsqueeze(-1).expand(-1, -1, -1, 3)

        return gray(depth), torch.from_numpy(normals), gray(error), ", ".join(statuses)


NODE_CLASS_MAPPINGS = {"ReliefFromShading": ReliefFromShading}
NODE_DISPLAY_NAME_MAPPINGS = {"ReliefFromShading": "Relief • Shape from Shading"}
