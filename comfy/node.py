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
    lib = ct.CDLL(str(Path(__file__).with_name(name)))
    solve = lib.relief_solve
    plane = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    output = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    solve.argtypes = [
        ct.c_size_t, ct.c_size_t, plane, plane, ct.c_size_t, ct.c_double,
        plane, output, output,
    ]
    solve.restype = ct.c_char_p
    natural = lib.relief_natural
    natural.argtypes = [
        ct.c_size_t, ct.c_size_t, output, ct.c_uint8, ct.c_float, ct.c_float,
        ct.c_size_t, output, output, output,
    ]
    natural.restype = ct.c_char_p
    portrait = lib.relief_portrait
    portrait.argtypes = [
        ct.c_size_t, ct.c_size_t, output, ct.c_void_p, ct.c_float, ct.c_float,
        output, output, output, output,
    ]
    portrait.restype = ct.c_char_p
    spectral = lib.relief_spectral
    spectral.argtypes = [
        ct.c_size_t, output, np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    ]
    spectral.restype = None
    return solve, natural, portrait, spectral


_solve, _natural, _portrait, _spectral = _load_solver()


def _linear_rgb(frame, encoding):
    rgb = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(rgb).all():
        raise ValueError("Relief requires finite RGB values")
    rgb = rgb.clip(0, 1)
    if encoding == "sRGB":
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return rgb


def _gray(values):
    return torch.from_numpy(values).unsqueeze(-1).expand(-1, -1, -1, 3)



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
            "smoothing": ("FLOAT", {"default": 0.001, "min": 0.000001, "max": 1.0, "step": 0.001}),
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
            rgb = _linear_rgb(frame, encoding)
            luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            if scale < 1:
                luminance = torch.nn.functional.interpolate(
                    torch.from_numpy(luminance)[None, None], (h, w), mode="area"
                )[0, 0].numpy()
            intensity = np.ascontiguousarray(luminance, dtype=np.float64)
            status = _solve(w, h, intensity, light, steps, max(smoothing, 1e-6), z, normals[i], error[i]).decode()
            if status not in ("converged", "iteration_limit", "stalled"):
                raise RuntimeError(f"Relief frame {i}: {status}")
            statuses.append(status)
            span = np.ptp(z)
            depth[i] = (z.max() - z) / span if span > 1e-8 else 0.5

        return _gray(depth), torch.from_numpy(normals), _gray(error), ", ".join(statuses)


class ReliefNatural:
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("depth", "normals", "confidence", "status")
    DESCRIPTION = (
        "Local bas-relief for photographs and artwork. White is raised. "
        "Auto assumes light from above. Try auto flipped for inverted relief. Confidence shows directional "
        "support, not accuracy. Convexity adds a bright-is-raised prior."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "encoding": (["sRGB", "linear"],),
            "lighting": (["auto", "auto flipped", "manual"],),
            "azimuth": ("FLOAT", {"default": -135.0, "min": -180.0, "max": 180.0}),
            "convexity": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
            "radius": ("INT", {"default": 16, "min": 1, "max": 256}),
            "max_side": ("INT", {"default": 512, "min": 16, "max": 2048}),
        }}

    def reconstruct(self, image, encoding, lighting, azimuth, convexity, radius, max_side):
        if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[1:3]) < 2:
            raise ValueError("Relief requires RGB images at least 2 × 2")
        batch, h, w, _ = image.shape
        scale = min(1.0, max_side / max(h, w))
        h, w = max(2, round(h * scale)), max(2, round(w * scale))
        depth = np.empty((batch, h, w), dtype=np.float32)
        confidence = np.empty_like(depth)
        normals = np.empty((batch, h, w, 3), dtype=np.float32)
        stats = np.empty(3, dtype=np.float32)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _linear_rgb(frame, encoding)
            if scale < 1:
                rgb = torch.nn.functional.interpolate(
                    torch.from_numpy(rgb).permute(2, 0, 1)[None], (h, w), mode="area"
                )[0].permute(1, 2, 0).numpy()
            z = depth[i]
            status = _natural(
                w, h, np.ascontiguousarray(rgb), {"manual": 0, "auto": 1, "auto flipped": 2}[lighting], math.radians(azimuth),
                convexity, radius, z, confidence[i], stats,
            ).decode()
            if status != "ok":
                raise RuntimeError(f"Relief frame {i}: {status}")
            dy, dx = np.gradient(z)
            normal = normals[i]
            normal[..., 0], normal[..., 1], normal[..., 2] = -dx, dy, 1
            normal /= np.sqrt(1 + dx * dx + dy * dy)[..., None]
            normal *= 0.5
            normal += 0.5
            # Robust symmetric display around the zero-relief plane.
            limit = max(float(np.quantile(np.abs(z), 0.995)), 0.05)
            np.clip(0.5 + z * (0.5 / limit), 0, 1, out=z)
            statuses.append(
                f"{lighting} azimuth {math.degrees(stats[0]):.1f}°, "
                f"mean Y {stats[1]:.4f}, anisotropy {stats[2]:.3f}"
            )
        return _gray(depth), torch.from_numpy(normals), _gray(confidence), ", ".join(statuses)


class ReliefPortrait:
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("depth", "spectral_preview", "subject", "status")
    DESCRIPTION = (
        "Relative portrait depth on smooth backdrops. Upper sides should be background. "
        "Connect a white-subject mask for complex scenes. Depth is white near."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "encoding": (["sRGB", "linear"],),
                "contrast": ("FLOAT", {"default": 0.09, "min": 0.001, "max": 1.0, "step": 0.005}),
                "detail": ("FLOAT", {"default": 0.045, "min": 0.0, "max": 0.25, "step": 0.005}),
                "max_side": ("INT", {"default": 512, "min": 16, "max": 2048}),
            },
            "optional": {"subject_mask": ("MASK",)},
        }

    def reconstruct(self, image, encoding, contrast, detail, max_side, subject_mask=None):
        if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[1:3]) < 2:
            raise ValueError("Relief requires RGB images at least 2 × 2")
        batch, h, w, _ = image.shape
        scale = min(1.0, max_side / max(h, w))
        h, w = max(2, round(h * scale)), max(2, round(w * scale))
        if subject_mask is not None:
            if subject_mask.ndim != 3 or subject_mask.shape[0] not in (1, batch):
                raise ValueError("Supply one subject mask or one per image")
            masks = torch.nn.functional.interpolate(
                subject_mask.detach().to(device="cpu", dtype=torch.float32)[:, None],
                (h, w), mode="area",
            )[:, 0].contiguous().numpy()
        depth = np.empty((batch, h, w), dtype=np.float32)
        subject = np.empty_like(depth)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        relief, support = np.empty((2, h, w), dtype=np.float32)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _linear_rgb(frame, encoding)
            if scale < 1:
                rgb = torch.nn.functional.interpolate(
                    torch.from_numpy(rgb).permute(2, 0, 1)[None], (h, w), mode="area"
                )[0].permute(1, 2, 0).numpy()
            mask = None if subject_mask is None else masks[i % len(masks)].ctypes.data
            status = _portrait(
                w, h, np.ascontiguousarray(rgb), mask, contrast, detail,
                depth[i], subject[i], relief, support,
            ).decode()
            if status not in ("estimated", "supplied_mask", "no_boundary", "uncertain_boundary"):
                raise RuntimeError(f"Relief frame {i}: {status}")
            _spectral(w*h, depth[i], preview[i])
            statuses.append(f"{status} ({subject[i].mean():.1%} subject)")
        return (
            _gray(1 - depth), torch.from_numpy(preview).float() / 255,
            torch.from_numpy(subject), ", ".join(statuses),
        )


NODE_CLASS_MAPPINGS = {
    "ReliefFromShading": ReliefFromShading,
    "ReliefNatural": ReliefNatural,
    "ReliefPortrait": ReliefPortrait,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ReliefFromShading": "Relief • Shape from Shading",
    "ReliefNatural": "Relief • Natural Image",
    "ReliefPortrait": "Relief • Portrait Depth",
}
