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
    material = lib.relief_material
    material.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output, ct.c_uint8, ct.c_uint8,
        output, output, output,
    ]
    material.restype = ct.c_char_p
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
    scene = lib.relief_scene
    scene.argtypes = [
        ct.c_size_t, ct.c_size_t, output, ct.c_float, ct.c_float,
        np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS"),
        output, output, np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"),
    ]
    scene.restype = ct.c_char_p
    facade = lib.relief_refine_facade
    facade.argtypes = [ct.c_size_t, ct.c_size_t, output, output, output, output]
    facade.restype = ct.c_char_p
    architecture = lib.relief_architecture
    architecture.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output, output, ct.c_float, output,
    ]
    architecture.restype = ct.c_char_p
    ownership = lib.relief_structural_ownership
    ownership.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output, ct.c_float, ct.c_float, ct.c_float, ct.c_uint8,
        ct.c_float, ct.c_uint8, ct.c_float, ct.c_float, ct.c_float, ct.c_uint8, ct.c_uint8, ct.c_uint8,
        np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        output, np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"), output,
        np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"),
    ]
    ownership.restype = ct.c_char_p
    correspondence = lib.relief_correspondence
    correspondence.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output,
        np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS"),
        output, ct.c_uint8, output, np.ctypeslib.ndpointer(dtype=np.uintp, flags="C_CONTIGUOUS"),
    ]
    correspondence.restype = ct.c_char_p
    multiscale = lib.relief_bands
    multiscale.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output, output, ct.c_uint8,
        ct.c_uint8, ct.c_float, ct.c_float, ct.c_uint8, output, output,
    ]
    multiscale.restype = ct.c_char_p
    pose = lib.relief_pose
    pose.argtypes = [
        ct.c_size_t, ct.c_size_t, output, output, output, output,
        ct.c_size_t, output, output, output,
    ]
    pose.restype = ct.c_char_p
    return pose, multiscale, solve, natural, portrait, spectral, scene, facade, architecture, ownership, correspondence, material


_pose, _multiscale, _solve, _natural, _portrait, _spectral, _scene, _facade, _architecture, _ownership, _correspondence, _material = _load_solver()


def _linear_rgb(frame, encoding):
    rgb = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.isfinite(rgb).all():
        raise ValueError("Relief requires finite RGB values")
    rgb = rgb.clip(0, 1)
    if encoding == "sRGB":
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return rgb


def _resized_rgb(frame, encoding, h, w):
    rgb = _linear_rgb(frame, encoding)
    if rgb.shape[:2] != (h, w):
        rgb = torch.nn.functional.interpolate(
            torch.from_numpy(rgb).permute(2, 0, 1)[None], (h, w), mode="area"
        )[0].permute(1, 2, 0).numpy()
    return np.ascontiguousarray(rgb)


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
            rgb = _resized_rgb(frame, encoding, h, w)
            z = depth[i]
            status = _natural(
                w, h, rgb, {"manual": 0, "auto": 1, "auto flipped": 2}[lighting], math.radians(azimuth),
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
        return self._portrait_pass(image, encoding, contrast, detail, max_side, subject_mask, None)

    def _portrait_pass(self, image, encoding, contrast, detail, max_side, subject_mask, preparation):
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
        if preparation is not None:
            clean = np.empty((batch, h, w, 3), dtype=np.float32)
            revised = np.empty((h, w), dtype=np.float32)
            stats = np.empty(4, dtype=np.float32)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            mask = None if subject_mask is None else masks[i % len(masks)].ctypes.data
            status = _portrait(
                w, h, rgb, mask, contrast, detail,
                depth[i], subject[i], relief, support,
            ).decode()
            if status not in ("estimated", "supplied_mask", "no_boundary", "uncertain_boundary"):
                raise RuntimeError(f"Relief frame {i}: {status}")
            if preparation is not None:
                repair, remove = preparation
                result = _material(
                    w, h, rgb, subject[i], repair and mask is None, remove,
                    clean[i], revised, stats,
                ).decode()
                if result != "ok":
                    raise RuntimeError(f"Relief frame {i}: {result}")
                result = _portrait(
                    w, h, clean[i], revised.ctypes.data, contrast, detail,
                    depth[i], subject[i], relief, support,
                ).decode()
                if result != "supplied_mask":
                    raise RuntimeError(f"Relief frame {i}: {result}")
                status += f", added {int(stats[0])} pixels, pattern amplitude {stats[3]:.4f}"
            _spectral(w*h, depth[i], preview[i])
            statuses.append(f"{status} ({subject[i].mean():.1%} subject)")
        outputs = (
            _gray(1 - depth), torch.from_numpy(preview).float() / 255,
            torch.from_numpy(subject), ", ".join(statuses),
        )
        return outputs if preparation is None else (*outputs, torch.from_numpy(clean))


class ReliefMaterialPortrait(ReliefPortrait):
    RETURN_TYPES = ReliefPortrait.RETURN_TYPES + ("IMAGE",)
    RETURN_NAMES = ReliefPortrait.RETURN_NAMES + ("linear_image",)
    DESCRIPTION = (
        "Experimental flat-backdrop mask repair and periodic reflectance suppression. "
        "Feed linear_image to Ownership and Multiscale with linear encoding. "
        "Disable pattern removal for real repeating relief."
    )

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"].update({
            "repair_mask": ("BOOLEAN", {"default": True}),
            "remove_pattern": ("BOOLEAN", {"default": False}),
        })
        return inputs

    def reconstruct(self, image, encoding, contrast, detail, max_side,
                    repair_mask, remove_pattern, subject_mask=None):
        return self._portrait_pass(
            image, encoding, contrast, detail, max_side, subject_mask,
            (repair_mask, remove_pattern),
        )


class ReliefScene:
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("depth", "spectral_preview", "region_prior", "status")
    DESCRIPTION = (
        "Experimental region ordering. White is near. Set vertical to zero "
        "to isolate contour junctions. Optionally mask one upright facade in white (up to 1024 px)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "encoding": (["sRGB", "linear"],),
            "merge_scale": ("FLOAT", {"default": 400.0, "min": 1.0, "max": 5000.0}),
            "vertical": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05}),
            "max_side": ("INT", {"default": 512, "min": 16, "max": 2048}),
        }, "optional": {"facade_mask": ("MASK",)}}

    def reconstruct(self, image, encoding, merge_scale, vertical, max_side, facade_mask=None):
        if image.ndim != 4 or image.shape[-1] != 3 or min(image.shape[1:3]) < 2:
            raise ValueError("Relief requires RGB images at least 2 × 2")
        batch, h, w, _ = image.shape
        scale = min(1.0, max_side / max(h, w))
        h, w = max(2, round(h * scale)), max(2, round(w * scale))
        depth, prior = np.empty((2, batch, h, w), dtype=np.float32)
        if facade_mask is not None:
            if facade_mask.ndim != 3 or facade_mask.shape[0] not in (1, batch):
                raise ValueError("Supply one facade mask or one per image")
            masks = torch.nn.functional.interpolate(
                facade_mask.detach().to(device="cpu", dtype=torch.float32)[:, None],
                (h, w), mode="area",
            )[:, 0].contiguous().numpy()
        labels = np.empty((h, w), dtype=np.uint32)
        stats = np.empty(3, dtype=np.uintp)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            status = _scene(
                w, h, rgb, merge_scale, vertical,
                labels, depth[i], prior[i], stats,
            ).decode()
            if status != "ok":
                raise RuntimeError(f"Relief frame {i}: {status}")
            summary = f"{stats[0]} regions, {stats[1]} junctions, {stats[2]} conflicts"
            if facade_mask is not None:
                fit = np.empty(4, dtype=np.float32)
                result = _facade(w, h, rgb, masks[i % len(masks)], depth[i], fit).decode()
                if result not in ("estimated", "ambiguous", "parallel", "insufficient"):
                    raise RuntimeError(f"Relief facade {i}: {result}")
                summary += f", facade {result} ({int(fit[3])}/{int(fit[2])} lines, k={fit[0]:.3f})"
            _spectral(w*h, depth[i], preview[i])
            statuses.append(summary)
        return (
            _gray(1-depth), torch.from_numpy(preview).float() / 255,
            _gray(1-prior), " | ".join(statuses),
        )


def _scene_distance(image, depth):
    if image.ndim != 4 or image.shape[-1] != 3 or depth.ndim != 4 or depth.shape[-1] != 3:
        raise ValueError("Expected RGB image and grayscale IMAGE depth")
    batch, h, w, _ = depth.shape
    if image.shape[0] != batch or min(h, w) < 48 or max(h, w) > 1024:
        raise ValueError("Match batches and set Scene Ordering output to 48–1024 pixels per side")
    dh, dw = image.shape[1:3]
    if abs(dh*w - dw*h) > max(dh, dw):
        raise ValueError("Use the same framing for image and depth")
    source = depth.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not np.allclose(source, source[..., :1], atol=1e-5):
        raise ValueError("Connect white-near grayscale depth, not the spectral preview")
    return np.ascontiguousarray(1 - source[..., 0]), source[..., 0]


class ReliefArchitecture:
    CATEGORY = "image/Relief"
    FUNCTION = "refine"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("depth", "spectral_preview", "selection", "status")
    DESCRIPTION = (
        "Find one family of upright planes and add bounded scene and shading detail. "
        "Connect the original image and white-near Scene Ordering depth. "
        "A black selection means no changes."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "depth": ("IMAGE",),
            "encoding": (["sRGB", "linear"],),
            "detail": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.15, "step": 0.005}),
        }}

    def refine(self, image, depth, encoding, detail):
        distance, source = _scene_distance(image, depth)
        batch, h, w = distance.shape
        selection = np.empty_like(distance)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        stats = np.empty(3, dtype=np.float32)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            status = _architecture(w, h, rgb, distance[i], selection[i], detail, stats).decode()
            if status != "ok":
                raise RuntimeError(f"Relief architecture {i}: {status}")
            _spectral(w*h, distance[i], preview[i])
            statuses.append(
                f"{int(stats[2])} windows, k={stats[0]:.3f}, mean weight {stats[1]:.1%}"
                if stats[2] else "unchanged"
            )
        near = np.where(selection > 0, 1 - distance, source)
        return (
            _gray(near), torch.from_numpy(preview).float() / 255,
            torch.from_numpy(selection), " | ".join(statuses),
        )


class ReliefOwnership:
    CORRESPONDENCE = ("off", "local", "shrink", "linked", "gate", "primitive", "repeat", "joint")
    TRANSPORT_STAGES = ("both", "construction", "pruning", "compete")
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("fitted_depth", "owners", "models", "spectral_preview", "status")
    DESCRIPTION = (
        "Experimental surface grouping from RGB and white-near depth. Higher sigma "
        "tolerates larger depth differences. Raise boundary to discourage merges. "
        "Model colors describe the underlying cut. Gate checks distant links, "
        "primitive blends fitted shapes, repeat runs feedback without shapes, "
        "and joint runs feedback with shapes."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "depth": ("IMAGE",),
            "encoding": (["sRGB", "linear"],),
            "merge_scale": ("FLOAT", {"default": 400.0, "min": 1.0, "max": 5000.0}),
            "sigma": ("FLOAT", {"default": 0.10, "min": 0.001, "max": 1.0, "step": 0.005}),
            "boundary": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 100.0, "step": 0.05}),
        }, "optional": {
            "shading": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "lighting": (["auto", "manual"],),
            "azimuth": ("FLOAT", {"default": -135.0, "min": -180.0, "max": 180.0}),
            "slant": ("FLOAT", {"default": 45.0, "min": 0.0, "max": 63.0}),
            "transport": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0}),
            "transport_stage": (list(cls.TRANSPORT_STAGES),),
            "reassign_passes": ("INT", {"default": 0, "min": 0, "max": 16}),
            "correspondence": (list(cls.CORRESPONDENCE),),
        }}

    def reconstruct(self, image, depth, encoding, merge_scale, sigma, boundary,
                    shading=0.0, lighting="auto", azimuth=-135.0, slant=45.0, transport=0.0,
                    transport_stage="both", reassign_passes=0, correspondence="off"):
        distance, _ = _scene_distance(image, depth)
        batch, h, w = distance.shape
        fit = np.empty_like(distance)
        link_mode = self.CORRESPONDENCE.index(correspondence)
        structural = max(0, link_mode - 2)
        counters = np.zeros(11, dtype=np.uintp)
        if link_mode and not structural:
            filtered = np.empty((h, w), dtype=np.float32)
            counts = np.empty(2, dtype=np.uintp)
        ids = np.empty((h, w), dtype=np.uint32)
        kinds = np.empty((h, w), dtype=np.uint8)
        stats = np.empty(6, dtype=np.uintp)
        light = np.empty(2, dtype=np.float32)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        owners, models = np.empty((2, batch, h, w, 3), dtype=np.uint8)
        palette = np.array([[72, 82, 110], [38, 185, 166], [249, 179, 76]], dtype=np.uint8)
        statuses = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            status = _ownership(
                w, h, rgb, distance[i], merge_scale, sigma, boundary, 2,
                shading, int(lighting == "manual"), math.radians(azimuth),
                math.tan(math.radians(slant)), transport,
                self.TRANSPORT_STAGES.index(transport_stage), reassign_passes, structural,
                ids, kinds, fit[i], stats, light, counters,
            ).decode()
            if status != "ok":
                raise RuntimeError(f"Relief frame {i}: {status}")
            mode = ("off", "supplied", "inferred", "ambiguous", "unsupported")[int(light[0])]
            note = f", lighting {mode}" if shading else ""
            if mode in ("supplied", "inferred"):
                note += f" ({math.degrees(light[1]):.1f}°)"
            if structural:
                note += f", {correspondence} ({counters[0] / (w*h):.1%} linked)"
                if correspondence in ("gate", "primitive", "joint"):
                    note += f", {sum(map(int, counters[2:]))} supported shapes"
            elif link_mode:
                status = _correspondence(
                    w, h, rgb, distance[i], ids, fit[i], link_mode - 1, filtered, counts,
                ).decode()
                if status != "ok":
                    raise RuntimeError(f"Relief correspondence frame {i}: {status}")
                fit[i] = filtered
                note += f", {correspondence}"
                if correspondence == "shrink":
                    note += f" ({counts[0] / (w*h):.1%} linked)"
            # A reversible 24-bit permutation gives distinct owner colors.
            color = ((ids + 1) * np.uint32(0x9E3779)) & 0xFFFFFF
            for j in range(3):
                owners[i, ..., j] = (color >> (8*j)) & 255
            models[i] = palette[kinds]
            _spectral(w*h, fit[i], preview[i])
            statuses.append(
                f"{stats[0]} regions to {stats[1]} owners "
                f"({stats[2]} constant, {stats[3]} plane, {stats[4]} quadratic)"
                + note + (", vertical prior fallback" if stats[5] else "")
            )
        return (
            _gray(1-fit), torch.from_numpy(owners).float()/255,
            torch.from_numpy(models).float()/255, torch.from_numpy(preview).float()/255,
            " | ".join(statuses),
        )


class ReliefMultiscale:
    BANDS = ("original", "middle", "separated")
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("depth", "spectral_preview", "status")
    DESCRIPTION = (
        "Refine white-near depth with diffuse shading. Connect Portrait's subject "
        "mask and fitted depth from Surface Ownership. Use on matte subjects."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "depth": ("IMAGE",),
            "subject_mask": ("MASK",),
            "encoding": (["sRGB", "linear"],),
            "levels": ("INT", {"default": 3, "min": 1, "max": 4}),
        }, "optional": {"bands": (list(cls.BANDS),)}}

    def reconstruct(self, image, depth, subject_mask, encoding, levels, bands="original"):
        distance, _ = _scene_distance(image, depth)
        batch, h, w = distance.shape
        if tuple(subject_mask.shape) != (batch, h, w):
            raise ValueError("Match the subject mask to the depth batch and dimensions")
        masks = subject_mask.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        result = np.empty_like(distance)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        stats = np.empty(4, dtype=np.float32)
        notes = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            status = _multiscale(
                w, h, rgb, distance[i], masks[i], levels, 0, 0, 0, self.BANDS.index(bands), result[i], stats,
            ).decode()
            if status != "ok":
                raise RuntimeError(f"Relief frame {i}: {status}")
            x, y, score, used = stats
            notes.append(
                f"light ({x:.2f}, {y:.2f}, 1), r={score:.3f}" if used
                else "insufficient shading evidence, retained input depth"
            )
            _spectral(w*h, result[i], preview[i])
        return _gray(1-result), torch.from_numpy(preview).float()/255, " | ".join(notes)


class ReliefPose:
    CATEGORY = "image/Relief"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("depth", "spectral_preview", "registered_depth", "status")
    DESCRIPTION = (
        "Experimental head pose, diffuse lighting and depth from a private "
        "pose.npy template bank installed beside the node. Matte isolated heads only."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "depth": ("IMAGE",),
            "subject_mask": ("MASK",),
            "encoding": (["sRGB", "linear"],),
        }}

    def reconstruct(self, image, depth, subject_mask, encoding):
        distance, _ = _scene_distance(image, depth)
        batch, h, w = distance.shape
        if tuple(subject_mask.shape) != (batch, h, w):
            raise ValueError("Match the subject mask to the depth batch and dimensions")
        path = Path(__file__).with_name("pose.npy")
        if not path.is_file():
            raise FileNotFoundError("Build pose.npy with bench/pose_bank.py and place beside __init__.py")
        bank = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if bank.ndim != 2 or bank.shape[1] != 3 + 2*128**2 or len(bank) == 0:
            raise ValueError("Expected a nonempty bank of 128×128 pose templates")
        masks = subject_mask.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        result, base = np.empty((2, batch, h, w), dtype=np.float32)
        preview = np.empty((batch, h, w, 3), dtype=np.uint8)
        stats = np.empty(9, dtype=np.float32)
        notes = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, encoding, h, w)
            status = _pose(
                w, h, rgb, distance[i], masks[i], bank, len(bank), base[i], result[i], stats,
            ).decode()
            if status == "unsupported":
                notes.append("Insufficient evidence, retained input depth")
            elif status == "ok":
                yaw, pitch, roll, x, y, overlap, score = stats[:7]
                notes.append(
                    f"Yaw {yaw:g}°, pitch {pitch:g}°, roll {roll:g}°, "
                    f"light ({x:.2f}, {y:.2f}, 1), overlap {overlap:.3f}, r={score:.3f}"
                )
            else:
                raise RuntimeError(f"Relief frame {i}: {status}")
            _spectral(w*h, result[i], preview[i])
        return _gray(1-result), torch.from_numpy(preview).float()/255, _gray(1-base), " | ".join(notes)


def _fusion_low(a):
    from scipy.fft import dctn, idctn

    h, w = a.shape
    f = np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w) / (2 * w))
    weight = 0.5 - 0.5 * np.cos(np.pi * np.clip(2 - 48 * f, 0, 1))
    return idctn(dctn(a, norm="ortho") * weight, norm="ortho")


def _fusion_light(shape, rgb, support):
    from scipy.ndimage import gaussian_filter

    y, x = np.gradient(shape)
    normals = np.stack([-x, -y, np.ones_like(x)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    a = normals[::3, ::3].reshape(-1, 3)
    gray = rgb @ [0.2126, 0.7152, 0.0722]
    b = gaussian_filter(gray, 3)[::3, ::3].ravel()
    prior = support[::3, ::3].ravel()
    weights = prior
    for _ in range(4):
        light = np.linalg.solve(
            a.T @ (weights[:, None] * a) + 0.01 * np.eye(3), a.T @ (weights * b)
        )
        weights = prior / np.hypot(1, (a @ light - b) / 0.04)
    if np.linalg.norm(light[:2]) < 0.01:
        return None
    return math.atan2(light[1], light[0])


def _fusion_maps(natural, geometry, detail):
    n = natural.astype(float) - natural.mean(dtype=float)
    residual = (n - _fusion_low(n)) * detail
    broad = _fusion_low(geometry - geometry.mean())

    def rms(x):
        return np.sqrt(np.mean(x * x))

    target = max(0.05, np.quantile(abs(n), 0.995))
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if np.quantile(abs(residual + mid * broad), 0.995) < target:
            lo = mid
        else:
            hi = mid
    gain = max(hi, 0.25 * min(1.0, rms(n) / max(1e-9, rms(broad))))

    def display(a):
        return np.clip(0.5 + 0.5 * a / max(0.05, np.quantile(abs(a), 0.995)), 0, 1)

    return display(residual + broad), display(residual + gain * broad), gain


class ReliefExperimentalFusion:
    CATEGORY = "image/Relief/experimental"
    FUNCTION = "reconstruct"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = (
        "split",
        "split_spectral",
        "matched",
        "matched_spectral",
        "geometry",
        "support",
        "status",
    )
    DESCRIPTION = (
        "Fuse white-near depth with local Natural relief. Without depth, use Scene Ordering. "
        "Optional support weights lighting only. Spectral outputs are RGB encodings."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "lighting": (["guided", "auto", "auto flipped"],),
                "span": ("FLOAT", {"default": 32.0, "min": 0.1, "max": 256.0}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0}),
            },
            "optional": {"depth": ("IMAGE",), "support": ("MASK",)},
        }

    def reconstruct(
        self, image, lighting="guided", span=32.0, detail=1.0, depth=None, support=None
    ):
        source = "supplied"
        if depth is None:
            depth = ReliefScene().reconstruct(image, "sRGB", 400.0, 0.65, 1024)[0]
            source = "scene"
        _, g = _scene_distance(image, depth)
        if not np.isfinite(g).all() or g.min() < 0 or g.max() > 1:
            raise ValueError("Expected finite normalized depth")
        batch, h, w = g.shape
        if support is None:
            weights = np.ones_like(g)
        else:
            weights = support.detach().cpu().float().numpy()
            if weights.shape != g.shape or not np.isfinite(weights).all():
                raise ValueError("Match support to the depth batch and dimensions")
            weights = weights.clip(0, 1)
        mono = np.empty((2, batch, h, w), np.float32)
        color = np.empty((*mono.shape, 3), np.uint8)
        log = []
        for i, frame in enumerate(image):
            rgb = _resized_rgb(frame, "sRGB", h, w)
            shape = g[i].astype(float) * span
            angle = (
                _fusion_light(shape, rgb, weights[i]) if lighting == "guided" else None
            )
            mode = 0 if angle is not None else (2 if lighting == "auto flipped" else 1)
            z, conf = np.empty((2, h, w), np.float32)
            status = _natural(
                w,
                h,
                rgb,
                mode,
                angle or 0.0,
                0.65,
                16,
                z,
                conf,
                np.empty(3, np.float32),
            )
            if status != b"ok":
                raise RuntimeError(f"Relief frame {i}: {status}")
            mono[0, i], mono[1, i], gain = _fusion_maps(z, shape, detail)
            for j in range(2):
                _spectral(w * h, 1 - mono[j, i], color[j, i])
            direction = (
                f"{math.degrees(angle):.1f} deg"
                if angle is not None
                else ("auto" if mode == 1 else "auto flipped")
            )
            log.append(f"{source}, light {direction}, matched gain {gain:.4f}")
        return (_gray(mono[0]), torch.from_numpy(color[0]).float()/255,
                _gray(mono[1]), torch.from_numpy(color[1]).float()/255,
                _gray(g), torch.from_numpy(weights), " | ".join(log))


NODE_CLASS_MAPPINGS = {
    "ReliefExperimentalFusion": ReliefExperimentalFusion,
    "ReliefPose": ReliefPose,
    "ReliefMultiscale": ReliefMultiscale,
    "ReliefOwnership": ReliefOwnership,
    "ReliefArchitecture": ReliefArchitecture,
    "ReliefScene": ReliefScene,
    "ReliefFromShading": ReliefFromShading,
    "ReliefNatural": ReliefNatural,
    "ReliefPortrait": ReliefPortrait,
    "ReliefMaterialPortrait": ReliefMaterialPortrait,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ReliefExperimentalFusion": "Relief • Experimental Fusion",
    "ReliefPose": "Relief • Head Pose",
    "ReliefMultiscale": "Relief • Multiscale",
    "ReliefOwnership": "Relief • Surface Ownership",
    "ReliefArchitecture": "Relief • Automatic Architecture",
    "ReliefScene": "Relief • Scene Ordering",
    "ReliefFromShading": "Relief • Shape from Shading",
    "ReliefNatural": "Relief • Natural Image",
    "ReliefPortrait": "Relief • Portrait Depth",
    "ReliefMaterialPortrait": "Relief • Material Portrait",
}
