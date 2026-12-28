"""Run after zig build comfy, from the repository root."""

import importlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch


def surface(h, w):
    """Diffuse relief lit from the right at 60 degrees from the camera."""
    y, x = np.mgrid[:h, :w]
    phase = 2 * np.pi * x / 32
    z = 1.8 * np.sin(phase + 1.2 * np.cos(2 * np.pi * y / h)) + 0.35 * np.cos(2 * phase)
    p = np.diff(z, axis=1)
    q = np.diff(z, axis=0)
    p = np.column_stack((p, p[:, -1]))
    q = np.vstack((q, q[-1]))
    length = np.sqrt(1 + p*p + q*q)
    intensity = (0.5 + np.sqrt(0.75) * p) / length
    normals = np.stack((p, -q, np.ones_like(p)), axis=-1) / length[..., None]
    return z, normals, torch.tensor(intensity).float()[None, :, :, None].expand(-1, -1, -1, 3)


class TestRelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zig-out"))
        module = importlib.import_module("ComfyUI-Relief")
        cls.node = module.NODE_CLASS_MAPPINGS["ReliefFromShading"]()
        cls.architecture = module.NODE_CLASS_MAPPINGS["ReliefArchitecture"]()
        cls.ownership = module.NODE_CLASS_MAPPINGS["ReliefOwnership"]()
        cls.module = module
        cls.multi = module.NODE_CLASS_MAPPINGS["ReliefMultiscale"]()
        cls.scene = module.NODE_CLASS_MAPPINGS["ReliefScene"]()
        cls.portrait = module.NODE_CLASS_MAPPINGS["ReliefPortrait"]()
        cls.natural = module.NODE_CLASS_MAPPINGS["ReliefNatural"]()

    def test_fusion_bands(self):
        x = np.pi * (np.arange(96) + .5) / 96
        broad = np.broadcast_to(np.cos(2*x), (63, 96))
        fine = np.cos(12*x)
        np.testing.assert_allclose(self.module._fusion_low(broad + fine), broad, atol=1e-12)
        split, matched, gain = self.module._fusion_maps(broad + fine, broad, 1.)
        np.testing.assert_allclose(split, matched, atol=1e-4)
        self.assertAlmostEqual(gain, 1., places=3)

    def test_fusion_pair(self):
        node = self.module.ReliefExperimentalFusion()
        _, _, image = surface(65, 81)
        image = image.repeat(2, 1, 1, 1)
        depth = image.clone()
        result = node.reconstruct(image, depth=depth, support=torch.zeros(image.shape[:3]))
        self.assertIn("light auto", result[-1])
        torch.testing.assert_close(result[4], depth)
        for mono, color in (result[:2], result[2:4]):
            self.assertEqual(mono.shape, image.shape)
            self.assertTrue(torch.isfinite(mono).all())
            for field, rgb in zip(mono, color):
                preview = np.empty(rgb.shape, np.uint8)
                self.module._spectral(65*81, 1-field[..., 0].numpy(), preview)
                np.testing.assert_array_equal(preview, (rgb.numpy()*255).round())
        with self.assertRaisesRegex(ValueError, "support"):
            node.reconstruct(image, depth=depth, support=torch.ones(1, 65, 81))
        with self.assertRaisesRegex(ValueError, "grayscale"):
            node.reconstruct(image, depth=result[1])
        flat = node.reconstruct(torch.full((1, 64, 64, 3), .5))
        self.assertIn("scene", flat[-1])
        self.assertTrue(torch.isfinite(flat[0]).all())

    def test_pose_bank(self):
        node = self.module.NODE_CLASS_MAPPINGS["ReliefPose"]()
        image = torch.full((2, 48, 48, 3), 0.3)
        mask = torch.ones(image.shape[:3])
        with tempfile.TemporaryDirectory() as directory, patch.object(
            self.module, "__file__", str(Path(directory) / "__init__.py")
        ):
            path = Path(directory) / "pose.npy"
            with self.assertRaises(FileNotFoundError):
                node.reconstruct(image, image, mask, "linear")
            np.save(path, np.zeros((1, 42), np.float32))
            with self.assertRaises(ValueError):
                node.reconstruct(image, image, mask, "linear")
            np.save(path, np.ones((1, 3+2*128**2), np.float32))
            result, preview, base, status = node.reconstruct(image, image, mask, "linear")
            torch.testing.assert_close(result, image)
            torch.testing.assert_close(base, image)
            self.assertEqual(preview.shape, image.shape)
            self.assertEqual(status.count("retained"), 2)

    def test_multiscale(self):
        image = torch.full((2, 48, 64, 3), 0.4)
        mask = torch.ones(image.shape[:3])
        depth = torch.rand(2, 48, 64, 1).expand_as(image)
        output, preview, status = self.multi.reconstruct(image, depth, mask, "linear", 3)
        torch.testing.assert_close(output, depth)
        self.assertEqual(preview.shape, image.shape)
        self.assertEqual(status.count("retained"), 2)
        with self.assertRaises(ValueError):
            self.multi.reconstruct(image, depth, mask[:1], "linear", 3)

    def test_material_workflow(self):
        workflow = json.loads(Path(__file__).with_name("material.json").read_text())
        widgets = {n["type"]: n["widgets_values"] for n in workflow["nodes"]}
        node = self.module.NODE_CLASS_MAPPINGS["ReliefMaterialPortrait"]()
        image = torch.full((1, 128, 128, 3), 0.45)
        depth, _, mask, _, clean = node.reconstruct(image, *widgets["ReliefMaterialPortrait"])
        self.assertTrue(torch.all(clean < image))
        for name in ("ReliefOwnership", "ReliefMultiscale"):
            self.assertEqual(widgets[name][0], "linear")
        fitted = self.ownership.reconstruct(clean, depth, *widgets["ReliefOwnership"])[0]
        output = self.multi.reconstruct(clean, fitted, mask, *widgets["ReliefMultiscale"])[0]
        torch.testing.assert_close(output, fitted)

        y, x = torch.meshgrid(torch.arange(128), torch.arange(128), indexing="ij")
        image = (0.3 * torch.exp(0.26 * torch.sin(2 * torch.pi * (0.07*x - 0.04*y))))
        image = image[None, :, :, None].expand(1, 128, 128, 3)
        supplied = torch.ones(image.shape[:3])
        supplied[:, 40:50, 40:50] = 0
        _, _, mask, _, clean = node.reconstruct(
            image, "linear", 0.09, 0.045, 512, True, True, supplied
        )
        torch.testing.assert_close(mask, supplied)
        self.assertLess(clean.std(), image.std() / 2)
        torch.testing.assert_close(clean[mask == 0], image[mask == 0])

    def test_separated_workflow(self):
        workflow = json.loads(Path(__file__).with_name("bands.json").read_text())
        widgets = {n["type"]: n["widgets_values"] for n in workflow["nodes"]}
        self.assertEqual(widgets["ReliefOwnership"][-4:], [0, "both", 4, "off"])
        image = torch.full((1, 48, 64, 3), 0.25)
        depth, _, mask, _ = self.portrait.reconstruct(image, *widgets["ReliefPortrait"])
        fitted = self.ownership.reconstruct(image, depth, *widgets["ReliefOwnership"])[0]
        output, _, status = self.multi.reconstruct(image, fitted, mask, *widgets["ReliefMultiscale"])
        torch.testing.assert_close(output, fitted)
        self.assertIn("retained", status)

    def test_ownership(self):
        x = torch.linspace(-1, 1, 64)
        image = torch.full((3, 64, 64, 3), 0.3)
        depth = torch.stack((0*x+0.5, 0.5+0.3*x, 0.8-0.4*x*x))
        depth = depth[:, None, :, None].expand_as(image)
        fit, owners, models, _, status = self.ownership.reconstruct(
            image, depth, "linear", 400, 0.1, 0.3
        )
        torch.testing.assert_close(fit, depth, atol=0.001, rtol=0)
        self.assertEqual(status.count("1 regions to 1 owners"), 3)
        self.assertTrue((owners == owners[0,0,0]).all())
        self.assertEqual(torch.unique(models[:,0,0], dim=0).shape[0], 3)
        self.assertRaises(ValueError, self.ownership.reconstruct, image, models, "linear", 400, 0.1, 0.3)

    def test_boundary_transport(self):
        image = torch.zeros(1, 64, 80, 3)
        image[:, :, 40:] = 1
        depth = torch.full_like(image, 0.5)
        args = image, depth, "linear", 400, 0.1, 0.3
        old = self.ownership.reconstruct(*args)
        off = self.ownership.reconstruct(*args, transport=0.0)
        on = self.ownership.reconstruct(*args, transport=1.0)
        torch.testing.assert_close(old[1], off[1])
        self.assertFalse(torch.equal(old[1], on[1]))
        # With two leaves, order cannot change. Only the pruning penalty matters.
        for stage, expected in [("construction", old), ("pruning", on), ("both", on), ("compete", on)]:
            staged = self.ownership.reconstruct(*args, transport=1.0, transport_stage=stage)
            torch.testing.assert_close(staged[1], expected[1])
        self.assertRaisesRegex(RuntimeError, "InvalidParameter",
                               self.ownership.reconstruct, *args, transport=1.1)

    def test_local_reassignment(self):
        image = torch.zeros(1, 64, 80, 3)
        image[:, :, 40:] = 1
        depth = image.clone()
        depth[:, :, 39] = 1
        args = image, depth, "linear", 400, 0.1, 0.3
        base = self.ownership.reconstruct(*args)
        refined = self.ownership.reconstruct(*args, reassign_passes=4)
        self.assertFalse(torch.equal(base[1], refined[1]))
        self.assertTrue(torch.equal(refined[1][:,:,39], refined[1][:,:,40]))
        self.assertRaisesRegex(RuntimeError, "InvalidParameter",
                               self.ownership.reconstruct, *args, reassign_passes=17)

    def test_correspondence_preserves_owners(self):
        image = torch.full((2, 64, 80, 3), 0.5)
        image[:, :, 38:42] = 0.9
        depth = torch.full_like(image, 0.5)
        depth[:, :, 38:42] = 0.9
        args = image, depth, "linear", 400, 0.1, 0.3
        base = self.ownership.reconstruct(*args)
        for mode in ("local", "shrink", "linked", "gate", "primitive", "repeat", "joint"):
            result = self.ownership.reconstruct(*args, correspondence=mode)
            self.assertIn(mode, result[-1])
            self.assertTrue(torch.isfinite(result[0]).all())
            torch.testing.assert_close(result[1], base[1])
            torch.testing.assert_close(result[2], base[2])

    def test_joint_ownership(self):
        y, x = np.mgrid[-1:1:128j, -1:1:128j]
        # Render a convex quadratic directly with the full diffuse law.
        z = 0.12*(x*x + y*y)
        truth = 0.5 - z + z.mean()
        p, q = 0.24*x, 0.24*y
        value = 0.6*(1-(p+q)/np.sqrt(2))/np.sqrt(2*(1+p*p+q*q))
        image = torch.tensor(value).float()[None, :, :, None].expand(-1,-1,-1,3)
        args = image, torch.full_like(image, 0.5), "linear", 400, 0.1, 0.3
        baseline = self.ownership.reconstruct(*args)
        auto = self.ownership.reconstruct(*args, 0.25)
        self.assertIn("ambiguous", auto[-1])
        torch.testing.assert_close(auto[0], baseline[0])
        manual = self.ownership.reconstruct(*args, 0.25, "manual", -135, 45)
        self.assertIn("supplied", manual[-1])
        self.assertLess(np.mean(abs(manual[0][0,:,:,0].numpy()-truth)), np.mean(abs(0.5-truth)))

    def test_scene(self):
        image = torch.zeros(2, 64, 96, 3)
        image[0, :32] = 0.5
        image[0, 32:, 48:] = 1
        depth, preview, prior, status = self.scene.reconstruct(image, "linear", 400, 0, 48)
        self.assertEqual(preview.shape, (2, 32, 48, 3))
        self.assertIn("3 regions, 1 junctions, 0 conflicts", status)
        self.assertTrue((prior == 0.5).all())
        self.assertTrue((depth[1] == 0.5).all())
        self.assertGreater(depth[0, 5, 20, 0], depth[0, 25, 20, 0])

    def test_facade(self):
        y, x = np.mgrid[:128, :160]
        v = (y-63.5)/(1+0.8*(x-79.5)/160)
        rows = torch.from_numpy((v % 14 < 4).astype(np.float32))
        image = torch.zeros((2,128,192,3))
        image[0,:,16:-16] = rows[...,None]
        mask = torch.zeros((1,128,192))
        mask[:,:,16:-16] = 1
        args = (image, "linear", 400, 0.65, 192)
        base = self.scene.reconstruct(*args)[0]
        depth, _, _, status = self.scene.reconstruct(*args, mask)
        self.assertIn("facade estimated", status)
        self.assertIn("facade insufficient", status)
        torch.testing.assert_close(depth[1], base[1])
        torch.testing.assert_close(depth[:, :, :16], base[:, :, :16])
        torch.testing.assert_close(depth[:, :, -16:], base[:, :, -16:])
        torch.testing.assert_close(depth.double().mean(), base.double().mean(), atol=1e-7, rtol=0)
        self.assertGreater(depth[0,64,160,0], depth[0,64,32,0]+0.1)

    def test_architecture(self):
        image = torch.full((2, 96, 128, 3), 0.1)
        depth = torch.rand(2, 48, 64, 1).expand(-1, -1, -1, 3)
        z, preview, mask, status = self.architecture.refine(image, depth, "linear", 0.045)
        self.assertTrue(torch.equal(z, depth))
        self.assertEqual(status, "unchanged | unchanged")
        self.assertFalse(mask.any())
        with self.assertRaises(ValueError):
            self.architecture.refine(image, preview, "linear", 0.045)

    def test_architecture_signed_grid(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
        try:
            from facade import render
        finally:
            sys.path.pop(0)
        image = torch.from_numpy(np.stack([render(k, 1) for k in (-0.8, 0, 0.8)])).float()
        depth = torch.full_like(image, 0.5)
        z, _, mask, _ = self.architecture.refine(image, depth, "linear", 0)
        self.assertTrue(torch.equal(z[1], depth[1]))
        self.assertFalse(mask[1].any())
        self.assertGreater(z[0, :, :64].mean(), z[0, :, -64:].mean())
        self.assertLess(z[2, :, :64].mean(), z[2, :, -64:].mean())
        detailed = self.architecture.refine(image, depth, "linear", 0.045)[0]
        delta = (z - detailed).abs().max()
        self.assertGreater(delta, 0)
        self.assertLessEqual(delta, 0.04501)

    def test_calibrated(self):
        z, expected, image = surface(48, 64)
        depth, normals, error, status = self.node.reconstruct(image, "linear", 0, 60, 0.001, 12, 64)
        self.assertGreater(np.corrcoef(-z.ravel(), depth[0, :, :, 0].flatten())[0, 1], 0.98)
        self.assertLess(np.abs(2 * normals[0].numpy() - 1 - expected).mean(), 0.025)
        self.assertLess(error.mean().item(), 0.005)
        self.assertIn(status, ("converged", "iteration_limit"))

    def test_batch_resize_and_flat(self):
        image = torch.full((2, 32, 48, 3), 0.5)
        image[1] = surface(32, 48)[2][0]
        depth, normals, error, status = self.node.reconstruct(image, "linear", 0, 60, 0.001, 4, 24)
        for result in (depth, normals, error):
            self.assertEqual(result.shape, (2, 16, 24, 3))
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue(torch.isfinite(result).all())
        self.assertTrue((depth[0] == 0.5).all())
        self.assertGreater(depth[1].std().item(), 0.1)
        self.assertEqual(len(status.split(", ")), 2)

    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.node.reconstruct(torch.full((1, 8, 8, 3), float("nan")), "sRGB", 0, 60, 0.001, 4, 24)


    def test_portrait_mask_and_preview(self):
        image = torch.full((2, 64, 80, 3), 0.25)
        mask = torch.zeros((1, 64, 80))
        mask[:, 8:56, 16:64] = 1
        depth, preview, subject, status = self.portrait.reconstruct(image, "linear", .09, .045, 40, mask)
        self.assertEqual(preview.shape, (2, 32, 40, 3))
        self.assertEqual(subject.shape, (2, 32, 40))
        self.assertEqual(status.count("supplied_mask"), 2)
        self.assertEqual(depth[0,0,0,0],0)
        self.assertGreater(depth[0,16,20,0],0.6)
        self.assertGreater(preview[0,0,0,2],preview[0,0,0,0])
        empty = self.portrait.reconstruct(image, "linear", .09, .045, 40)
        self.assertIn("no_boundary",empty[3])
        self.assertTrue((empty[0]==0).all())

    def test_old_zero_smoothing(self):
        self.node.reconstruct(surface(24, 32)[2], "linear", 0, 60, 0.0, 2, 32)

    def test_flat_exposures(self):
        image = torch.tensor([0., 0.1, 0.5, 1.])[:, None, None, None].expand(-1, 17, 25, 3)
        d, n, c, _ = self.natural.reconstruct(image, "sRGB", "auto", 0, 0.65, 16, 512)
        self.assertTrue((d == 0.5).all())
        self.assertTrue((n == torch.tensor([0.5, 0.5, 1.])).all())
        self.assertTrue((c == 0).all())

    def test_signed_directional_recovery(self):
        y, x = np.mgrid[:128, :128]
        for angle in (0, 90, 45, -135):
            a = np.deg2rad(angle)
            phase = 2*np.pi*(np.cos(a)*x+np.sin(a)*y)/24
            slope = 2*np.pi/24*np.sin(phase)
            intensity = 0.3*(1+slope)/np.sqrt(1+slope**2)
            image = torch.tensor(intensity).float()[None, :, :, None].expand(-1, -1, -1, 3)
            d, _, c, _ = self.natural.reconstruct(image, "linear", "manual", angle, 0.65, 16, 128)
            corr = np.corrcoef(d[0, :, :, 0].flatten(), np.cos(phase).ravel())[0, 1]
            self.assertGreater(corr, 0.88)
            self.assertGreater(c.mean().item(), 0.1)

    def test_exposure_resize_and_opposite_light(self):
        image = surface(48, 64)[2]
        batch = torch.cat((image, image * 0.25))
        d, n, c, status = self.natural.reconstruct(batch, "linear", "auto", 0, 0, 8, 48)
        for result in (d, n, c):
            self.assertEqual(result.shape, (2, 36, 48, 3))
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue(((result >= 0) & (result <= 1)).all())
            torch.testing.assert_close(result[0], result[1], atol=1e-5, rtol=1e-5)
        self.assertEqual(status.count("azimuth"), 2)
        reverse = self.natural.reconstruct(batch, "linear", "auto flipped", 0, 0, 8, 48)[0]
        torch.testing.assert_close(reverse, 1-d, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.norm(2*n-1, dim=-1), torch.ones_like(d[..., 0]))


if __name__ == "__main__":
    unittest.main()
