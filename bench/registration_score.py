"""Count parallel edge candidates on fixed, isolated anchor profiles."""

import cv2 as cv
import numpy as np
from diffusion_score import smooth


class Profiles:
    def __init__(self, y):
        gy, gx = np.gradient(smooth(y, 1.4))
        g = np.hypot(gx, gy)
        # One sample per strong contour pixel, before thinning along its tangent.
        yy, xx = np.where(g > max(0.035, np.quantile(g, 0.91)))
        h, w = g.shape
        valid = (xx > 21) & (xx < w - 22) & (yy > 21) & (yy < h - 22)
        xx = xx[valid]
        yy = yy[valid]
        dx = gx[yy, xx] / g[yy, xx]
        dy = gy[yy, xx] / g[yy, xx]
        # Vectorized bilinear interpolation without OpenCV's 32767-row map limit.
        from scipy.ndimage import map_coordinates

        def sample(t):
            return map_coordinates(g, [yy + t * dy, xx + t * dx], order=1)

        keep = (g[yy, xx] > sample(1)) & (g[yy, xx] >= sample(-1))
        xx, yy, dx, dy = [v[keep][::2] for v in (xx, yy, dx, dy)]
        t = np.arange(-17, 18, dtype="f")[None, :, None]
        u = np.arange(-4, 5, 2, dtype="f")[None, None, :]
        self.x = (
            xx[:, None, None] + t * dx[:, None, None] - u * dy[:, None, None]
        ).astype("f")
        self.y = (
            yy[:, None, None] + t * dy[:, None, None] + u * dx[:, None, None]
        ).astype("f")
        p = self.profile(y)
        self.main = np.max(p[:, 15:20], axis=1)
        isolated = (self.main > 0.035) & (self.secondary(p) < 0.45 * self.main)
        self.x, self.y, self.main = [v[isolated] for v in (self.x, self.y, self.main)]
        self.xy = np.stack([xx[isolated], yy[isolated]], axis=-1)

    def profile(self, y):
        shape = self.x.shape
        if not shape[0]:
            return np.zeros((0, 35))
        x = self.x.reshape(shape[0], -1)
        z = self.y.reshape(shape[0], -1)
        values = cv.remap(smooth(y, 1.1), x, z, cv.INTER_LINEAR).reshape(shape)
        return np.gradient(values.mean(2), axis=1)

    def secondary(self, p):
        q = abs(p)
        t = np.abs(np.arange(-17, 18))
        peak = (q >= np.roll(q, 1, axis=1)) & (q > np.roll(q, -1, axis=1))
        return np.max(q * peak * ((t >= 5) & (t <= 14)), axis=1)

    def flags(self, y):
        p = self.profile(y)
        kept = p[:, 15:20].max(1) >= 0.55 * self.main
        extra = self.secondary(p) >= 0.55 * self.main
        return kept, extra

    def measure(self, y):
        kept, extra = self.flags(y)
        return {
            "profiles": len(kept),
            "doubled": int((kept & extra).sum()),
            "lost": int((~kept).sum()),
            "clean": int((kept & ~extra).sum()),
        }
