"""Analytic development scenes. Image coordinates point right and down, z away."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Fixture:
    rgb: np.ndarray
    z: np.ndarray
    distance: np.ndarray
    ids: np.ndarray
    normal: np.ndarray
    probes: dict
    camera: dict


def encode(linear):
    c = np.clip(linear, 0, 1)
    return np.rint(
        255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    ).astype(np.uint8)


FRUIT = ((244, 168, 52), (181, 202, 55), (309, 191, 63))


def basket(background="print", light=-1, painted=False, *, fruit=FRUIT):
    """Orthographic height surfaces in pixels. The printed front is planar."""
    y, x = np.mgrid[:384, :512].astype(float)
    ids = np.zeros(x.shape, np.uint8)
    z = np.full_like(x, 300.0)
    normal = np.zeros((*x.shape, 3))
    normal[..., 2] = -1
    texture = np.ones_like(x)
    if background == "print":
        texture += 0.27 * np.sin(0.37 * x + 0.23 * y) * np.cos(
            0.32 * y
        ) + 0.19 * np.sin(0.61 * x - 0.14 * y)
    elif background == "noise":
        texture += np.random.default_rng(17).uniform(-0.55, 0.55, x.shape)
    elif background != "plain":
        raise ValueError(background)
    rgb = texture[..., None] * [0.115, 0.225, 0.117]
    sun = np.array([light * 0.48, -0.60, -0.64])
    sun /= np.linalg.norm(sun)

    def surface(label, mask, depth, n, color):
        visible = mask & (depth < z)
        ids[visible] = label
        z[visible] = np.broadcast_to(depth, z.shape)[visible]
        normal[visible] = np.broadcast_to(n, normal.shape)[visible]
        shade = 0.26 + 0.74 * np.maximum(0, normal[visible] @ sun)
        rgb[visible] = shade[:, None] * np.broadcast_to(color, rgb.shape)[visible]

    # Arch with straight legs, major radius 145 and tube radius 8.
    u, v = x - 256, np.minimum(y - 195, 0)
    r = np.hypot(u, v).clip(min=1e-9)
    q = r - 145
    t = np.sqrt(np.maximum(0, 64 - q * q))
    surface(
        1,
        (abs(q) <= 8) & (y <= 231),
        182 - t,
        np.stack([q * u / r, q * v / r, -t], axis=-1) / 8,
        [0.74, 0.33, 0.08],
    )
    for label, cz, color in [
        (2, 169, [0.77, 0.18, 0.045]),
        (3, 115, [0.64, 0.045, 0.035]),
        (4, 107, [0.36, 0.61, 0.055]),
    ]:
        cx, cy, radius = fruit[label - 2]
        dx, dy = x - cx, y - cy
        t = np.sqrt(np.maximum(0, radius**2 - dx**2 - dy**2))
        surface(label, t > 0, cz - t, np.stack([dx, dy, -t], axis=-1) / radius, color)

    front = (y >= 231) & (y <= 333) & (abs(u) < 148 - 0.29 * (y - 231))
    weave = 1 + 0.24 * np.cos(0.49 * x) * np.cos(0.27 * y) + 0.13 * np.sin(0.55 * y)
    surface(5, front, 35, [0, 0, -1], weave[..., None] * [0.62, 0.278, 0.057])
    dy = y - 231
    t = np.sqrt(np.maximum(0, 49 - dy**2))
    surface(
        6,
        (abs(dy) <= 7) & (abs(u) < 155),
        32 - t,
        np.stack([0 * x, dy, -t], axis=-1) / 7,
        [0.86, 0.44, 0.13],
    )
    probes = {
        "handle": ((256, 50), (205, 50)),
        "opening": ((111, 193), (256, 95)),
        "red": ((181, 202), (60, 202)),
        "green": ((309, 191), (451, 191)),
        "overlap": ((211, 179), (244, 139)),
        "rim": ((256, 231), (244, 139)),
        "crown": ((309, 191), (256, 191)),
        "front": ((256, 285), (70, 285)),
    }
    if fruit != FRUIT:
        probes = {}
    if painted:
        # A flat print with exactly the same RGB values.
        z.fill(300)
        ids.fill(0)
        normal[:] = [0, 0, -1]
    return Fixture(
        encode(rgb),
        z,
        z / 300,
        ids,
        normal,
        probes,
        {"projection": "orthographic", "span": 300},
    )


def corridor(post=150, textured=True, *, center=(256, 192), focal=320):
    """Pinhole rays hit a rectangular room and a thin freestanding panel."""
    y, x = np.mgrid[:384, :512].astype(float)
    u, v = (x - center[0]) / focal, (y - center[1]) / focal
    wall = 2.4 / np.maximum(abs(u), 1e-12)
    slab = 1.6 / np.maximum(abs(v), 1e-12)
    z = np.minimum(12, np.minimum(wall, slab))
    ids = np.where(
        z == 12, 0, np.where(wall < slab, np.where(u < 0, 1, 2), np.where(v < 0, 3, 4))
    )
    panel = (abs(x - post) <= 13) & (y >= 92) & (v * 3.6 <= 1.6) & (z > 3.6)
    ids[panel] = 5
    z[panel] = 3.6
    normal = np.array(
        [[0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, -1]]
    )[ids]
    color = np.array(
        [
            [0.34, 0.47, 0.50],
            [0.46, 0.25, 0.14],
            [0.61, 0.37, 0.20],
            [0.72, 0.65, 0.50],
            [0.21, 0.27, 0.29],
            [0.48, 0.055, 0.032],
        ]
    )
    rgb = color[ids]
    if textured:
        # Receding architectural trim and floor tiles change albedo only.
        side = (ids == 1) | (ids == 2)
        lines = np.abs(np.sin(np.pi * z)) < 0.13
        rail = np.abs(np.sin(np.pi * (v * z + 0.2) / 0.8)) < 0.10
        seam = np.abs(np.sin(np.pi * u * z / 0.8)) < 0.09
        rgb[side & (lines | rail)] *= 0.32
        rgb[(ids == 4) & (lines | seam)] *= 0.44
        rgb[(ids == 3) & lines] *= 0.62
        rgb[(ids == 0) & (abs(u * 12) < 0.64) & (v * 12 > -0.75)] *= 0.26
    other = 512 - post
    probes = {
        "ceiling": ((256, 15), (256, 134)),
        "floor": ((278, 369), (267, 250)),
        "left": ((20, 192), (110, 192)),
        "right": ((492, 192), (402, 192)),
        "post": ((post, 195), (256, 195)),
        "mirror": ((post, 195), (other, 195)),
        "top": ((post, 108), (256, 192)),
        "bottom": ((post, 305), (256, 192)),
    }
    if center != (256, 192) or focal != 320:
        probes = {}
    return Fixture(
        encode(rgb),
        z,
        (z - 2) / 10,
        ids.astype(np.uint8),
        normal,
        probes,
        {
            "projection": "pinhole",
            "focal": focal,
            "center": list(center),
            "near": 2,
            "far": 12,
        },
    )


def cases():
    yield "basket", basket()
    yield "plain", basket("plain")
    yield "noise", basket("noise")
    yield "relit", basket(light=1)
    yield "print", basket(painted=True)
    yield "corridor", corridor()
    yield "moved", corridor(362)
    yield "bare", corridor(textured=False)
