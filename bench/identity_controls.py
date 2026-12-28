"""Equivalent first-light observations on flat paint and real relief."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from identity_lab import blur, byte, separate
from PIL import Image, ImageDraw, ImageFont
from s0 import nodes


def glyph(index):
    tile = np.zeros((160, 160), "f")
    cv.putText(
        tile, ["5", "R", "&", "?"][index], (26, 118), cv.FONT_HERSHEY_DUPLEX, 3.2, 1, 7
    )
    return blur(tile, 2.2)


def shade(z, angle):
    y, x = np.gradient(z)
    return (0.7 - 0.55 * (x * np.cos(angle) + y * np.sin(angle))) / np.sqrt(
        1 + x * x + y * y
    )


def pair(z, angles):
    values = np.stack([shade(z, a) for a in angles])
    raised = 0.55 * values
    paint = np.repeat(raised[:1], len(angles), axis=0)

    def render(v):
        return np.repeat(byte(v ** (1 / 2.2))[..., None], 3, axis=-1).astype("f") / 255

    return render(paint), render(raised)


def probe(m, images, angle):
    weight, base, appearance = separate(images)
    h, w = weight.shape
    z, c = np.empty((2, h, w), "f")
    status = m._natural(
        w, h, images[0] ** 2.2, 0, angle, 0.65, 16, z, c, np.empty(3, "f")
    )
    if status != b"ok":
        raise RuntimeError(status)
    hp = z - m._fusion_low(z)
    gated = hp * weight
    return hp, gated - m._fusion_low(gated), weight, appearance - base


def rms(x):
    return np.sqrt(np.mean(x * x))


def calibrated(images, angles):
    """Known Lambertian lights, solve for albedo-scaled normals then integrate slopes."""
    lights = np.column_stack(
        (0.55 * np.cos(angles), 0.55 * np.sin(angles), np.full(3, 0.7))
    )
    if np.linalg.matrix_rank(lights) < 3:
        raise ValueError("Lights do not span three dimensions")
    h, w = images.shape[1:3]
    normals = np.linalg.solve(lights, (images[..., 0] ** 2.2).reshape(3, -1)).reshape(
        3, h, w
    )
    albedo = np.linalg.norm(normals, axis=0)
    p, q = -normals[:2] / np.maximum(normals[2], 0.05)
    # Centered differences on a periodic tile. Remove DC and Nyquist nulls.
    x = 1j * np.sin(2 * np.pi * np.fft.fftfreq(w))[None, :]
    y = 1j * np.sin(2 * np.pi * np.fft.fftfreq(h))[:, None]
    spectrum = x.conj() * np.fft.fft2(p) + y.conj() * np.fft.fft2(q)
    power = abs(x) ** 2 + abs(y) ** 2
    return np.fft.ifft2(spectrum / np.where(power > 1e-10, power, np.inf)).real, albedo


def calibration(out, m):
    rng = np.random.default_rng(882)
    rows = []
    for i in range(4):
        tile = glyph(i)
        truth = tile - m._fusion_low(tile)
        for start in np.arange(4) * np.pi / 4:
            for arc in [15, 120]:
                angles = start + np.radians([0, arc, -arc])
                paint, raised = pair(tile, angles)
                for noise in [0, 1]:
                    perturb = rng.normal(size=paint[..., :1].shape) * noise / 255
                    for name, images in [("paint", paint), ("raised", raised)]:
                        obs = byte(images + perturb).astype("f") / 255
                        estimate, albedo = calibrated(obs, angles)
                        error = estimate - m._fusion_low(estimate)
                        expected = shade(tile, start) * 0.55 / 0.7
                        if name == "raised":
                            error -= truth
                            expected = 0.55
                        raw, gated, _, _ = probe(m, obs, start)
                        rows.append(
                            {
                                "symbol": i,
                                "angle": start,
                                "arc": arc,
                                "noise": noise,
                                "kind": name,
                                "retained": rms(gated) / rms(raw),
                                "height_error": rms(error) / rms(truth),
                                "albedo_rmse": rms(albedo - expected),
                            }
                        )
    with (out / "calibration.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for arc in (15, 120):
        for noise in (0, 1):
            for name in ("paint", "raised"):
                group = [
                    r
                    for r in rows
                    if (r["arc"], r["noise"], r["kind"]) == (arc, noise, name)
                ]
                print(
                    arc,
                    noise,
                    name,
                    *(
                        round(float(np.mean([r[k] for r in group])), 5)
                        for k in ("retained", "height_error", "albedo_rmse")
                    ),
                )


def run(out):
    m = nodes()
    calibration(out, m)
    rows = []
    panels = []
    for i in range(4):
        for start in np.arange(4) * np.pi / 4:
            for arc in [0, 15, 120]:
                painted, raised = pair(glyph(i), start + np.radians([0, arc, -arc]))
                assert np.array_equal(painted[0], raised[0])
                for name, images in [("paint", painted), ("raised", raised)]:
                    hp, gated, gate, mark = probe(m, images, start)
                    truth = glyph(i)
                    truth -= m._fusion_low(truth)
                    rows.append(
                        {
                            "symbol": i,
                            "angle": start,
                            "arc": arc,
                            "kind": name,
                            "raw_rms": rms(hp),
                            "retained": rms(gated) / rms(hp),
                            "appearance_rms": rms(mark),
                            "raw_corr": np.corrcoef(truth.ravel(), hp.ravel())[0, 1]
                            if name == "raised"
                            else "",
                            "gated_corr": np.corrcoef(truth.ravel(), gated.ravel())[
                                0, 1
                            ]
                            if name == "raised" and rms(gated) > 1e-7
                            else "",
                        }
                    )
                    if i == 1 and start == 0 and arc == 120:
                        scale = max(abs(hp).max(), 1e-6)
                        row = np.hstack(
                            [
                                images[0, :, :, 0],
                                images[1, :, :, 0],
                                gate,
                                0.5 + 0.5 * hp / scale,
                                0.5 + 0.5 * gated / scale,
                                0.5 + 2 * mark[:, :, 0],
                            ]
                        )
                        panels.append(byte(row))
    with (out / "counterfactual.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    page = Image.new("RGB", (1056, 360), "#132537")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, title in enumerate(
        [
            "First light",
            "Second light",
            "Depth weight",
            "Natural detail",
            "Filtered detail",
            "Appearance",
        ]
    ):
        draw.text((99 + 160 * j, 10), title, font=font, fill="white")
    for i, name in enumerate(["Painted", "Raised"]):
        draw.text((10, 110 + i * 160), name, font=font, fill="#ffcc81")
        page.paste(Image.fromarray(panels[i]), (96, 40 + i * 160))
    page.save(out / "counterfactual.png")
    for arc in [0, 15, 120]:
        for name in ["paint", "raised"]:
            subset = [r for r in rows if r["kind"] == name and r["arc"] == arc]
            print(
                arc,
                name,
                {
                    k: round(float(np.mean([r[k] for r in subset])), 4)
                    for k in list(rows[0])[4:]
                    if subset[0][k] != ""
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
