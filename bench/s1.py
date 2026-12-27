"""Controlled surface substitutions on the S0 development fixtures."""

import argparse
import ctypes as ct
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from s0 import export, margins, nodes, run, score, write_csv
from s0_fixtures import cases


def bridge():
    lib = ct.CDLL(str(Path("zig-out/s1.so").resolve()))
    size = ct.c_size_t
    ids = np.ctypeslib.ndpointer(np.uint32, flags="C_CONTIGUOUS")
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    stats = np.ctypeslib.ndpointer(np.uintp, flags="C_CONTIGUOUS")
    lib.ordered.argtypes = [size, size, ids, size, ct.c_float, plane, stats]
    lib.relations.argtypes = [size, size, ids, plane, ids, size, plane]
    lib.ordered.restype = lib.relations.restype = ct.c_char_p
    return lib


def check(result):
    if result != b"ok":
        raise RuntimeError(result)


def order(lib, ids, vertical):
    out = np.empty(ids.shape, np.float32)
    stats = np.empty(2, np.uintp)
    check(lib.ordered(*ids.shape[::-1], ids, int(ids.max()) + 1, vertical, out, stats))
    return out, stats.tolist()


def guide(lib, ids, base, pairs):
    out = np.empty_like(base)
    edges = np.array(pairs, np.uint32)
    check(lib.relations(*ids.shape[::-1], ids, base, edges, len(edges), out))
    return out


def sample_owners(ids, truth, probes):
    # Choose the nearest visible pixel to each centroid without consulting depth.
    allowed = np.ones_like(ids, bool)
    for points in probes.values():
        for x, y in points:
            allowed[y - 6 : y + 7, x - 6 : x + 7] = False
    clicks = []
    for i in np.unique(ids):
        y, x = np.where((ids == i) & allowed)
        k = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
        clicks.append((int(x[k]), int(y[k]), float(truth[y[k], x[k]])))
    return clicks


def shift(ids, base, clicks):
    offsets = np.array([d - base[y, x] for x, y, d in clicks])
    return np.clip(base + offsets[ids], 0, 1)


def fruit_caps(ids, span, log):
    """Fit circles to visible background arcs only, in orthographic pixel units."""
    delta = np.zeros(ids.shape)
    log["circles"] = []
    for i in (2, 3, 4):
        points = []
        for axis in (0, 1):
            a, b = (ids[:-1], ids[1:]) if axis == 0 else (ids[:, :-1], ids[:, 1:])
            y, x = np.where(((a == i) & (b == 0)) | ((a == 0) & (b == i)))
            points.append(
                np.column_stack((x + 0.5 * (axis == 1), y + 0.5 * (axis == 0)))
            )
        xy = np.vstack(points)
        center = xy.mean(axis=0)
        p = xy - center
        design = np.column_stack((2 * p, np.ones(len(p))))
        coef, _, rank, _ = np.linalg.lstsq(design, (p * p).sum(axis=1), rcond=None)
        if rank < 3:
            raise ValueError("Missing visible arc")
        cx, cy = center + coef[:2]
        radius2 = coef[2] + coef[:2] @ coef[:2]
        log["circles"].append([float(cx), float(cy), float(np.sqrt(radius2)), len(xy)])
        y, x = np.where(ids == i)
        delta[y, x] = (
            -np.sqrt(np.maximum(0, radius2 - (x - cx) ** 2 - (y - cy) ** 2)) / span
        )
    return delta


def basket(m, lib, image, ids, truth, base, log, probes, span):
    maps = {"portrait": base["portrait"]}

    def portrait(active):
        mask = torch.from_numpy(active.astype(np.float32))[None]
        value = m.ReliefPortrait().reconstruct(image, "sRGB", 0.09, 0.045, 512, mask)[0]
        return np.ascontiguousarray(1 - value[0, :, :, 0].numpy())

    union = portrait(ids != 0)
    maps["union"] = union
    separate = union.copy()
    for i in range(1, 7):
        active = ids == i
        separate[active] = portrait(active)[active]
    maps["separate"] = separate
    # Supply rim before both visible front fruits, withholding the rear fruit.
    for key, prior in (("union", union), ("separate", separate)):
        maps[key + "_guided"] = guide(lib, ids, prior, [(6, 3), (6, 4)])
    clicks = sample_owners(ids, truth, probes)
    log["clicks"] = clicks
    maps["constant_click"] = np.array([c[2] for c in clicks])[ids]
    caps = fruit_caps(ids, span, log)
    maps["caps_click"] = shift(ids, caps, clicks)
    maps["inverted_click"] = shift(ids, -caps, clicks)
    maps["union_click"] = shift(ids, union, clicks)
    maps["separate_click"] = shift(ids, separate, clicks)
    return maps


def convergence(ids):
    """Intersect four lines fitted to wall/slab contacts in image space."""
    equations = []
    for wall in (1, 2):
        for slab in (3, 4):
            points = []
            for axis in (0, 1):
                a, b = (ids[:-1], ids[1:]) if axis == 0 else (ids[:, :-1], ids[:, 1:])
                y, x = np.where(
                    ((a == wall) & (b == slab)) | ((a == slab) & (b == wall))
                )
                points.append(
                    np.column_stack((x + 0.5 * (axis == 1), y + 0.5 * (axis == 0)))
                )
            xy = np.vstack(points)
            if len(xy) < 8:
                raise ValueError("Missing wall contact")
            center = xy.mean(axis=0)
            normal = np.linalg.svd(xy - center, full_matrices=False)[2][-1]
            equations.append([*normal, normal @ center])
    eq = np.array(equations)
    vp, _, rank, _ = np.linalg.lstsq(eq[:, :2], eq[:, 2], rcond=None)
    if rank < 2:
        raise ValueError("Parallel contacts")
    return vp


def room_ratio(ids, vp):
    """Axial depth relative to the back wall in a level, axis-aligned box."""
    vx, vy = vp
    by, bx = np.where(ids == 0)
    y, x = np.indices(ids.shape)
    ratio = np.ones(ids.shape)
    for i, coord, center, edge in [
        (1, x, vx, bx.min() - 0.5),
        (2, x, vx, bx.max() + 0.5),
        (3, y, vy, by.min() - 0.5),
        (4, y, vy, by.max() + 0.5),
    ]:
        region = ids == i
        delta = coord[region] - center
        if np.any(delta * (edge - center) <= 0):
            raise ValueError("Vanishing point outside rear face")
        ratio[region] = (edge - center) / delta
    # A frontoparallel panel stands on the floor. No contact across its sides.
    foot = np.where(ids == 5)[0].max() + 0.5
    ratio[ids == 5] = (by.max() + 0.5 - vy) / (foot - vy)
    return ratio


def facade(m, image, ids, base, log):
    rgb = m._resized_rgb(image[0], "sRGB", *ids.shape)
    out = base.copy()
    log["facades"] = []
    for i in range(1, 5):
        # Turn horizontal planes into the facade estimator's local frame.
        turn = int(i >= 3)
        mask = np.rot90(ids == i, turn).astype(np.float32, order="C")
        frame = np.ascontiguousarray(np.rot90(rgb, turn))
        d = np.rot90(base, turn).copy()
        fit = np.zeros(4, np.float32)
        status = m._facade(*mask.shape[::-1], frame, mask, d, fit).decode()
        if status not in ("estimated", "ambiguous", "insufficient", "parallel"):
            raise RuntimeError(status)
        log["facades"].append([status, *fit.tolist()])
        out[ids == i] = np.rot90(d, -turn)[ids == i]
    return out


def corridor(m, image, ids, base, camera, back_z, log):
    maps = {"facade": facade(m, image, ids, base, log)}
    vp = convergence(ids)
    log["estimated_vp"] = vp.tolist()
    log["back_z"] = float(back_z)
    near = camera["near"]
    span = camera["far"] - near

    def render(point, depth):
        return np.clip((room_ratio(ids, point) * depth - near) / span, 0, 1)

    # One global scale from the existing prediction, then one measured back depth.
    scale = np.median(near + span * base[ids == 0])
    log["scene_back_z"] = float(scale)
    maps["contacts"] = render(vp, scale)
    maps["ratio"] = np.clip(room_ratio(ids, vp), 0, 1)
    maps["calibrated"] = render(vp, back_z)
    maps["known_vp"] = render(camera["center"], back_z)
    maps["offset_vp"] = render(vp + [8, 8], back_z)
    maps["low_scale"] = render(vp, 0.9 * back_z)
    return maps


def shape_error(ids, d, truth):
    # Equal owner weights, removing only a constant per fruit.
    return float(np.mean([(d - truth)[ids == i].std() for i in (2, 3, 4)]))


def gallery(out):
    rows = [
        (
            "basket",
            "Basket   /   Supplying boundaries",
            [
                ("source", "Source"),
                ("truth", "Known depth"),
                ("scene", "Scene"),
                ("owners", "Scene · true owners"),
                ("union", "Portrait · silhouette"),
            ],
        ),
        (
            "basket",
            "Basket   /   One depth sample per surface",
            [
                ("separate", "Masks only"),
                ("constant_click", "Flat per surface"),
                ("union_click", "Shifted Portrait"),
                ("caps_click", "Convex arc fit"),
                ("inverted_click", "Concave control"),
            ],
        ),
        (
            "corridor",
            "Corridor   /   Geometry from known planes",
            [
                ("source", "Source"),
                ("truth", "Known depth"),
                ("owners", "Scene · true planes"),
                ("facade", "Masked facade fits"),
                ("calibrated", "Contacts + scale"),
            ],
        ),
        (
            "moved",
            "Moved post   /   Spectral maps and calibration sensitivity",
            [
                ("truth-spectral", "Known depth"),
                ("scene-spectral", "Scene"),
                ("contacts-spectral", "Scene scale"),
                ("calibrated-spectral", "Reference scale"),
                ("offset_vp-spectral", "VP shifted 8 px per axis"),
            ],
        ),
    ]
    board = Image.new("RGB", (1712, 1392), "#101c28")
    pen = ImageDraw.Draw(board)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for i, (name, heading, cells) in enumerate(rows):
        y = 16 + i * 346
        pen.text((24, y), heading, font=title, fill="#87d8cc")
        for j, (key, label) in enumerate(cells):
            x = 24 + j * 336
            with Image.open(out / name / (key + ".png")) as im:
                board.paste(
                    im.resize((320, 240), Image.Resampling.LANCZOS), (x, y + 42)
                )
            pen.text((x, y + 290), label, font=font)
    board.save(out / "comparison.png")


def evaluate(out):
    out.mkdir(parents=True)
    m, lib = nodes(), bridge()
    rows, pairs = [], []
    log = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "cases": {},
    }
    for name, f in cases():
        if name == "print":
            continue
        path = out / name
        path.mkdir()
        Image.fromarray(f.rgb).save(path / "source.png")
        ids = f.ids.astype(np.uint32)
        image = torch.from_numpy(f.rgb.astype(np.float32) / 255)[None]
        base, _, details = run(m, f.rgb)
        info = {"scene": details["scene"]["status"]}
        log["cases"][name] = info
        maps = {"scene": base["scene"], "ownership": base["ownership"]}
        for key, v in (("owners", 0.65), ("owners_zero", 0)):
            maps[key], info[key] = order(lib, ids, v)
        is_room = f.camera["projection"] == "pinhole"
        if is_room:
            assert ids[175, 230] == 0
            maps.update(
                corridor(m, image, ids, base["scene"], f.camera, f.z[175, 230], info)
            )
        else:
            maps.update(
                basket(
                    m,
                    lib,
                    image,
                    ids,
                    f.distance,
                    base,
                    info,
                    f.probes,
                    f.camera["span"],
                )
            )
        np.savez_compressed(path / "planes.npz", ids=ids, truth=f.distance, **maps)
        for key, d in {"truth": f.distance, **maps}.items():
            export(m, path / key, d)
            results = score(f, d)
            # Remove the room scale only, with no fitted offset.
            results["ratio_mae"] = None
            if is_room:
                z = (
                    d
                    if key == "ratio"
                    else f.camera["near"] + d * (f.camera["far"] - f.camera["near"])
                )
                results["ratio_mae"] = float(
                    abs(z / np.median(z[ids == 0]) - f.z / f.z[175, 230]).mean()
                )
                if key == "ratio":
                    # A camera-depth ratio has a different zero from normalized distance.
                    for field in ("mae", "cut_recall", "cut_precision"):
                        results[field] = None
            results["fruit_shape"] = (
                None if is_room else shape_error(ids, d, f.distance)
            )
            results["subject_mae"] = (
                None if is_room else float(abs(d - f.distance)[ids != 0].mean())
            )
            rows.append({"case": name, "method": key, **results})
            for probe, value in margins(d, f.probes).items():
                pairs.append(
                    {"case": name, "method": key, "probe": probe, "margin": value}
                )
        print(name, info["scene"], flush=True)
    gallery(out)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "pairs.csv", pairs)
    (out / "manifest.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    evaluate(parser.parse_args().out)
