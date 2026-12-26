"""Read-only paired geometry measurements for the Scoundrill FLAME corpus."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"checksum mismatch: {path}")
    return data


def initialize(task):
    global detector, mp
    # MediaPipe 0.10.18 still uses the protobuf 5 spelling.
    from google.protobuf import message_factory

    if not hasattr(message_factory.MessageFactory, "GetPrototype"):
        message_factory.MessageFactory.GetPrototype = lambda self, d: (
            message_factory.GetMessageClass(d)
        )
    import mediapipe as mp

    cv2.setNumThreads(1)
    v = mp.tasks.vision
    detector = v.FaceLandmarker.create_from_options(
        v.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),
            num_faces=2,
            min_face_detection_confidence=0.3,
        )
    )


def landmarks(image):
    faces = detector.detect(
        mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )
    ).face_landmarks
    points = np.full((468, 2), np.nan, np.float32)
    if len(faces) == 1:
        points[:] = [(512 * q.x, 512 * q.y) for q in faces[0][:468]]
    return len(faces), points


def contour(mask, image):
    """Search along silhouette normals for strongest blurred RGB transition."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=len)[:, 0].astype(np.float32)
    tangent = np.roll(points, -5, axis=0) - np.roll(points, 5, axis=0)
    normal = tangent[:, ::-1] * np.array([-1, 1], np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1)
    offsets = np.arange(-14, 15, dtype=np.float32)
    coords = points[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    colors = cv2.remap(
        image, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    smooth = cv2.GaussianBlur(colors.astype(np.float32), (7, 1), 1.25)
    strength = np.linalg.norm(smooth[:, 4:] - smooth[:, :-4], axis=2)
    best = strength.argmax(1)
    distance = np.abs(best - 12)
    strong = strength.max(1) >= 16
    return [(strong & (distance <= k)).mean() for k in (2, 4, 8)] + [strong.mean()]


def decode(data, mode):
    a = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if a is None or a.shape[:2] != (512, 512):
        raise ValueError("invalid raster")
    return a


def scan(job):
    data, path = job
    controls = data / "flame-comfy-dns-1000-v2"
    job_data = json.loads(path.read_bytes())
    assert job_data["status"] == "complete" and len(job_data["records"]) == 12
    rows = []
    for r in job_data["records"]:
        meta = json.loads(
            checked(controls / r["source_record"], r["source_record_sha256"])
        )
        key = meta["id"]
        assert key == r["identity"] + f"-v{r['batch_index']:02d}"
        assert meta["partition"] == r["partition"] and meta["identity"] == r["identity"]
        assert meta["map_qa"]["passed"] and r["photo"] == key + "-photo.png"
        assert meta["identity_label_sha256"] == r["identity_label_sha256"]
        maps = {
            name: checked(controls / name, sha) for name, sha in meta["files"].items()
        }
        source = decode(maps[meta["rgb"]], 1)
        mask = decode(maps[meta["mask"]], 0)
        photo = decode(checked(path.parent / r["photo"], r["photo_sha256"]), 1)
        ns, s = landmarks(source)
        npic, p = landmarks(photo)
        rows.append(
            (
                key,
                r["partition"],
                r["photo_sha256"],
                ns,
                npic,
                s,
                p,
                contour(mask, photo),
                meta["yaw_pitch_roll_degrees"],
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("task", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = sorted((args.data / "flame-comfy-dn-full-v1").glob("*-job.json"))
    if len(jobs) != 1000:
        raise ValueError("expected 1000 jobs")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(
        args.workers, initializer=initialize, initargs=(args.task,)
    ) as pool:
        for i, block in enumerate(pool.map(scan, [(args.data, j) for j in jobs]), 1):
            rows.extend(block)
            if i % 50 == 0:
                print(i, len(rows), flush=True)
    keys = [
        "key",
        "split",
        "sha",
        "source_count",
        "photo_count",
        "source",
        "photo",
        "edge",
        "pose",
    ]
    np.savez(
        args.out / "measurements.npz",
        **dict(zip(keys, map(np.asarray, zip(*rows, strict=True)), strict=True)),
        task_sha=digest(args.task.read_bytes()),
    )


if __name__ == "__main__":
    main()
