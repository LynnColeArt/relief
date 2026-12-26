"""Independent evaluation only. Never feed these landmarks to Relief."""

import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "task", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        num_faces=2,
        min_face_detection_confidence=0.3,
    )
    data = {}
    with vision.FaceLandmarker.create_from_options(options) as detector:
        for name in ("pose_crops", "pose_crops_male"):
            folder = args.root / name
            with (folder / "_processing/manifest.jsonl").open() as f:
                for r in map(json.loads, f):
                    if r["status"] != "accepted":
                        continue
                    path = folder / r["output"]
                    image = mp.Image.create_from_file(str(path))
                    faces = detector.detect(image).face_landmarks
                    a = np.full((468, 3), np.nan, np.float32)
                    if len(faces) == 1:
                        a[:] = [[p.x, p.y, p.z] for p in faces[0][:468]]
                        a *= image.width
                    data[path.stem] = a
                    if len(data) % 500 == 0:
                        print(len(data), flush=True)
    np.savez(args.out, **data)


if __name__ == "__main__":
    main()
