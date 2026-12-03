"""Build a 1280 x 720 camera comparison clip from repository images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarks.emotion.make_regression import FIXTURES, PAIR_FACES, SINGLE_FACE, place, read_photo

WIDTH, HEIGHT = 1280, 720
FPS = 10
SECONDS_PER_SCENE = 3


def build_camera_fixture(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    single = read_photo(FIXTURES / "single.png")
    couple = read_photo(FIXTURES / "pair.png")
    scenes = ("near-smile", "dim-smile", "distant-smile", "two-faces", "empty")
    path = out / "camera.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    samples = []
    try:
        if not writer.isOpened():
            raise ValueError("MJPEG video encoding is unavailable")
        for group, scene in enumerate(scenes):
            start = group * SECONDS_PER_SCENE
            frames = []
            for index in range(SECONDS_PER_SCENE * FPS):
                image = np.full((HEIGHT, WIDTH, 3), 112, dtype=np.uint8)
                offset = 3 * index
                if scene == "two-faces":
                    faces = place(image, couple, PAIR_FACES, 160 + offset, 68, 860)
                elif scene == "empty":
                    faces = []
                else:
                    size = 92 if scene == "distant-smile" else 400
                    faces = place(image, single, [SINGLE_FACE], 390 + offset, 85, size)
                    if scene == "dim-smile":
                        image = cv2.convertScaleAbs(image, alpha=0.46)
                writer.write(image)
                if index % (FPS // 2) == 0:
                    frames.append({"time_s": start + index / FPS, "faces": faces})
            samples.append({
                "kind": "video", "id": scene, "path": path.name, "scene": scene,
                "start_s": start, "end_s": start + SECONDS_PER_SCENE, "frames": frames,
            })
    finally:
        writer.release()
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    print(build_camera_fixture(parser.parse_args().output_dir.resolve()))
