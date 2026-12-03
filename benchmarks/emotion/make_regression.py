"""Prepare small, reproducible photo and video regression cases."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from webapp.uploads import decode_image

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "web" / "fixtures"


def annotation(person_id, x, y, w, h, emotion=None):
    return {"person_id": person_id, "region": {"x": x, "y": y, "w": w, "h": h}, "emotion": emotion}


# Geometry references for the generated portraits in tests/web/fixtures.
SINGLE_FACE = annotation("single-1", 390, 325, 486, 490, "happy")
PAIR_FACES = [
    annotation("couple-left", 150, 325, 314, 350),
    annotation("couple-right", 1090, 305, 347, 365),
]


def read_photo(path):
    with path.open("rb") as file:
        return decode_image(file)


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not create {path}")
    path.write_bytes(data.tobytes())


def place(canvas, source, refs, x, y, width):
    height = round(source.shape[0] * width / source.shape[1])
    canvas[y:y+height, x:x+width] = cv2.resize(
        source, (width, height), interpolation=cv2.INTER_AREA
    )
    sx, sy = width / source.shape[1], height / source.shape[0]
    placed = []
    for ref in refs:
        box = ref["region"]
        left, top = round(box["x"] * sx), round(box["y"] * sy)
        right, bottom = round((box["x"] + box["w"]) * sx), round((box["y"] + box["h"]) * sy)
        placed.append(annotation(ref["person_id"], x+left, y+top, right-left, bottom-top, ref["emotion"]))
    return placed


def build_fixtures(out: Path, hat: Path | None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    samples = []

    def add_photo(sample_id, path, scene, faces):
        try:
            media_path = os.path.relpath(path, out)
        except ValueError:
            media_path = str(path)  # Windows paths on different drives.
        samples.append({"kind": "photo", "id": sample_id, "path": media_path,
                        "scene": scene, "faces": faces})

    single_path = FIXTURES / "single.png"
    couple_path = FIXTURES / "pair.png"
    single = read_photo(single_path)
    couple = read_photo(couple_path)
    single_face = SINGLE_FACE
    left, right = PAIR_FACES
    add_photo("single", single_path, "Frontal single face with visible smile", [single_face])
    add_photo("couple", couple_path, "Two frontal faces", [left, right])
    dim_path = out / "low-light.png"
    write_png(dim_path, cv2.convertScaleAbs(single, alpha=0.40))
    add_photo("low-light", dim_path, "Synthetic dim single face", [single_face])

    add_photo("blank", FIXTURES / "blank.png", "Uniform background control", [])

    far = np.full((480, 640, 3), 112, dtype=np.uint8)
    far_boxes = place(far, single, [single_face], 250, 130, 90)
    write_png(out / "far.png", far)
    add_photo("far", out / "far.png", "Synthetic small face on a larger canvas", far_boxes)

    close = np.full((320, 460, 3), 112, dtype=np.uint8)
    close_boxes = []
    for index, ref in enumerate((left, right)):
        box = ref["region"]
        crop_x, crop_y = box["x"] - 100, box["y"] - 110
        patch = couple[crop_y:box["y"]+box["h"]+100, crop_x:box["x"]+box["w"]+100]
        local_box = annotation(ref["person_id"], 100, 110, box["w"], box["h"])
        close_boxes.extend(place(close, patch, [local_box], 42+168*index, 40, 168))
    write_png(out / "close.png", close)
    add_photo("close", out / "close.png", "Two adjacent generated faces", close_boxes)

    if hat is not None:
        image = read_photo(hat)
        if image.shape[:2] != (459, 398):
            raise ValueError("--hat-screenshot expects the 398 x 459 screenshot with the original framing")
        add_photo("hat", hat, "Tilted face and dappled hat shadow", [
            annotation("hat-1", 149, 125, 161, 155)
        ])
        rocks = out / "hat-background.png"
        write_png(rocks, image[20:452, 19:124])
        add_photo("hat-background", rocks, "Trees and rock without the person", [])

    video = out / "video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (800, 600))
    if not writer.isOpened():
        writer.release()
        raise ValueError("MJPEG video encoding is unavailable")
    frames = []
    try:
        for index in range(15):
            frame = np.full((600, 800, 3), 112, dtype=np.uint8)
            refs = place(frame, single, [single_face], 115 + 4 * index, 55, 330)
            writer.write(frame)
            if index in (0, 5, 10):
                frames.append({"time_s": index / 10, "faces": refs})
    finally:
        writer.release()
    samples.append({"kind": "video", "id": "synthetic-video", "path": video.name,
                    "scene": "Synthetic movement with a stable visible smile",
                    "start_s": 0, "end_s": 1.5, "frames": frames})

    manifest = out / "manifest.json"
    manifest.write_text(json.dumps({"samples": samples}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--hat-screenshot", type=Path)
    args = parser.parse_args()
    hat = args.hat_screenshot
    if hat is not None and not hat.is_file():
        print("Hat screenshot unavailable; preparing the remaining regression cases.")
        hat = None
    print(build_fixtures(args.output_dir.resolve(), hat.resolve() if hat else None))
