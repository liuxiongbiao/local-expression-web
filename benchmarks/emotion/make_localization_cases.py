"""Build fixed small-face and background controls at the webcam upload size."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarks.emotion.make_regression import FIXTURES, SINGLE_FACE, place, read_photo, write_png


def build_fixtures(out: Path, background: Path | None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    single = read_photo(FIXTURES / "single.png")
    reference = dict(SINGLE_FACE, person_id="regression-face", emotion=None)
    samples = []

    def add(sample_id: str, image: np.ndarray, faces: list[dict], scene: str) -> None:
        path = out / f"{sample_id}.png"
        write_png(path, image)
        samples.append({"kind": "photo", "path": path.name, "id": sample_id, "scene": scene, "faces": faces})

    for width in (26, 32, 38):
        for position, x, y in (("off-center", 96, 72), ("overlap", 305, 160)):
            image = np.full((360, 640, 3), 112, dtype=np.uint8)
            faces = place(image, single, [reference], x, y, width)
            add(f"smaller-{width}-{position}", image, faces, "Synthetic distant single face")

    for width, sample_id in ((26, "tiny-pair-overlap"), (32, "small-pair-overlap")):
        image = np.full((360, 640, 3), 112, dtype=np.uint8)
        faces = []
        for person_id, x in (("small-left", 289), ("small-right", 327)):
            face = dict(reference, person_id=person_id)
            faces.extend(place(image, single, [face], x, 160, width))
        add(sample_id, image, faces, "Synthetic adjacent small faces in tile overlap")

    if background is not None:
        dim = cv2.convertScaleAbs(read_photo(background), alpha=0.30)
        add("dim-textured-background", dim, [], "Dim textured background control")

    manifest = out / "extra-cases.json"
    manifest.write_text(json.dumps({"samples": samples}, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--background", type=Path, help="Existing textured negative sample to dim")
    args = parser.parse_args()
    print(build_fixtures(args.output_dir.resolve(), args.background))
