"""Compare how much of a reference face box the two crop paths retain."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from benchmarks.emotion.dataset import Manifest, inputs
from benchmarks.emotion.evaluate import projected_references
from benchmarks.emotion.metrics import iou
from deepface.models.face_detection.onnx.YuNet import YuNetClient
from webapp.face_crops import align_face_crop, clip_regions
from webapp.main import DEFAULT_YUNET_SCORE_THRESHOLD


def retained_fraction(image, reference, region, *, refined: bool) -> float:
    # The mask excludes the outermost pixels so edge replication cannot copy reference pixels.
    height, width = image.shape[:2]
    x1, y1 = max(1, reference.x), max(1, reference.y)
    x2, y2 = min(width - 1, reference.x + reference.w), min(height - 1, reference.y + reference.h)
    mask = np.zeros_like(image)
    mask[y1:y2, x1:x2] = 255
    reference_pixels = max(0, x2 - x1) * max(0, y2 - y1)
    if not reference_pixels:
        raise ValueError("Reference box contains no interior pixels")
    crop = align_face_crop(mask, region, refine_input=refined)
    covered_pixels = np.count_nonzero(crop.img[:, :, 0] > 127)
    return min(1.0, covered_pixels / reference_pixels)


def comparison_row(before: np.ndarray, after: np.ndarray, caption: str, fractions: tuple[float, float]) -> np.ndarray:
    row = np.full((240, 520, 3), 25, dtype=np.uint8)
    scale = min(244 / max(before.shape[1], after.shape[1]), 196 / max(before.shape[0], after.shape[0]), 1.5)
    cv2.putText(row, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    for index, (crop, fraction) in enumerate(zip((before, after), fractions, strict=True)):
        fitted = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        height, width = fitted.shape[:2]
        x = index * 260 + (260 - width) // 2
        y = 26 + (196 - height) // 2
        row[y:y + height, x:x + width] = fitted
        mode = "Baseline" if index == 0 else "Refined"
        cv2.putText(row, f"{mode} {fraction:.1%}", (index * 260 + 8, 233),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    return row


def run(manifest_path: Path, sample_ids: list[str], report_path: Path, sheet_path: Path | None) -> None:
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8-sig"))
    samples = {sample.id: sample for sample in manifest.samples}
    if missing := set(sample_ids) - samples.keys():
        raise ValueError(f"Samples missing from the manifest: {', '.join(sorted(missing))}")
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
    os.environ["DEEPFACE_ONNX_PROVIDERS"] = "cpu"
    os.environ["yunet_score_threshold"] = str(DEFAULT_YUNET_SCORE_THRESHOLD)
    detector = YuNetClient()
    results, rows = {}, []
    for sample_id in sample_ids:
        selected, frames = [], []
        for frame in inputs(samples[sample_id], manifest_path.parent):
            references = projected_references(frame)
            height, width = frame.image.shape[:2]
            regions = clip_regions(detector.detect_faces(frame.image), width, height)
            if len(references) != 1 or len(regions) != 1 or iou(references[0].region, regions[0]) < 0.5:
                continue
            reference, region = references[0].region, regions[0]
            before = retained_fraction(frame.image, reference, region, refined=False)
            after = retained_fraction(frame.image, reference, region, refined=True)
            frames.append({"time_s": frame.requested_time_s, "baseline_coverage": before, "refined_coverage": after})
            if sheet_path is not None:
                previous_crop = align_face_crop(frame.image, region).img
                refined_crop = align_face_crop(frame.image, region, refine_input=True).img
                caption = sample_id if frame.requested_time_s is None else f"{sample_id} at {frame.requested_time_s:g}s"
                selected.append(comparison_row(previous_crop, refined_crop, caption, (before, after)))
        if not frames:
            raise ValueError(f"No singly matched face in {sample_id}")
        results[sample_id] = {
            "frames": frames,
            "baseline_median": median(frame["baseline_coverage"] for frame in frames),
            "refined_median": median(frame["refined_coverage"] for frame in frames),
        }
        if selected:
            rows.append(selected[len(selected) // 2])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if sheet_path is not None:
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(sheet_path), np.vstack(rows)):
            raise OSError(f"Could not save the crop comparison: {sheet_path}")
    print(report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--sample-id", action="append", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    run(args.manifest.resolve(), args.sample_id, args.report, args.sheet)
