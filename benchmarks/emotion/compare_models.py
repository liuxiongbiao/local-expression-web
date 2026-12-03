"""Compare expression classifiers on the same detected, annotated face crops."""

import argparse
import json
import os
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from benchmarks.emotion.dataset import CAMERA_LONG_EDGES, Manifest, inputs
from benchmarks.emotion.evaluate import projected_references, rate
from benchmarks.emotion.make_regression import write_png
from benchmarks.emotion.metrics import FrameScore, TargetResult, iou, match_boxes, score_segment
from deepface.models.demography.DemographyUtils import EMOTION_LABELS
from deepface.modules import modeling
from deepface.modules.exceptions import FaceNotDetected
from webapp.emotion_models import MobileFaceNet, configure_inference, extract_aligned_faces
from webapp.face_crops import detect_then_align
from webapp.main import (
    DEFAULT_YUNET_SCORE_THRESHOLD,
    SUPPORTED_DETECTORS,
    FaceDetectorSettings,
    Region,
    classify_deepface_crop,
)
from webapp.onnx_expression import EXPRESSION_GRAPHS, OnnxExpression

BASELINE_MODELS = ("deepface", "mobilefacenet")
COMPARISON_MODELS = (*BASELINE_MODELS, *EXPRESSION_GRAPHS)
PREDICTION_LABELS = [*EMOTION_LABELS, "undetermined"]


def measure(
    predict: Callable[[np.ndarray], Mapping[str, Any]], crop: np.ndarray, repeats: int,
) -> tuple[Mapping[str, Any], list[float]]:
    """预热一次后计时，返回最后一次分类结果和各次耗时（毫秒）。"""
    predict(crop)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = predict(crop)
        times.append(round((perf_counter() - start) * 1000, 3))
    return result, times


def build_extractor(settings: FaceDetectorSettings) -> Callable[[np.ndarray], list[dict[str, Any]]]:
    """建立固定的裁图流程，让对照模型使用同一批人脸。"""
    if settings.backend == "yunet":
        os.environ["yunet_score_threshold"] = str(settings.yunet_score_threshold)
    if not settings.detect_before_align:
        return partial(extract_aligned_faces, detector_backend=settings.backend)

    detector = modeling.build_model(task="face_detector", model_name=settings.backend)

    def extract(image: np.ndarray) -> list[dict[str, Any]]:
        return [
            {"face": face.img, "facial_area": vars(face.facial_area)}
            for face in detect_then_align(detector, image, refine_input=settings.refine_input)
        ]

    return extract


def match_crops(sample, root: Path, extract, args) -> dict:
    frames = []
    for frame in inputs(sample, root, args.camera_long_edge):
        references = projected_references(frame)
        try:
            faces = extract(frame.image)
        except FaceNotDetected:
            faces = []
        regions = [Region.model_validate(face["facial_area"]) for face in faces]
        overlaps = [[iou(ref.region, region) for region in regions] for ref in references]
        matches = match_boxes(overlaps, args.iou)
        pairs = []
        for reference, prediction in sorted(matches.items()):
            expected = references[reference]
            pairs.append({
                "person_id": expected.person_id,
                "expected": expected.emotion,
                "region": regions[prediction].model_dump(),
                "iou": overlaps[reference][prediction],
                "crop": faces[prediction]["face"],
            })
        frames.append({
            "frame_index": frame.frame_index,
            "requested_time_s": frame.requested_time_s,
            "nominal_time_s": frame.nominal_time_s,
            "annotation_count": len(references) if frame.faces is not None else None,
            "pairs": pairs,
            "unmatched_person_ids": [ref.person_id for index, ref in enumerate(references) if index not in matches],
        })
    return {"id": sample.id, "scene": sample.scene, "kind": sample.kind, "frames": frames}


def archive_crops(sample: dict, root: Path) -> None:
    directory = root / "images"
    directory.mkdir(parents=True, exist_ok=True)
    for frame in sample["frames"]:
        for pair in frame["pairs"]:
            crop = pair.pop("crop")
            digest = sha256(crop.tobytes()).hexdigest()
            height, width = crop.shape[:2]
            path = directory / f"{width}x{height}-{digest}.png"
            write_png(path, crop)
            pair.update(crop_path=path.relative_to(root).as_posix(), crop_sha256=digest, crop_shape=list(crop.shape))


def read_archived_crop(pair: dict, root: Path) -> np.ndarray:
    path = root / pair["crop_path"]
    crop = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if crop is None or list(crop.shape) != pair["crop_shape"] or sha256(crop.tobytes()).hexdigest() != pair["crop_sha256"]:
        raise ValueError(f"Crop does not match the archive: {path}")
    return crop


def score_crops(sample: dict, root: Path, predictors: dict, repeats: int) -> dict:
    frames = sample["frames"]
    for frame in frames:
        for pair in frame["pairs"]:
            crop = pair.pop("crop") if "crop" in pair else read_archived_crop(pair, root)
            predictions = {}
            for model, predict in predictors.items():
                values, times = measure(predict, crop, repeats)
                predictions[model] = {**values, "classification_ms": times}
            pair["predictions"] = predictions

    targets = {}
    for model in predictors:
        frame_scores = [
            FrameScore([
                TargetResult(
                    pair["person_id"], pair["expected"], True, pair["predictions"][model]["dominant_emotion"],
                )
                for pair in frame["pairs"]
            ], [], [])
            for frame in frames
        ]
        scored = score_segment(frame_scores) if sample["kind"] == "video" else frame_scores[0].targets
        targets[model] = [target.as_report() for target in scored]
    return {**sample, "targets": targets}


def classification_metrics(predictions, complete: bool) -> dict:
    matrix = {expected: dict.fromkeys(PREDICTION_LABELS, 0) for expected in EMOTION_LABELS}
    for expected, predicted in predictions:
        if expected is not None:
            matrix[expected][predicted or "undetermined"] += 1
    counts = {label: sum(row.values()) for label, row in matrix.items()}
    total = sum(counts.values())
    correct = sum(matrix[label][label] for label in EMOTION_LABELS)
    return {
        "labeled_targets": total,
        "correct": correct,
        "conditional_accuracy": rate(correct, total, complete),
        "per_class": {
            label: {"support": counts[label], "recall": rate(matrix[label][label], counts[label], complete)}
            for label in EMOTION_LABELS
        },
        "confusion_matrix": matrix,
    }


def summarize_models(samples: list[dict], models=BASELINE_MODELS) -> dict:
    errors = sum("error" in sample for sample in samples)
    pairs = [pair for sample in samples for frame in sample.get("frames", []) for pair in frame["pairs"]]
    results = {}
    for model in models:
        targets = [target for sample in samples for target in sample.get("targets", {}).get(model, [])]
        metrics = classification_metrics(((t["expected"], t["predicted"]) for t in targets), errors == 0)
        per_crop = classification_metrics(
            ((pair["expected"], pair["predictions"][model]["dominant_emotion"]) for pair in pairs), errors == 0,
        )
        times = [elapsed for pair in pairs for elapsed in pair["predictions"][model]["classification_ms"]]
        results[model] = {
            **metrics,
            "sample_errors": errors,
            "paired_face_frames": len(pairs),
            "per_crop": per_crop,
            "p50_ms": round(float(np.median(times)), 2) if times else None,
            "p95_ms": round(float(np.percentile(times, 95)), 2) if times else None,
        }
    return results


def build_predictors(
    models: Iterable[str],
) -> dict[str, Callable[[np.ndarray], Mapping[str, Any]]]:
    """为每个选定模型保留独立会话，供所有归档裁图复用。"""
    predictors: dict[str, Callable[[np.ndarray], Mapping[str, Any]]] = {}
    for name in models:
        if name == "deepface":
            predictors[name] = classify_deepface_crop
        elif name == "mobilefacenet":
            mobile = MobileFaceNet()

            def classify(crop: np.ndarray) -> dict[str, Any]:
                result, alignment = mobile.predict(crop)
                return {**result, "alignment": alignment}

            predictors[name] = classify
        else:
            predictors[name] = OnnxExpression(name).classify
    return predictors


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--detector", default="yunet", choices=SUPPORTED_DETECTORS)
    parser.add_argument("--yunet-threshold", type=float, default=DEFAULT_YUNET_SCORE_THRESHOLD)
    parser.add_argument("--yunet-detect-before-align", action="store_true")
    parser.add_argument("--yunet-refine-input", action="store_true")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--camera-long-edge", type=int, choices=CAMERA_LONG_EDGES, default=CAMERA_LONG_EDGES[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=COMPARISON_MODELS, default=BASELINE_MODELS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-crops", action="store_true", help="Write the matched inputs once as a lossless PNG archive")
    mode.add_argument("--from-crops", action="store_true", help="Run classifiers on a previously exported crop archive")
    args = parser.parse_args()
    if args.repeats < 1 or not 0 < args.iou <= 1:
        parser.error("--repeats must be positive and --iou must be in (0, 1]")
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
    os.environ["DEEPFACE_ONNX_PROVIDERS"] = "cpu"
    configure_inference()
    predictors = {} if args.export_crops else build_predictors(dict.fromkeys(args.models))
    samples = []
    if args.from_crops:
        if len(args.manifests) != 1:
            parser.error("--from-crops takes one crop archive")
        path = args.manifests[0]
        archive = json.loads(path.read_text(encoding="utf-8-sig"))
        settings_report = {**archive["settings"], "crop_archive": str(path.resolve()),
                           "crop_archive_sha256": sha256(path.read_bytes()).hexdigest()}
        for sample in archive["samples"]:
            samples.append(sample if "error" in sample else score_crops(sample, path.parent, predictors, args.repeats))
    else:
        settings = FaceDetectorSettings(
            args.detector, args.yunet_threshold, args.yunet_detect_before_align, args.yunet_refine_input,
        )
        extract = build_extractor(settings)
        settings_report = {
            "detector": settings.backend, "yunet_score_threshold": settings.yunet_score_threshold,
            "yunet_detect_before_align": settings.detect_before_align, "yunet_refine_input": settings.refine_input,
            "match_iou": args.iou, "camera_long_edge": args.camera_long_edge, "provider": "cpu",
        }
        for path in args.manifests:
            manifest = Manifest.model_validate_json(path.read_text(encoding="utf-8-sig"))
            for sample in manifest.samples:
                try:
                    result = match_crops(sample, path.resolve().parent, extract, args)
                    if args.export_crops:
                        archive_crops(result, args.report.parent)
                    else:
                        result = score_crops(result, path.parent, predictors, args.repeats)
                except Exception as error:
                    result = {
                        "id": sample.id, "kind": sample.kind, "scene": sample.scene,
                        "error": f"{type(error).__name__}: {error}",
                    }
                samples.append({"manifest": str(path), **result})

    report = {"settings": settings_report, "samples": samples}
    if not args.export_crops:
        settings_report.update(repeats=args.repeats, warmups_per_crop=1)
        report["summary"] = {
            kind: summarize_models([sample for sample in samples if sample["kind"] == kind], predictors)
            for kind in ("photo", "video")
        }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    errors = sum("error" in sample for sample in samples)
    print(f"{args.report} ({len(samples)} samples, {errors} errors)")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(cli())
