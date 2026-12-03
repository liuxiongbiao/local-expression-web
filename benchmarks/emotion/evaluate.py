"""Run the production emotion pipeline on a local sample manifest."""

import argparse
import json
import os
import platform
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from benchmarks.emotion.dataset import (
    CAMERA_FRAME_INTERVAL,
    CAMERA_JPEG_QUALITY,
    CAMERA_LONG_EDGES,
    Annotation,
    InputFrame,
    Manifest,
    Sample,
    VideoSample,
    inputs,
)
from benchmarks.emotion.metrics import score_frame, score_segment
from deepface.models.demography.DemographyUtils import EMOTION_LABELS
from webapp.emotion_models import SUPPORTED_EMOTION_MODELS
from webapp.main import (
    DEFAULT_YUNET_SCORE_THRESHOLD,
    SUPPORTED_DETECTORS,
    FaceDetectorSettings,
    predict_faces,
    warm_up_models,
)


def projected_references(frame: InputFrame) -> list[Annotation]:
    """将原图标注投影到实际送入推理的像素坐标系。"""
    height, width = frame.image.shape[:2]
    references = []
    for face in frame.faces or []:
        box = face.region
        if box.x + box.w > frame.source_width or box.y + box.h > frame.source_height:
            raise ValueError(f"Annotated box for {face.person_id} lies outside the decoded image")
        left = min(width - 1, round(box.x * width / frame.source_width))
        top = min(height - 1, round(box.y * height / frame.source_height))
        right = max(left + 1, round((box.x + box.w) * width / frame.source_width))
        bottom = max(top + 1, round((box.y + box.h) * height / frame.source_height))
        references.append(face.model_copy(update={
            "region": box.model_copy(update={
                "x": left, "y": top, "w": right - left, "h": bottom - top,
            })
        }))
    return references


def evaluate_sample(
    sample: Sample, root: Path, analyze: Callable[..., Any], repeats: int,
    threshold: float, camera_long_edge: int,
) -> dict[str, Any]:
    """按帧记录匹配结果及耗时，再按照片或视频片段汇总。"""
    records, scores = [], []
    stream = inputs(sample, root, camera_long_edge)
    try:
        for frame in stream:
            references = projected_references(frame)
            predict_faces(analyze, frame.image)  # 每个输入先预热一次，这次不计入耗时。
            durations = []
            for _ in range(repeats):
                started = perf_counter()
                faces = predict_faces(analyze, frame.image)
                durations.append(round((perf_counter() - started) * 1000, 3))
            score = score_frame(references, faces, threshold) if frame.faces is not None else None
            if score is not None:
                scores.append(score)
            height, width = frame.image.shape[:2]
            records.append({
                "frame_index": frame.frame_index,
                "requested_time_s": frame.requested_time_s,
                "nominal_time_s": frame.nominal_time_s,
                "source_width": frame.source_width,
                "source_height": frame.source_height,
                "image_width": width,
                "image_height": height,
                "jpeg_bytes": frame.jpeg_bytes,
                "inference_ms": durations,
                "detections": [face.model_dump(mode="json") for face in faces],
                "annotations": [face.model_dump(mode="json") for face in references] if score is not None else None,
                "targets": [target.as_report() for target in score.targets] if score is not None else None,
                "false_positive_indices": score.false_positive_indices if score is not None else None,
                "duplicate_indices": score.duplicate_indices if score is not None else None,
            })
    finally:
        stream.close()
    if not records:
        raise ValueError("No decodable frames in sample")

    if isinstance(sample, VideoSample):
        targets = score_segment(scores)
    else:
        targets = scores[0].targets if scores else []
    return {
        "id": sample.id,
        "kind": sample.kind,
        "scene": sample.scene,
        "targets": [target.as_report() for target in targets],
        "frames": records,
    }


def rate(numerator: int, denominator: int, complete: bool) -> float | None:
    return numerator / denominator if denominator and complete else None


def summarize(samples: list[dict]) -> dict:
    errors = sum("error" in sample for sample in samples)
    complete = errors == 0
    frames = [frame for sample in samples for frame in sample.get("frames", [])]
    annotated = [frame for frame in frames if frame["annotations"] is not None]
    negatives = [frame for frame in annotated if not frame["annotations"]]
    targets = [target for sample in samples for target in sample.get("targets", [])]
    labeled = [target for target in targets if target["expected"] is not None]
    cases = Counter(target["outcome"] for target in labeled)
    timings = [elapsed for frame in frames for elapsed in frame["inference_ms"]]
    per_class = {}
    for label in EMOTION_LABELS:
        expectation = [target for target in labeled if target["expected"] == label]
        correct = sum(target["outcome"] == "correct" for target in expectation)
        per_class[label] = {"total": len(expectation), "correct": correct,
                            "recall": rate(correct, len(expectation), complete)}
    return {
        "samples": len(samples),
        "sample_errors": errors,
        "inputs": len(frames),
        "annotated_inputs": len(annotated),
        "annotated_negative_inputs": len(negatives),
        "background_false_positive_inputs": sum(bool(frame["false_positive_indices"]) for frame in negatives),
        "background_false_positive_rate": rate(
            sum(bool(frame["false_positive_indices"]) for frame in negatives), len(negatives), complete
        ),
        "false_positive_boxes": sum(len(frame["false_positive_indices"]) for frame in annotated),
        "duplicate_boxes": sum(len(frame["duplicate_indices"]) for frame in annotated),
        "detection_targets": len(targets),
        "targets_detected": sum(target["detected"] for target in targets),
        "missed_targets": sum(not target["detected"] for target in targets),
        "expression_targets": len(labeled),
        "expressions_correct": cases["correct"],
        "expressions_wrong": cases["wrong_expression"],
        "expressions_undetermined": cases["undetermined"],
        "end_to_end_accuracy": rate(cases["correct"], len(labeled), complete),
        "per_class": per_class,
        "timed_inferences": len(timings),
        "p50_ms": round(float(np.median(timings)), 2) if timings else None,
        "p95_ms": round(float(np.percentile(timings, 95)), 2) if timings else None,
    }


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--emotion-model", choices=SUPPORTED_EMOTION_MODELS, default="deepface",
                        help="Shared fallback model for photos and camera frames")
    parser.add_argument("--photo-emotion-model", choices=SUPPORTED_EMOTION_MODELS)
    parser.add_argument("--camera-emotion-model", choices=SUPPORTED_EMOTION_MODELS)


def model_settings(
    emotion_model: str, photo_emotion_model: str | None, camera_emotion_model: str | None,
) -> dict[str, str | None]:
    photo_model = photo_emotion_model or emotion_model
    camera_model = camera_emotion_model or emotion_model
    return {
        "emotion_model": photo_model if photo_model == camera_model else None,
        "photo_emotion_model": photo_model,
        "camera_emotion_model": camera_model,
    }


def evaluate_manifest(
    manifest: Manifest, root: Path, *, settings: FaceDetectorSettings, emotion_model: str,
    photo_emotion_model: str | None = None, camera_emotion_model: str | None = None,
    repeats: int = 3, match_iou: float = 0.5, camera_long_edge: int = CAMERA_LONG_EDGES[0],
) -> dict[str, Any]:
    """在固定的 CPU 配置下运行已有推理流程，分别统计照片与摄像头指标。"""
    os.environ["DEEPFACE_BACKEND_ENGINE"] = "onnx"
    os.environ["DEEPFACE_ONNX_PROVIDERS"] = "cpu"
    model_config = model_settings(emotion_model, photo_emotion_model, camera_emotion_model)
    models = {
        "photo": model_config["photo_emotion_model"],
        "video": model_config["camera_emotion_model"],
    }
    needed_models = dict.fromkeys(models[sample.kind] for sample in manifest.samples)
    analyzers = {model: warm_up_models(settings, model) for model in needed_models}
    samples = []
    for sample in manifest.samples:
        try:
            samples.append(evaluate_sample(
                sample, root, analyzers[models[sample.kind]], repeats, match_iou, camera_long_edge,
            ))
        except Exception as error:
            samples.append({
                "id": sample.id, "kind": sample.kind, "scene": sample.scene,
                "error": f"{type(error).__name__}: {error}",
            })
    return {
        "settings": {
            "detector": settings.backend,
            "yunet_score_threshold": settings.yunet_score_threshold if settings.backend == "yunet" else None,
            "yunet_detect_before_align": settings.detect_before_align,
            "yunet_refine_input": settings.refine_input,
            **model_config,
            "backend": "onnx",
            "providers": "cpu",
            "repeats": repeats,
            "warmups_per_input": 1,
            "match_iou": match_iou,
            "camera_long_edge": camera_long_edge,
            "camera_jpeg_quality": CAMERA_JPEG_QUALITY,
            "camera_frame_interval_s": CAMERA_FRAME_INTERVAL,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "opencv": cv2.__version__,
        },
        "summary": {
            kind: summarize([sample for sample in samples if sample["kind"] == kind])
            for kind in ("photo", "video")
        },
        "samples": samples,
    }


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--detector", choices=SUPPORTED_DETECTORS, default="opencv")
    parser.add_argument("--yunet-threshold", type=float, default=DEFAULT_YUNET_SCORE_THRESHOLD)
    parser.add_argument("--yunet-detect-before-align", action="store_true")
    parser.add_argument("--yunet-refine-input", action="store_true")
    add_model_options(parser)
    parser.add_argument("--camera-long-edge", type=int, choices=CAMERA_LONG_EDGES, default=CAMERA_LONG_EDGES[0])
    args = parser.parse_args()
    if args.repeats < 1 or not 0 < args.iou <= 1:
        parser.error("--repeats must be positive and --iou must be in (0, 1]")
    try:
        settings = FaceDetectorSettings(
            args.detector, args.yunet_threshold, args.yunet_detect_before_align, args.yunet_refine_input,
        )
    except ValueError as error:
        parser.error(str(error))
    manifest = Manifest.model_validate_json(args.manifest.read_text(encoding="utf-8-sig"))
    report = evaluate_manifest(
        manifest, args.manifest.resolve().parent, settings=settings, emotion_model=args.emotion_model,
        photo_emotion_model=args.photo_emotion_model, camera_emotion_model=args.camera_emotion_model,
        repeats=args.repeats, match_iou=args.iou, camera_long_edge=args.camera_long_edge,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    errors = sum("error" in sample for sample in report["samples"])
    print(f"Report: {args.report} ({len(report['samples'])} samples, {errors} errors)")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(cli())
