"""Run the fixed photo and camera acceptance check on a held-out manifest."""

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

from benchmarks.emotion.dataset import (
    CAMERA_FRAME_INTERVAL,
    CAMERA_LONG_EDGES,
    Annotation,
    Manifest,
    Sample,
    VideoSample,
)
from benchmarks.emotion.evaluate import add_model_options, evaluate_manifest, model_settings, rate
from benchmarks.emotion.review_errors import VIDEO_RULES, review_report
from deepface.models.demography.DemographyUtils import EMOTION_LABELS
from webapp.main import DEFAULT_YUNET_SCORE_THRESHOLD, SUPPORTED_DETECTORS, FaceDetectorSettings

MEDIA_KINDS = ("photo", "video")
TARGET_ACCURACY = 0.95


def annotation_batches(sample: Sample) -> list[list[Annotation] | None]:
    """按输入图或视频帧返回标注，保留缺少标注与空背景的区别。"""
    if isinstance(sample, VideoSample):
        return [frame.faces for frame in sample.frames] if sample.frames else [None]
    return [sample.faces]


def audit_dataset(manifest_path: Path, reference_paths: list[Path]) -> tuple[Manifest | None, dict]:
    """在正式验收前检查标签覆盖及人员、素材是否与参考集重叠。"""
    manifest_path = manifest_path.resolve()
    common_issues = []
    fingerprints: dict[Path, str | None] = {}

    def read_manifest(path):
        try:
            return Manifest.model_validate_json(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            common_issues.append(f"Cannot read manifest {path}: {error}")
            return None

    def media_hash(path):
        if path not in fingerprints:
            try:
                with path.open("rb") as file:
                    fingerprints[path] = file_digest(file, "sha256").hexdigest()
            except OSError:
                fingerprints[path] = None
        return fingerprints[path]

    manifest = read_manifest(manifest_path)
    if not reference_paths:
        common_issues.append("Provide the validation and any training manifests used to choose the configuration via --against.")

    reference_people, reference_hashes = set(), set()
    for path in (path.resolve() for path in reference_paths):
        reference = read_manifest(path)
        if reference is None:
            continue
        for sample in reference.samples:
            batches = annotation_batches(sample)
            if any(batch is None for batch in batches):
                common_issues.append(f"Missing person annotations for reference sample {sample.id} in {path}")
            reference_people.update(face.person_id for batch in batches for face in (batch or []))
            media_path = (path.parent / sample.path).resolve()
            digest = media_hash(media_path)
            if digest is None:
                common_issues.append(f"Cannot verify reference media {media_path}")
            else:
                reference_hashes.add(digest)

    by_media = {}
    for kind in MEDIA_KINDS:
        samples = [sample for sample in manifest.samples if sample.kind == kind] if manifest else []
        label_counts, scenes = Counter(), Counter(sample.scene for sample in samples)
        people_overlap, shared_media = set(), set()
        incomplete, missing_media = [], []
        duplicate_targets, fast_camera_samples = set(), []
        seen_photos = {}
        seen_segments = defaultdict(list)
        for sample in samples:
            batches = annotation_batches(sample)
            faces = [face for batch in batches for face in (batch or [])]
            # Each person contributes one target within each photo or stable video segment.
            labels = {(face.person_id, face.emotion) for face in faces if face.emotion is not None}
            label_counts.update(label for _, label in labels)
            people_overlap.update(face.person_id for face in faces if face.person_id in reference_people)
            if any(batch is None for batch in batches) or any(face.emotion is None for face in faces):
                incomplete.append(sample.id)
            if isinstance(sample, VideoSample) and sample.frames and any(
                right.time_s - left.time_s < CAMERA_FRAME_INTERVAL - 1e-6
                for left, right in zip(sample.frames, sample.frames[1:])
            ):
                fast_camera_samples.append(sample.id)
            media_path = (manifest_path.parent / sample.path).resolve()
            digest = media_hash(media_path)
            if digest is None:
                missing_media.append(sample.id)
                continue
            if digest in reference_hashes:
                shared_media.add(sample.id)

            if isinstance(sample, VideoSample):
                for person in {face.person_id for face in faces}:
                    segments = seen_segments[digest, person]
                    for start, end, other_id in segments:
                        if sample.start_s < end and start < sample.end_s:
                            duplicate_targets.update((sample.id, other_id))
                    segments.append((sample.start_s, sample.end_s, sample.id))
            else:
                original = seen_photos.setdefault(digest, sample.id)
                if original != sample.id:
                    duplicate_targets.update((sample.id, original))

        missing_classes = [label for label in EMOTION_LABELS if label_counts[label] == 0]
        ready = not (
            common_issues or missing_classes or incomplete or missing_media or people_overlap
            or shared_media or duplicate_targets or fast_camera_samples
        )
        by_media[kind] = {
            "ready": ready,
            "samples": len(samples),
            "scenes": dict(scenes),
            "labeled_targets_by_class": {label: label_counts[label] for label in EMOTION_LABELS},
            "missing_classes": missing_classes,
            "samples_with_incomplete_annotations": incomplete,
            "samples_with_unreadable_media": missing_media,
            "overlapping_people": sorted(people_overlap),
            "samples_reusing_reference_media": sorted(shared_media),
            "samples_with_duplicate_targets": sorted(duplicate_targets),
            "samples_exceeding_camera_rate": fast_camera_samples,
        }
    return manifest, {"issues": sorted(set(common_issues)), "by_media": by_media}


def summarize_acceptance(raw: dict, audit: dict, *, preview: bool, video_rule: str = "smoothed") -> dict:
    review = review_report(raw, video_rule=video_rule)
    output = {}
    for kind in MEDIA_KINDS:
        metrics, classified = raw["summary"][kind], review[kind]
        samples = [sample for sample in raw["samples"] if sample["kind"] == kind]
        complete = not classified["sample_errors"]
        accuracy = classified["end_to_end_accuracy"]
        outcomes = classified["outcomes"]
        status = "blocked"
        if complete and accuracy is not None:
            if preview:
                status = "preview"
            elif audit["by_media"][kind]["ready"]:
                status = "met" if accuracy >= TARGET_ACCURACY else "below_target"
        output[kind] = {
            "status": status,
            "sample_count": metrics["samples"],
            "sampled_inputs": metrics["inputs"],
            "scenes": dict(Counter(sample["scene"] for sample in samples)),
            "input_dimensions": sorted({
                (frame["image_width"], frame["image_height"])
                for sample in samples for frame in sample.get("frames", [])
            }),
            **classified,
            "coverage": rate(
                outcomes["correct"] + outcomes["wrong_expression"], classified["labeled_targets"], complete,
            ),
            "per_class_recall": {
                label: rate(counts["correct"], sum(counts.values()), complete)
                for label, counts in classified["by_class"].items()
            },
            "cpu_p50_ms": metrics["p50_ms"],
            "cpu_p95_ms": metrics["p95_ms"],
        }
    return output


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--against", action="append", type=Path, default=[], help="Reference manifest used during tuning")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--preview", action="store_true", help="Run diagnostic metrics without making an acceptance claim")
    parser.add_argument("--detector", choices=SUPPORTED_DETECTORS, default="opencv")
    parser.add_argument("--yunet-threshold", type=float, default=DEFAULT_YUNET_SCORE_THRESHOLD)
    parser.add_argument("--yunet-detect-before-align", action="store_true")
    parser.add_argument("--yunet-refine-input", action="store_true")
    add_model_options(parser)
    parser.add_argument("--video-rule", choices=VIDEO_RULES, default="smoothed")
    parser.add_argument("--camera-long-edge", type=int, choices=CAMERA_LONG_EDGES, default=CAMERA_LONG_EDGES[0])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.report.resolve() in {path.resolve() for path in [args.manifest, *args.against]}:
        parser.error("--report must be different from the input manifests")
    try:
        settings = FaceDetectorSettings(
            args.detector, args.yunet_threshold, args.yunet_detect_before_align, args.yunet_refine_input,
        )
    except ValueError as error:
        parser.error(str(error))

    manifest, audit = audit_dataset(args.manifest, args.against)
    report = {
        "status": "blocked",
        "target_accuracy": TARGET_ACCURACY,
        "manifest": str(args.manifest),
        "reference_manifests": [str(path) for path in args.against],
        "preview": args.preview,
        "configured_pipeline": {
            "detector": settings.backend,
            "yunet_score_threshold": settings.yunet_score_threshold if settings.backend == "yunet" else None,
            "yunet_detect_before_align": settings.detect_before_align,
            "yunet_refine_input": settings.refine_input,
            **model_settings(args.emotion_model, args.photo_emotion_model, args.camera_emotion_model),
            "camera_long_edge": args.camera_long_edge,
            "video_rule": args.video_rule,
        },
        "data_audit": audit,
        "results": {kind: {"status": "blocked"} for kind in MEDIA_KINDS},
    }
    selected = [sample for sample in manifest.samples
                if args.preview or audit["by_media"][sample.kind]["ready"]] if manifest else []
    if selected:
        try:
            raw = evaluate_manifest(
                Manifest(samples=selected), args.manifest.resolve().parent, settings=settings,
                emotion_model=args.emotion_model, photo_emotion_model=args.photo_emotion_model,
                camera_emotion_model=args.camera_emotion_model, repeats=args.repeats,
                camera_long_edge=args.camera_long_edge,
            )
            report["benchmark"] = raw
            report["results"] = summarize_acceptance(raw, audit, preview=args.preview, video_rule=args.video_rule)
            statuses = {result["status"] for result in report["results"].values()}
            if args.preview and not any(result["sample_errors"] for result in report["results"].values()):
                report["status"] = "preview"
            elif statuses == {"met"}:
                report["status"] = "met"
            elif "below_target" in statuses:
                report["status"] = "below_target"
        except FileNotFoundError as error:
            report["run_error"] = f"Required local file or program unavailable: {error}"
        except subprocess.CalledProcessError as error:
            report["run_error"] = error.stderr.strip() if error.stderr else str(error)
        except Exception as error:
            report["run_error"] = f"{type(error).__name__}: {error}"

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.report}: {report['status']}")
    return {"met": 0, "preview": 0, "below_target": 1, "blocked": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(cli())
