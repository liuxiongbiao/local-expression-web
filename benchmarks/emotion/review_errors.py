"""Attribute failures in completed photo and camera benchmark reports."""

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from benchmarks.emotion.camera_summary import summarize_report
from benchmarks.emotion.evaluate import rate
from deepface.models.demography.DemographyUtils import EMOTION_LABELS

OUTCOMES = ("correct", "missed", "wrong_expression", "undetermined")
VIDEO_RULES = ("smoothed", "camera-default")
DETECTION_FIELDS = (
    "detection_targets", "targets_detected", "missed_targets",
    "false_positive_boxes", "duplicate_boxes",
)


def review_targets(
    samples_and_targets: Iterable[tuple[dict[str, Any], list[dict[str, Any]]]],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """汇总带表情标注的人脸目标，位置专用样本仍可计入检测结果。"""
    labeled = [
        {
            "sample_id": sample["id"], "scene": sample["scene"],
            "person_id": target["person_id"], "expected": target["expected"],
            "predicted": target["predicted"], "outcome": target["outcome"],
        }
        for sample, targets in samples_and_targets
        for target in targets
        if target["expected"] is not None
    ]
    counts = Counter(case["outcome"] for case in labeled)
    by_class = {
        label: {
            outcome: sum(case["expected"] == label and case["outcome"] == outcome for case in labeled)
            for outcome in OUTCOMES
        }
        for label in EMOTION_LABELS
    }
    errors = metrics["sample_errors"]
    return {
        "sample_errors": errors,
        "detection": {field: metrics[field] for field in DETECTION_FIELDS},
        "labeled_targets": len(labeled),
        "labeled_people": len({case["person_id"] for case in labeled}),
        "outcomes": {outcome: counts[outcome] for outcome in OUTCOMES},
        "end_to_end_accuracy": rate(counts["correct"], len(labeled), errors == 0),
        "by_class": by_class,
        "errors": [case for case in labeled if case["outcome"] != "correct"],
    }


def review_report(report: dict[str, Any], *, video_rule: str = "smoothed") -> dict[str, Any]:
    """分别分析照片和视频错例，视频使用指定的显示规则回放。"""
    photos = [sample for sample in report["samples"] if sample["kind"] == "photo"]
    videos = [sample for sample in report["samples"] if sample["kind"] == "video"]
    clips = summarize_report(report)["rules"][video_rule]["clips"] if videos else []
    return {
        "settings": report["settings"],
        "photo": review_targets(
            ((sample, sample.get("targets", [])) for sample in photos), report["summary"]["photo"],
        ),
        "video": review_targets(
            ((sample, clip["people"]) for sample, clip in zip(videos, clips, strict=True)),
            report["summary"]["video"],
        ),
        "video_rule": video_rule,
        "input_errors": [
            {"sample_id": sample["id"], "scene": sample["scene"], "error": sample["error"]}
            for sample in report["samples"] if "error" in sample
        ],
    }


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--video-rule", choices=VIDEO_RULES, default="smoothed")
    args = parser.parse_args()
    reviews = []
    for path in args.results:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        try:
            reviews.append({"source": str(path), **review_report(raw, video_rule=args.video_rule)})
        except FileNotFoundError:
            parser.error("Node.js is required to replay the camera results.")
        except subprocess.CalledProcessError as error:
            parser.error(error.stderr.strip())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(reviews, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.report)
    return int(any(review["input_errors"] for review in reviews))


if __name__ == "__main__":
    raise SystemExit(cli())
