"""Compare camera resolution, smoothing, and uncertainty rules on benchmark JSON reports."""

import argparse
import json
import subprocess
from pathlib import Path
from statistics import median
from typing import Any

from benchmarks.emotion.evaluate import rate
from benchmarks.emotion.metrics import FrameScore, TargetResult, score_segment


def summarize_clip(
    sample: dict[str, Any], replay: list[dict[str, Any]], rule: str,
) -> dict[str, Any]:
    """用已匹配的人脸计算单段视频的标签切换、可判定帧及片段得分。"""
    scores = []
    previous = {}
    switches, comparable, matched, decided = 0, 0, 0, 0
    display_changes, display_pairs, labeled_frames, correct_frames = 0, 0, 0, 0
    for frame, replayed in zip(sample.get("frames", []), replay, strict=True):
        # 回放复用原有的一对一人脸匹配。不同规则只比较显示结果。
        labels = replayed["labels"][rule]
        targets, current = [], {}
        for target in frame["targets"] or []:
            index = target["detection_index"]
            predicted = labels[index] if index is not None else None
            person = target["person_id"]
            targets.append(TargetResult(person, target["expected"], target["detected"], predicted))
            if target["expected"] is not None:
                labeled_frames += 1
                correct_frames += predicted == target["expected"]
            if index is not None:
                matched += 1
                current[person] = predicted
                decided += predicted is not None
        if not replayed["continuous"]:
            previous = {}
        shared = previous.keys() & current.keys()
        display_pairs += len(shared)
        display_changes += sum(previous[person] != current[person] for person in shared)
        decided_pairs = [
            person for person in shared if previous[person] is not None and current[person] is not None
        ]
        comparable += len(decided_pairs)
        switches += sum(previous[person] != current[person] for person in decided_pairs)
        previous = current
        scores.append(FrameScore(
            targets, frame["false_positive_indices"] or [], frame["duplicate_indices"] or [],
        ))

    return {
        "id": sample["id"],
        "matched_face_frames": matched,
        "decided_face_frames": decided,
        "comparable_label_pairs": comparable,
        "label_switches": switches,
        "display_changes": display_changes,
        "comparable_display_pairs": display_pairs,
        "labeled_face_frames": labeled_frames,
        "correct_face_frames": correct_frames,
        "people": [target.as_report() for target in score_segment(scores)],
    }


def summarize_report(report: dict[str, Any], *, timing_repeats: int = 0) -> dict[str, Any]:
    """用网页的 JavaScript 规则回放已采样的结果，再生成各规则的汇总。"""
    samples = [sample for sample in report["samples"] if sample["kind"] == "video"]
    replay = subprocess.run(
        ["node", str(Path(__file__).with_name("replay_camera.mjs")), str(timing_repeats)],
        input=json.dumps(samples), capture_output=True, text=True, encoding="utf-8", check=True,
    )
    predictions = json.loads(replay.stdout)
    frames = [frame for sample in samples for frame in sample.get("frames", [])]
    metrics = report["summary"]["video"]
    complete = metrics["sample_errors"] == 0
    rules = {}
    for rule, limits in predictions["rules"].items():
        clips = [
            summarize_clip(sample, replayed, rule)
            for sample, replayed in zip(samples, predictions["clips"], strict=True)
        ]
        totals = [
            person for clip in clips for person in clip["people"] if person["expected"] is not None
        ]
        correct = sum(person["outcome"] == "correct" for person in totals)
        decided = sum(person["predicted"] is not None for person in totals)
        rules[rule] = {
            "thresholds": limits,
            "labeled_targets": len(totals),
            "targets_correct": correct,
            "targets_decided": decided,
            "targets_undetermined": sum(person["outcome"] == "undetermined" for person in totals),
            "coverage": rate(decided, len(totals), complete),
            "end_to_end_accuracy": rate(correct, len(totals), complete),
            "label_switches": sum(clip["label_switches"] for clip in clips),
            "comparable_label_pairs": sum(clip["comparable_label_pairs"] for clip in clips),
            "decided_face_frames": sum(clip["decided_face_frames"] for clip in clips),
            "matched_face_frames": sum(clip["matched_face_frames"] for clip in clips),
            "display_changes": sum(clip["display_changes"] for clip in clips),
            "comparable_display_pairs": sum(clip["comparable_display_pairs"] for clip in clips),
            "labeled_face_frames": sum(clip["labeled_face_frames"] for clip in clips),
            "correct_face_frames": sum(clip["correct_face_frames"] for clip in clips),
            "processing_ms": predictions["processing"].get(rule),
            "clips": clips,
        }

    sizes = [frame["jpeg_bytes"] for frame in frames if frame.get("jpeg_bytes") is not None]
    return {
        "settings": report["settings"],
        "detection_summary": metrics,
        "capture_sizes": sorted({(frame["source_width"], frame["source_height"]) for frame in frames}),
        "upload_sizes": sorted({(frame["image_width"], frame["image_height"]) for frame in frames}),
        "median_jpeg_bytes": median(sizes) if sizes else None,
        "total_jpeg_bytes": sum(sizes) if sizes else None,
        "rules": rules,
        "score_details": [
            {"id": sample["id"], "frames": replayed}
            for sample, replayed in zip(samples, predictions["clips"], strict=True)
        ],
    }


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--timing-repeats", type=int, default=0, help="Extra timed JS runs per input frame and rule")
    args = parser.parse_args()
    if args.timing_repeats < 0:
        parser.error("--timing-repeats must be nonnegative")
    summaries = []
    for path in args.reports:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        try:
            summaries.append(summarize_report(report, timing_repeats=args.timing_repeats))
        except FileNotFoundError:
            parser.error("Node.js is required to replay the browser's camera smoothing.")
        except subprocess.CalledProcessError as error:
            parser.error(error.stderr.strip())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.report)


if __name__ == "__main__":
    cli()
