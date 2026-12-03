"""One-to-one box matching and segment-level scoring."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from benchmarks.emotion.dataset import Annotation
from webapp.main import FaceEmotion, Region


def iou(left: Region, right: Region) -> float:
    """计算两个像素矩形的交集面积除以并集面积。"""
    width = max(0, min(left.x + left.w, right.x + right.w) - max(left.x, right.x))
    height = max(0, min(left.y + left.h, right.y + right.h) - max(left.y, right.y))
    intersection = width * height
    union = left.w * left.h + right.w * right.h - intersection
    return intersection / union if union else 0.0


def match_boxes(overlaps: list[list[float]], threshold: float) -> dict[int, int]:
    """将满足 IoU 阈值的检测框和标注一对一匹配。"""
    candidates = [
        [
            index for index in sorted(range(len(row)), key=row.__getitem__, reverse=True)
            if row[index] >= threshold
        ]
        for row in overlaps
    ]
    owners: dict[int, int] = {}

    def assign(reference: int, visited: set[int]) -> bool:
        for detection in candidates[reference]:
            if detection in visited:
                continue
            visited.add(detection)
            if detection not in owners or assign(owners[detection], visited):
                owners[detection] = reference
                return True
        return False

    # 优先分配候选少的标注，同时允许重新分配以尽量匹配所有人脸。
    for index in sorted(range(len(candidates)), key=lambda i: len(candidates[i])):
        assign(index, set())
    return {reference: detection for detection, reference in owners.items()}


@dataclass
class TargetResult:
    person_id: str
    expected: str | None
    detected: bool
    predicted: str | None
    detection_index: int | None = None
    iou: float | None = None

    @property
    def outcome(self) -> str:
        if not self.detected:
            return "missed"
        if self.expected is None:
            return "unlabeled_expression"
        if self.predicted is None:
            return "undetermined"
        return "correct" if self.expected == self.predicted else "wrong_expression"

    def as_report(self) -> dict:
        return {
            "person_id": self.person_id,
            "expected": self.expected,
            "detected": self.detected,
            "predicted": self.predicted,
            "detection_index": self.detection_index,
            "iou": self.iou,
            "outcome": self.outcome,
        }


@dataclass
class FrameScore:
    targets: list[TargetResult]
    false_positive_indices: list[int]
    duplicate_indices: list[int]


def score_frame(
    references: list[Annotation], detections: list[FaceEmotion], threshold: float,
) -> FrameScore:
    """记录帧级识别结果，并区分重复框和额外误检。"""
    overlaps = [[iou(face.region, detection.region) for detection in detections] for face in references]
    matched = match_boxes(overlaps, threshold)
    targets = []
    for index, face in enumerate(references):
        detected = matched.get(index)
        targets.append(TargetResult(
            face.person_id,
            face.emotion,
            detected is not None,
            detections[detected].dominant_emotion if detected is not None else None,
            detected,
            overlaps[index][detected] if detected is not None else None,
        ))

    used = set(matched.values())
    false_positives, duplicates = [], []
    for index in range(len(detections)):
        if index in used:
            continue
        destination = duplicates if any(row[index] >= threshold for row in overlaps) else false_positives
        destination.append(index)
    return FrameScore(targets, false_positives, duplicates)


def score_segment(scores: list[FrameScore]) -> list[TargetResult]:
    """每个片段中同一人计一次，按严格多数判断定位和表情。"""
    by_person: dict[str, list[TargetResult]] = defaultdict(list)
    for score in scores:
        for target in score.targets:
            by_person[target.person_id].append(target)

    results = []
    for person_id, frames in by_person.items():
        expected = next((frame.expected for frame in frames if frame.expected is not None), None)
        majority = len(frames) // 2 + 1
        detected = sum(frame.detected for frame in frames) >= majority
        votes = Counter(frame.predicted for frame in frames if frame.predicted is not None)
        predicted = next((label for label, count in votes.items() if count >= majority), None)
        results.append(TargetResult(person_id, expected, detected, predicted))
    return results
