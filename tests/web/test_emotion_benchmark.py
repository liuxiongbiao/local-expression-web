"""Regression coverage for scoring decisions and video grouping."""

from pathlib import Path
from typing import get_args
from unittest import TestCase
from unittest.mock import patch

from pydantic import ValidationError

from benchmarks.emotion.camera_summary import summarize_clip
from benchmarks.emotion.dataset import Annotation, Manifest, VideoSample
from benchmarks.emotion.evaluate import evaluate_manifest, summarize
from benchmarks.emotion.metrics import match_boxes, score_frame, score_segment
from benchmarks.emotion.review_errors import review_report
from webapp.main import Emotion, FaceDetectorSettings, FaceEmotion


class BenchmarkTest(TestCase):
    def setUp(self):
        self.ref = Annotation.model_validate({
            "person_id": "example",
            "region": {"x": 10, "y": 10, "w": 40, "h": 40},
            "emotion": "happy",
        })

    def prediction(self, emotion="happy", x=10):
        return FaceEmotion.model_validate({
            "region": {"x": x, "y": 10, "w": 40, "h": 40},
            "dominant_emotion": emotion,
            "emotion": {label: 100 if label == emotion else 0 for label in get_args(Emotion)},
        })

    def test_split_benchmark_models_follow_sample_kind(self):
        manifest = Manifest.model_validate({"samples": [
            {"kind": "photo", "id": "first", "path": "a.png", "scene": "front"},
            {"kind": "video", "id": "second", "path": "b.avi", "scene": "camera", "start_s": 0, "end_s": 1},
            {"kind": "photo", "id": "third", "path": "c.png", "scene": "front"},
        ]})
        photo_analyze, camera_analyze = object(), object()
        with (
            patch("benchmarks.emotion.evaluate.warm_up_models", side_effect=[photo_analyze, camera_analyze]) as warm,
            patch("benchmarks.emotion.evaluate.evaluate_sample", side_effect=[
                {"id": sample.id, "kind": sample.kind} for sample in manifest.samples
            ]) as evaluate,
        ):
            report = evaluate_manifest(
                manifest, Path("."), settings=FaceDetectorSettings(), emotion_model="deepface",
                photo_emotion_model="enet_b2_7", camera_emotion_model="mobilefacenet",
            )
        self.assertEqual([args.args[1] for args in warm.call_args_list], ["enet_b2_7", "mobilefacenet"])
        self.assertEqual([args.args[2] for args in evaluate.call_args_list], [photo_analyze, camera_analyze, photo_analyze])
        self.assertIsNone(report["settings"]["emotion_model"])
        self.assertEqual(report["settings"]["photo_emotion_model"], "enet_b2_7")
        self.assertEqual(report["settings"]["camera_emotion_model"], "mobilefacenet")

    def test_matching_preserves_two_available_pairs(self):
        self.assertEqual(match_boxes([[0.81, 0.72], [0.8, 0.2]], 0.5), {0: 1, 1: 0})

    def test_duplicate_and_background_are_separate(self):
        score = score_frame([self.ref], [self.prediction("sad"), self.prediction(x=12), self.prediction(x=80)], 0.5)
        self.assertEqual(score.targets[0].outcome, "wrong_expression")
        self.assertEqual(score.duplicate_indices, [1])
        self.assertEqual(score.false_positive_indices, [2])

    def test_video_votes_once_and_missing_frames_count(self):
        frames = [
            score_frame([self.ref], [self.prediction()], 0.5),
            score_frame([self.ref], [self.prediction("sad")], 0.5),
            score_frame([self.ref], [], 0.5),
        ]
        self.assertEqual([target.outcome for target in score_segment(frames)], ["undetermined"])
        self.assertEqual([target.outcome for target in score_segment([frames[0], frames[0], frames[2]])], ["correct"])
        self.assertEqual([target.outcome for target in score_segment([frames[0], frames[2], frames[2]])], ["missed"])

    def test_camera_changes_include_uncertainty_and_reset_after_gaps(self):
        scored = score_frame([self.ref], [self.prediction()], 0.5)
        frame = {
            "targets": [target.as_report() for target in scored.targets],
            "false_positive_indices": [], "duplicate_indices": [],
        }
        sample = {"id": "trace", "frames": [frame] * 5}
        replay = [
            {"continuous": continuous, "labels": {"camera-default": [label]}}
            for continuous, label in [(False, "happy"), (True, None), (True, "sad"), (False, "happy"), (True, "sad")]
        ]
        summary = summarize_clip(sample, replay, "camera-default")
        self.assertEqual((summary["comparable_display_pairs"], summary["display_changes"]), (3, 3))
        self.assertEqual((summary["comparable_label_pairs"], summary["label_switches"]), (1, 1))
        self.assertEqual((summary["labeled_face_frames"], summary["correct_face_frames"]), (5, 2))

    def test_manifest_rejects_changing_labels_in_a_stable_segment(self):
        with self.assertRaisesRegex(ValidationError, "Unequal labels"):
            VideoSample.model_validate({
                "kind": "video", "id": "example", "path": "test.avi", "scene": "test",
                "start_s": 0, "end_s": 2,
                "frames": [
                    {"time_s": 0, "faces": [self.ref.model_dump()]},
                    {"time_s": 1, "faces": [self.ref.model_copy(update={"emotion": "sad"}).model_dump()]},
                ],
            })

    def test_no_label_and_input_errors_do_not_produce_accuracy(self):
        no_labels = summarize([])
        self.assertIsNone(no_labels["end_to_end_accuracy"])
        known = score_frame([self.ref], [self.prediction()], 0.5).targets[0].as_report()
        partial = summarize([{"targets": [known]}, {"error": "File missing"}])
        self.assertEqual(partial["expressions_correct"], 1)
        self.assertIsNone(partial["end_to_end_accuracy"])

    def test_error_review_counts_classification_and_detection_separately(self):
        cases = [
            ("wrong", self.ref, [self.prediction("sad")]),
            ("missed", self.ref, []),
            ("geometry-only", self.ref.model_copy(update={"emotion": None}), []),
        ]
        samples = []
        for name, reference, predictions in cases:
            score = score_frame([reference], predictions, 0.5)
            samples.append({
                "id": name, "scene": "test", "kind": "photo",
                "targets": [target.as_report() for target in score.targets],
            })
        report = {"settings": {}, "samples": samples, "summary": {"photo": summarize(samples), "video": summarize([])}}
        reviewed = review_report(report)
        self.assertEqual(reviewed["photo"]["outcomes"], {"correct": 0, "missed": 1, "wrong_expression": 1, "undetermined": 0})
        self.assertEqual(reviewed["photo"]["detection"]["missed_targets"], 2)
        self.assertEqual([case["sample_id"] for case in reviewed["photo"]["errors"]], ["wrong", "missed"])
        self.assertEqual(reviewed["photo"]["labeled_people"], 1)
        self.assertIsNone(reviewed["video"]["end_to_end_accuracy"])

    def test_model_runtime_error_in_one_sample_preserves_other_samples(self):
        manifest = Manifest.model_validate({"samples": [
            {"id": sample, "kind": "photo", "path": f"{sample}.jpg", "scene": "test", "faces": []}
            for sample in ("bad", "good")
        ]})
        successful = {"id": "good", "kind": "photo", "scene": "test", "frames": [], "targets": []}
        with (
            patch("benchmarks.emotion.evaluate.warm_up_models"),
            patch("benchmarks.emotion.evaluate.evaluate_sample", side_effect=[RuntimeError("inference failed"), successful]),
        ):
            report = evaluate_manifest(manifest, Path("."), settings=FaceDetectorSettings(), emotion_model="deepface")
        self.assertEqual(report["summary"]["photo"]["sample_errors"], 1)
        self.assertIn("inference failed", report["samples"][0]["error"])
        self.assertEqual(report["samples"][1], successful)
