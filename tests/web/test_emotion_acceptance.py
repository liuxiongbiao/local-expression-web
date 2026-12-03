"""Check acceptance readiness and scoring without running the models."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from benchmarks.emotion.accept import audit_dataset, summarize_acceptance
from benchmarks.emotion.evaluate import summarize
from benchmarks.emotion.metrics import TargetResult
from deepface.models.demography.DemographyUtils import EMOTION_LABELS


def annotation(person_id, emotion="happy"):
    return {"person_id": person_id, "region": {"x": 1, "y": 2, "w": 3, "h": 4}, "emotion": emotion}


def photo(sample_id, filename, faces):
    return {"kind": "photo", "id": sample_id, "path": filename, "scene": "normal light", "faces": faces}


class AcceptanceTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write_manifest(self, filename, samples):
        path = self.root / filename
        path.write_text(json.dumps({"samples": samples}), encoding="utf-8")
        return path

    def test_person_overlap_across_media_and_renamed_media_are_detected(self):
        (self.root / "reference.png").write_bytes(b"same image")
        (self.root / "copied.png").write_bytes(b"same image")
        (self.root / "shot.avi").write_bytes(b"other media")
        reference = self.write_manifest("validation.json", [
            photo("reference", "reference.png", [annotation("known")]),
        ])
        renamed_faces = [annotation(f"new-{index}", label) for index, label in enumerate(EMOTION_LABELS)]
        camera_faces = [annotation("known" if index == 0 else f"camera-{index}", label)
                        for index, label in enumerate(EMOTION_LABELS)]
        manifest = self.write_manifest("acceptance.json", [
            photo("copy", "copied.png", renamed_faces),
            {
                "kind": "video", "id": "shot", "path": "shot.avi", "scene": "camera",
                "start_s": 0, "end_s": 1,
                "frames": [{"time_s": 0, "faces": camera_faces}],
            },
        ])
        _, audit = audit_dataset(manifest, [reference])
        self.assertEqual(audit["by_media"]["photo"]["samples_reusing_reference_media"], ["copy"])
        self.assertEqual(audit["by_media"]["video"]["overlapping_people"], ["known"])
        self.assertEqual(audit["by_media"]["photo"]["missing_classes"], [])
        self.assertEqual(audit["by_media"]["video"]["missing_classes"], [])
        self.assertFalse(audit["by_media"]["photo"]["ready"])
        self.assertFalse(audit["by_media"]["video"]["ready"])

    def test_all_seven_labels_are_needed_and_annotated_background_is_valid(self):
        (self.root / "reference.png").write_bytes(b"reference")
        (self.root / "shot.png").write_bytes(b"new sample")
        (self.root / "empty.png").write_bytes(b"negative")
        reference = self.write_manifest("validation.json", [
            photo("ref", "reference.png", [annotation("known")]),
        ])
        faces = [annotation(f"new-{index}", label) for index, label in enumerate(EMOTION_LABELS)]
        manifest = self.write_manifest("acceptance.json", [
            photo("group", "shot.png", faces), photo("background", "empty.png", []),
        ])
        _, audit = audit_dataset(manifest, [reference])
        self.assertTrue(audit["by_media"]["photo"]["ready"])
        self.assertEqual(audit["by_media"]["video"]["missing_classes"], EMOTION_LABELS)
        faces[-1]["emotion"] = None
        self.write_manifest("acceptance.json", [photo("group", "shot.png", faces)])
        _, audit = audit_dataset(manifest, [reference])
        self.assertEqual(audit["by_media"]["photo"]["samples_with_incomplete_annotations"], ["group"])
        self.assertFalse(audit["by_media"]["photo"]["ready"])

    def test_reused_photo_and_overlapping_camera_targets_are_recorded(self):
        (self.root / "validation.png").write_bytes(b"validation")
        (self.root / "photo.png").write_bytes(b"acceptance photo")
        (self.root / "copy.png").write_bytes(b"acceptance photo")
        (self.root / "clip.avi").write_bytes(b"recording")
        reference = self.write_manifest("validation.json", [
            photo("validation", "validation.png", [annotation("other")]),
        ])
        faces = [annotation(f"person-{index}", label) for index, label in enumerate(EMOTION_LABELS)]
        segments = [
            {
                "kind": "video", "id": name, "path": "clip.avi", "scene": "camera",
                "start_s": start, "end_s": start + 1,
                "frames": [{"time_s": start, "faces": faces}],
            }
            for name, start in (("first", 0), ("overlap", 0.5), ("separate", 1.5))
        ]
        manifest = self.write_manifest("acceptance.json", [
            photo("original", "photo.png", faces), photo("copy", "copy.png", faces), *segments,
        ])
        _, audit = audit_dataset(manifest, [reference])
        photos, videos = audit["by_media"]["photo"], audit["by_media"]["video"]
        self.assertFalse(photos["ready"])
        self.assertFalse(videos["ready"])
        self.assertEqual(photos["samples_with_duplicate_targets"], ["copy", "original"])
        self.assertEqual(videos["samples_with_duplicate_targets"], ["first", "overlap"])

    def test_camera_annotations_cannot_exceed_live_sampling_rate(self):
        (self.root / "validation.png").write_bytes(b"validation")
        (self.root / "clip.avi").write_bytes(b"recording")
        reference = self.write_manifest("validation.json", [
            photo("validation", "validation.png", [annotation("other")]),
        ])
        faces = [annotation(f"person-{index}", label) for index, label in enumerate(EMOTION_LABELS)]
        manifest = self.write_manifest("acceptance.json", [{
            "kind": "video", "id": "fast", "path": "clip.avi", "scene": "camera",
            "start_s": 0, "end_s": 1,
            "frames": [{"time_s": time, "faces": faces} for time in (0, 0.1)],
        }])
        _, audit = audit_dataset(manifest, [reference])
        video = audit["by_media"]["video"]
        self.assertFalse(video["ready"])
        self.assertEqual(video["samples_exceeding_camera_rate"], ["fast"])

    def test_accuracy_threshold_includes_missed_and_undetermined_targets(self):
        targets = [TargetResult("p", "happy", True, "happy").as_report() for _ in range(19)]
        targets.append(TargetResult("p", "happy", False, None).as_report())
        samples = [{"id": "test", "kind": "photo", "scene": "front", "targets": targets}]
        raw = {"settings": {}, "samples": samples, "summary": {"photo": summarize(samples), "video": summarize([])}}
        audit = {"by_media": {"photo": {"ready": True}, "video": {"ready": False}}}
        result = summarize_acceptance(raw, audit, preview=False)["photo"]
        self.assertEqual(result["status"], "met")
        self.assertEqual(result["end_to_end_accuracy"], 0.95)
        self.assertEqual(result["outcomes"]["missed"], 1)

        targets[0] = TargetResult("p", "happy", True, None).as_report()
        raw["summary"]["photo"] = summarize(samples)
        result = summarize_acceptance(raw, audit, preview=False)["photo"]
        self.assertEqual(result["status"], "below_target")
        self.assertEqual(result["end_to_end_accuracy"], 0.90)
        self.assertEqual(result["coverage"], 0.90)
        self.assertEqual(result["outcomes"]["undetermined"], 1)
        self.assertEqual(summarize_acceptance(raw, audit, preview=True)["photo"]["status"], "preview")

    def test_acceptance_can_score_the_web_camera_rule(self):
        raw_target = TargetResult("p", "happy", True, "happy").as_report()
        uncertain_target = TargetResult("p", "happy", True, None).as_report()
        samples = [{"id": "clip", "kind": "video", "scene": "camera", "targets": [raw_target]}]
        raw = {"settings": {}, "samples": samples, "summary": {"photo": summarize([]), "video": summarize(samples)}}
        audit = {"by_media": {"photo": {"ready": False}, "video": {"ready": True}}}
        replay = {"rules": {
            "smoothed": {"clips": [{"people": [raw_target]}]},
            "camera-default": {"clips": [{"people": [uncertain_target]}]},
        }}
        with patch("benchmarks.emotion.review_errors.summarize_report", return_value=replay):
            before = summarize_acceptance(raw, audit, preview=False)["video"]
            current = summarize_acceptance(raw, audit, preview=False, video_rule="camera-default")["video"]
        self.assertEqual(before["status"], "met")
        self.assertEqual(current["status"], "below_target")
        self.assertEqual(current["outcomes"]["undetermined"], 1)
        self.assertEqual(current["end_to_end_accuracy"], 0)
