"""Verify that YuNet locates faces before the original-region crops are aligned."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from deepface.models.Detector import FacialAreaRegion
from webapp.face_crops import align_face_crop, detect_then_align
from webapp.main import FaceDetectorSettings, predict_faces, warm_up_models


def response():
    return {
        "region": {"x": 0, "y": 0, "w": 10, "h": 10},
        "dominant_emotion": "happy",
        "emotion": {"angry": 0, "disgust": 0, "fear": 0, "happy": 100, "sad": 0, "surprise": 0, "neutral": 0},
    }


class YuNetAlignmentTest(TestCase):
    def setUp(self):
        self.source = np.full((72, 120, 3), 120, dtype=np.uint8)
        self.area = FacialAreaRegion(x=-3, y=5, w=35, h=40, left_eye=(25, 20), right_eye=(7, 15))

    def test_detects_original_frame_and_keeps_edge_coordinates_after_local_alignment(self):
        detector = Mock()
        detector.detect_faces.return_value = [
            self.area, FacialAreaRegion(x=135, y=10, w=10, h=10),
        ]
        face, = list(detect_then_align(detector, self.source))
        self.assertIs(detector.detect_faces.call_args.args[0], self.source)
        self.assertEqual((face.facial_area.x, face.facial_area.y), (0, 5))
        self.assertEqual((face.facial_area.w, face.facial_area.h), (32, 40))
        self.assertGreater(face.img.size, 0)

    def test_a_side_that_vanishes_at_yunet_resolution_has_no_faces(self):
        detector = Mock()
        self.assertEqual(list(detect_then_align(detector, np.zeros((1, 960, 3), dtype=np.uint8))), [])
        detector.detect_faces.assert_not_called()

    def test_low_light_recovery_uses_the_original_pixels_for_the_crop(self):
        image = np.full((72, 120, 3), 25, dtype=np.uint8)
        area = FacialAreaRegion(x=28, y=8, w=35, h=40, left_eye=(54, 20), right_eye=(36, 20))
        detector = Mock()
        detector.detect_faces.side_effect = [[], [area]]
        face, = list(detect_then_align(detector, image, refine_input=True))
        self.assertIs(detector.detect_faces.call_args_list[0].args[0], image)
        enhanced = detector.detect_faces.call_args_list[1].args[0]
        self.assertGreater(int(enhanced[0, 0, 0]), 25)
        self.assertTrue(np.all(face.img == 25))
        region = face.facial_area
        self.assertEqual((region.x, region.y, region.w, region.h), (28, 8, 35, 40))

    def test_tiles_restore_coordinates_and_merge_only_the_duplicate(self):
        image = np.full((360, 640, 3), 120, dtype=np.uint8)
        detector = Mock()
        # The first two tiles see the same face at x=300. Only the second tile finds its neighbour.
        duplicate = FacialAreaRegion(x=500, y=280, w=20, h=30, confidence=0.90)
        face = FacialAreaRegion(x=73, y=280, w=20, h=30, confidence=0.95,
                                left_eye=(85, 285), right_eye=(77, 285))
        neighbour = FacialAreaRegion(x=110, y=280, w=20, h=30, confidence=0.92,
                                     left_eye=(122, 285), right_eye=(114, 285))
        detector.detect_faces.side_effect = [[], [duplicate], [face, neighbour], [], []]
        first, second = list(detect_then_align(detector, image, refine_input=True))
        self.assertEqual(detector.detect_faces.call_count, 5)
        self.assertEqual((first.facial_area.x, first.facial_area.y), (300, 168))
        self.assertEqual((first.facial_area.w, first.facial_area.h), (12, 18))
        self.assertEqual(first.facial_area.left_eye, (307, 171))
        self.assertEqual(second.facial_area.x, 322)

    def test_a_successful_two_face_frame_needs_no_recovery(self):
        detector = Mock()
        detector.detect_faces.return_value = [self.area, FacialAreaRegion(x=55, y=5, w=30, h=40)]
        with patch("webapp.face_crops.align_face_crop") as align:
            align.return_value.img = self.source
            faces = list(detect_then_align(detector, self.source, refine_input=True))
        detector.detect_faces.assert_called_once_with(self.source)
        self.assertEqual(len(faces), 2)
        self.assertTrue(all(not call.kwargs["refine_input"] for call in align.call_args_list))

    def test_tilted_crop_retains_face_corners_and_preserves_response_box(self):
        image = np.zeros((128, 160, 3), dtype=np.uint8)
        area = FacialAreaRegion(x=30, y=25, w=44, h=72, left_eye=(59, 54), right_eye=(43, 46))
        image[25:97, 30:74] = 255
        before = align_face_crop(image, area)
        after = align_face_crop(image, area, refine_input=True)
        self.assertEqual(after.facial_area, before.facial_area)
        self.assertGreater(after.img.shape[1], before.img.shape[1])
        self.assertGreaterEqual(np.count_nonzero(after.img[..., 0] > 128), 0.98 * area.w * area.h)
        self.assertGreater(np.count_nonzero(after.img[..., 0] > 128), np.count_nonzero(before.img[..., 0] > 128))

    def test_tilted_edge_crop_does_not_stretch_pixels_past_the_original_frame(self):
        image = np.full((96, 96, 3), 160, dtype=np.uint8)
        area = FacialAreaRegion(x=0, y=12, w=48, h=58, left_eye=(35, 35), right_eye=(11, 25))
        crop = align_face_crop(image, area, refine_input=True)
        self.assertEqual(crop.facial_area, area)
        self.assertEqual(int(crop.img.min()), 0)
        self.assertTrue(np.any(crop.img == 160))

    def test_detector_warmup_and_classifiers_share_the_unpadded_crop_pipeline(self):
        settings = FaceDetectorSettings("yunet", 0.85, True)
        for model in ("deepface", "mobilefacenet", "enet_b2_7"):
            with (
                self.subTest(model=model),
                patch("webapp.main.verify_yunet_weights"),
                patch("webapp.main.modeling.build_model") as build,
                patch("webapp.main.demography.analyze", return_value=[response()]) as analyze,
                patch("webapp.main.MobileFaceNet") as mobile,
                patch("webapp.main.OnnxExpression") as enet,
            ):
                detector = build.return_value
                detector.detect_faces.side_effect = [[], [self.area], []]
                scores = {key: value for key, value in response().items() if key != "region"}
                mobile.return_value.classify.return_value = scores
                enet.return_value.classify.return_value = scores
                infer = warm_up_models(settings, model)
                face, = predict_faces(infer, self.source)
                self.assertEqual(face.region.model_dump(), {"x": 0, "y": 5, "w": 32, "h": 40})
                self.assertEqual(face.dominant_emotion, "happy")
                self.assertEqual(len(face.emotion), 7)
                self.assertIs(detector.detect_faces.call_args_list[1].args[0], self.source)
                if model == "deepface":
                    self.assertEqual(analyze.call_args.kwargs["detector_backend"], "skip")
                    self.assertIs(analyze.call_args.kwargs["align"], False)
                elif model == "mobilefacenet":
                    mobile.return_value.classify.assert_called_once()
                    mobile.return_value.analyze.assert_not_called()
                else:
                    enet.assert_called_once_with("enet_b2_7")
                    self.assertEqual(enet.return_value.classify.call_count, 2)
                self.assertEqual(predict_faces(infer, self.source), [])
