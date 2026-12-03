"""Check crop preprocessing and the published ONNX class orders."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from benchmarks.emotion.compare_models import archive_crops, read_archived_crop
from webapp.onnx_expression import (
    ENET_LABELS, FERPLUS_LABELS, enet_b2_7_input, expression_scores, ferplus_input,
)


class OnnxExpressionTest(TestCase):
    def test_enet_resizes_and_normalizes_in_rgb_order(self):
        crop = np.full((9, 8, 3), (16, 96, 224), dtype=np.uint8)
        tensor = enet_b2_7_input(crop)
        expected = (np.array([224, 96, 16]) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        self.assertEqual(tensor.shape, (1, 3, 260, 260))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 130, 130], expected, atol=1e-6)

    def test_ferplus_keeps_grayscale_intensity_in_original_units(self):
        crop = np.full((12, 8, 3), 180, dtype=np.uint8)
        tensor = ferplus_input(crop)
        self.assertEqual(tensor.shape, (1, 1, 64, 64))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(np.all(tensor == 180))

    def test_logits_follow_the_published_model_class_indices(self):
        specs = (
            (ENET_LABELS, ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")),
            (FERPLUS_LABELS, ("neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", None)),
        )
        for order, expected in specs:
            for index, label in enumerate(expected):
                with self.subTest(order=order, label=label):
                    logits = np.eye(len(order))[index] * 10
                    scores = expression_scores(logits, order)
                    self.assertEqual(scores["dominant_emotion"], label)
                    self.assertEqual(set(scores["emotion"]), set(ENET_LABELS))
                    self.assertAlmostEqual(sum(scores["emotion"].values()) + scores.get("contempt_score", 0), 100.0)
                    if label is None:
                        self.assertGreater(scores["contempt_score"], max(scores["emotion"].values()))

    def test_png_crop_archive_preserves_pixels_and_checks_the_digest(self):
        crop = np.arange(90, dtype=np.uint8).reshape(5, 6, 3)[:, ::2]
        pair = {"crop": crop}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive_crops({"frames": [{"pairs": [pair]}]}, root)
            np.testing.assert_array_equal(read_archived_crop(pair, root), crop)
            pair["crop_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_archived_crop(pair, root)
