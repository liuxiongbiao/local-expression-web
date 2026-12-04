"""Regressions for model selection and the OpenCV Zoo inference contract."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from deepface.commons import backend_utils
from webapp.emotion_models import (
    REFERENCE_POINTS,
    MobileFaceNet,
    configure_inference,
    configured_emotion_model,
    configured_source_models,
    landmark_transform,
    mobile_input,
    mobile_scores,
)
from webapp.main import (
    FaceDetectorSettings,
    predict_faces,
    warm_up_models,
    warm_up_source_models,
)


class InferenceConfigurationTest(TestCase):
    def test_default_is_applied_before_deepface_resolves_the_backend(self):
        def select_backend() -> str:
            self.assertEqual(os.environ[backend_utils.BACKEND_ENGINE_ENV_VAR], backend_utils.ONNX)
            self.assertEqual(os.environ["DEEPFACE_ONNX_PROVIDERS"], "cpu")
            return backend_utils.ONNX

        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(backend_utils, "get_backend_engine", side_effect=select_backend),
            patch("webapp.emotion_models.folder_utils.initialize_folder") as initialize_folder,
        ):
            configure_inference()
            initialize_folder.assert_called_once_with()

    def test_explicit_tensorflow_selection_keeps_keras_setup(self):
        with (
            patch.dict(os.environ, {
                backend_utils.BACKEND_ENGINE_ENV_VAR: backend_utils.TENSORFLOW,
                "DEEPFACE_ONNX_PROVIDERS": "cuda,cpu",
            }, clear=True),
            patch.object(backend_utils, "get_backend_engine", return_value=backend_utils.TENSORFLOW),
            patch("webapp.emotion_models.package_utils.validate_for_keras3") as validate_keras,
            patch("webapp.emotion_models.package_utils.configure_tensorflow_logging") as configure_log,
            patch("webapp.emotion_models.folder_utils.initialize_folder"),
        ):
            configure_inference()
            self.assertEqual(os.environ[backend_utils.BACKEND_ENGINE_ENV_VAR], backend_utils.TENSORFLOW)
            self.assertEqual(os.environ["DEEPFACE_ONNX_PROVIDERS"], "cuda,cpu")
            self.assertEqual(os.environ["TF_USE_LEGACY_KERAS"], "1")
            validate_keras.assert_called_once_with()
            configure_log.assert_called_once_with()


class SourceModelTest(TestCase):
    def test_redistributable_defaults_and_shared_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_source_models(), {"photo": "mobilefacenet", "camera": "mobilefacenet"})
            os.environ["DEEPFACE_EMOTION_MODEL"] = "deepface"
            self.assertEqual(configured_source_models(), {"photo": "deepface", "camera": "deepface"})
            os.environ["DEEPFACE_PHOTO_EMOTION_MODEL"] = " ENET_B2_7 "
            self.assertEqual(configured_source_models(), {"photo": "enet_b2_7", "camera": "deepface"})
            os.environ["DEEPFACE_CAMERA_EMOTION_MODEL"] = "unknown"
            with self.assertRaisesRegex(ValueError, "DEEPFACE_CAMERA_EMOTION_MODEL"):
                configured_source_models()

    def test_startup_warms_each_selected_model_once(self):
        detector = FaceDetectorSettings("yunet", yunet_detect_before_align=True, yunet_refine_input=True)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("webapp.main.warm_up_models", side_effect=[Mock(), Mock(), Mock()]) as warm_up,
        ):
            analyzers = warm_up_source_models()
            warm_up.assert_called_once_with(detector, "mobilefacenet")
            self.assertIs(analyzers["photo"], analyzers["camera"])
            warm_up.reset_mock()

            os.environ["DEEPFACE_PHOTO_EMOTION_MODEL"] = "enet_b2_7"
            analyzers = warm_up_source_models()
            self.assertIsNot(analyzers["photo"], analyzers["camera"])
            self.assertEqual([args.args for args in warm_up.call_args_list], [
                (detector, "enet_b2_7"), (detector, "mobilefacenet"),
            ])


class MobileFaceNetTest(TestCase):
    def test_landmark_weights_are_read_from_a_unicode_path(self):
        with TemporaryDirectory() as directory:
            weights = Path(directory) / "模型" / "yunet.onnx"
            weights.parent.mkdir()
            contents = b"landmark weights"
            weights.write_bytes(contents)
            with (
                patch("webapp.emotion_models.verify_mobile_weights"),
                patch("webapp.emotion_models.verify_yunet_weights", return_value=weights),
                patch("webapp.emotion_models.build_session"),
                patch("webapp.emotion_models.cv2.FaceDetectorYN.create") as create,
                patch.object(MobileFaceNet, "landmark_crop"),
                patch.object(MobileFaceNet, "run"),
            ):
                MobileFaceNet()

        framework, buffer, config, *_ = create.call_args.args
        self.assertEqual(framework, "onnx")
        self.assertEqual(buffer.tobytes(), contents)
        self.assertEqual(config.size, 0)

    def test_preprocess_converts_bgr_to_normalized_rgb_nchw(self):
        image = np.full((112, 112, 3), (0, 127, 255), dtype=np.uint8)
        data = mobile_input(image)
        self.assertEqual(data.shape, (1, 3, 112, 112))
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_allclose(data[0, :, 0, 0], [1, 127 / 127.5 - 1, -1], atol=1e-7)
        self.assertTrue(data.flags.c_contiguous)

    def test_output_positions_are_mapped_to_the_seven_api_labels(self):
        order = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
        for index, label in enumerate(order):
            with self.subTest(label=label):
                logits = np.full((1, 7), 800, dtype=np.float32)
                logits[0, index] = 805
                output = mobile_scores(logits)
                self.assertEqual(output["dominant_emotion"], label)
                self.assertEqual(set(output["emotion"]), set(order))
                self.assertAlmostEqual(sum(output["emotion"].values()), 100)
                self.assertEqual(max(output["emotion"], key=output["emotion"].get), label)
        with self.assertRaisesRegex(ValueError, "finite logits"):
            mobile_scores(np.array([0, 0, 0, float("nan"), 0, 0, 0]))

    def test_reference_transform_preserves_rotation_scale_and_translation(self):
        expected = np.array([[1.3, -0.1, 18], [0.1, 1.3, -2]])
        landmarks = REFERENCE_POINTS @ expected[:, :2].T + expected[:, 2]
        np.testing.assert_allclose(landmark_transform(landmarks), expected, atol=1e-9)

    def test_missing_landmarks_keep_a_valid_crop(self):
        model = MobileFaceNet.__new__(MobileFaceNet)
        model.landmarks = Mock()
        for detections in (None, np.empty((0, 15), dtype=np.float32)):
            with self.subTest(detections=detections):
                model.landmarks.detect.return_value = (1, detections)
                aligned, mode = model.landmark_crop(np.full((75, 40, 3), 126, dtype=np.uint8))
                self.assertEqual(aligned.shape, (112, 112, 3))
                self.assertEqual(mode, "crop")
                np.testing.assert_array_equal(aligned[56, 56], [126, 126, 126])

    def test_model_selection_reuses_configured_detector(self):
        with (
            patch("webapp.main.modeling.build_model") as build,
            patch("webapp.main.MobileFaceNet") as candidate,
        ):
            candidate.return_value.analyze.return_value = []
            analyze = warm_up_models(FaceDetectorSettings("opencv"), "mobilefacenet")
            self.assertEqual(predict_faces(analyze, np.zeros((64, 64, 3), dtype=np.uint8)), [])
            build.assert_called_once_with(task="face_detector", model_name="opencv")
            self.assertEqual(candidate.return_value.analyze.call_args.kwargs["detector_backend"], "opencv")
        with self.assertRaisesRegex(ValueError, "DEEPFACE_EMOTION_MODEL"):
            configured_emotion_model("unknown_model")
