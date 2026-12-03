"""Verify upload behavior without downloading or running model weights."""

import asyncio
import os
from io import BytesIO
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image

from deepface.modules.exceptions import FaceNotDetected
from webapp.main import FaceDetectorSettings, app, predict_faces, warm_up_models
from webapp.uploads import EMOTION_PATH, LimitEmotionUploads


LABELS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")


class FaceDetectorSettingsTest(TestCase):
    def test_invalid_detector_and_thresholds(self):
        examples = (
            ({"DEEPFACE_FACE_DETECTOR": "ssd"}, "DEEPFACE_FACE_DETECTOR"),
            ({"DEEPFACE_YUNET_SCORE_THRESHOLD": "bad"}, "DEEPFACE_YUNET_SCORE_THRESHOLD"),
            ({"DEEPFACE_YUNET_SCORE_THRESHOLD": "nan"}, "DEEPFACE_YUNET_SCORE_THRESHOLD"),
            ({"DEEPFACE_YUNET_DETECT_BEFORE_ALIGN": "invalid"}, "DEEPFACE_YUNET_DETECT_BEFORE_ALIGN"),
            ({"DEEPFACE_YUNET_REFINE_INPUT": "invalid"}, "DEEPFACE_YUNET_REFINE_INPUT"),
        )
        for values, message in examples:
            with self.subTest(values=values), patch.dict(os.environ, values, clear=True):
                with self.assertRaisesRegex(ValueError, message):
                    FaceDetectorSettings.from_env()

    def test_input_refinement_uses_the_yunet_detect_first_path(self):
        with patch.dict(os.environ, {
            "DEEPFACE_FACE_DETECTOR": "yunet",
            "DEEPFACE_YUNET_DETECT_BEFORE_ALIGN": "1",
            "DEEPFACE_YUNET_REFINE_INPUT": "1",
        }, clear=True):
            self.assertTrue(FaceDetectorSettings.from_env().refine_input)
        self.assertFalse(FaceDetectorSettings("yunet", 0.85, False, True).refine_input)

    def test_configured_detector_matches_at_warmup_and_inference(self):
        with (
            patch.dict(os.environ, {
                "DEEPFACE_FACE_DETECTOR": "yunet", "DEEPFACE_YUNET_SCORE_THRESHOLD": "0.8",
                "DEEPFACE_YUNET_DETECT_BEFORE_ALIGN": "0", "DEEPFACE_EMOTION_MODEL": "deepface",
            }),
            patch("webapp.main.verify_yunet_weights") as verify_weights,
            patch("webapp.main.modeling.build_model") as build_model,
            patch("webapp.main.demography.analyze", return_value=[]) as analyze,
        ):
            run = warm_up_models()
            verify_weights.assert_called_once_with()
            self.assertEqual(predict_faces(run, np.zeros((64, 64, 3), dtype=np.uint8)), [])
            self.assertEqual(build_model.call_args_list[0].kwargs, {"task": "face_detector", "model_name": "yunet"})
            self.assertEqual(analyze.call_args.kwargs["detector_backend"], "yunet")
            self.assertEqual(os.environ["yunet_score_threshold"], "0.8")


def oriented_jpeg() -> bytes:
    with Image.new("RGB", (8, 4)) as image, BytesIO() as buffer:
        exif = image.getexif()
        exif[274] = 6  # 90° clockwise
        image.save(buffer, format="JPEG", exif=exif)
        return buffer.getvalue()


class EmotionApiTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.analyze = Mock(return_value=[])
        self.analyze_camera = Mock(return_value=[])
        with patch("webapp.main.warm_up_source_models", return_value={
            "photo": self.analyze, "camera": self.analyze_camera,
        }):
            await self.enterAsyncContext(app.router.lifespan_context(app))

    async def upload(self, data: bytes, *, source: str | None = None) -> httpx.Response:
        form = {"source": source} if source is not None else None
        return await self.client.post(EMOTION_PATH, data=form, files={"img": ("样图.jpg", data)})

    async def test_root_serves_photo_workspace_and_assets(self) -> None:
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("图片表情识别", response.text)
        self.assertIn('id="image-file"', response.text)
        for path in ("/assets/images.js", "/assets/images.css", "/docs"):
            self.assertEqual((await self.client.get(path)).status_code, 200)

    async def test_camera_workspace_and_assets(self) -> None:
        response = await self.client.get("/camera")
        self.assertEqual(response.status_code, 200)
        self.assertIn('id="camera-video"', response.text)
        self.assertIn('id="camera-overlay"', response.text)
        self.assertIn('id="frame-size"', response.text)
        for path in ("/assets/camera.js", "/assets/camera.css", "/assets/emotion-ui.js"):
            self.assertEqual((await self.client.get(path)).status_code, 200)
        module = await self.client.get("/assets/camera-results.mjs")
        self.assertEqual(module.status_code, 200)
        self.assertIn(module.headers["content-type"].split(";")[0], {"text/javascript", "application/javascript"})

    async def test_ready_and_validation(self) -> None:
        health = await self.client.get("/healthz")
        self.assertEqual(health.json(), {"status": "ready"})
        self.assertEqual((await self.client.post(EMOTION_PATH)).status_code, 422)
        self.assertEqual((await self.upload(b"invalid image")).status_code, 400)
        self.analyze.assert_not_called()

    async def test_source_routes_to_the_correct_model_and_defaults_to_photo(self) -> None:
        photo = oriented_jpeg()
        self.assertEqual((await self.upload(photo)).status_code, 200)
        self.assertEqual((await self.upload(photo, source="photo")).status_code, 200)
        self.assertEqual((await self.upload(photo, source="camera")).status_code, 200)
        self.assertEqual((await self.upload(photo, source="unknown")).status_code, 422)
        self.assertEqual(self.analyze.call_count, 2)
        self.analyze_camera.assert_called_once()

    async def test_oriented_dimensions_and_multiple_faces(self) -> None:
        scores = {label: np.float32(100 if label == "happy" else 0) for label in LABELS}
        self.analyze.return_value = [
            {
                "region": {"x": np.int64(x), "y": 0, "w": 2, "h": 3, "left_eye": (1, 1)},
                "dominant_emotion": "happy",
                "emotion": scores,
                "face_confidence": 0.95,
            }
            for x in (0, 2)
        ]
        response = await self.upload(oriented_jpeg())
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual((result["image_width"], result["image_height"]), (4, 8))
        self.assertEqual(self.analyze.call_args.kwargs["img_path"].shape, (8, 4, 3))
        self.assertEqual(self.analyze.call_args.kwargs["actions"], ["emotion"])
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(
            result["results"][1],
            {
                "region": {"x": 2, "y": 0, "w": 2, "h": 3},
                "dominant_emotion": "happy",
                "emotion": scores,
            },
        )

    async def test_no_face_and_model_error(self) -> None:
        self.analyze.side_effect = FaceNotDetected("no face")
        response = await self.upload(oriented_jpeg())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["results"], [])

        self.analyze.side_effect = RuntimeError("internal model path")
        with self.assertLogs("webapp.main", level="ERROR"):
            response = await self.upload(oriented_jpeg())
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("internal model path", response.text)

    async def test_incomplete_result_is_reported_as_model_error(self) -> None:
        self.analyze.return_value = [{
            "region": {"x": 0, "y": 0, "w": 2, "h": 3},
            "dominant_emotion": "happy",
            "emotion": {"sad": 100},
        }]
        with self.assertLogs("webapp.main", level="ERROR"):
            response = await self.upload(oriented_jpeg())
        self.assertEqual(response.status_code, 500)

    async def test_transparent_images_are_decoded_against_white(self) -> None:
        with Image.new("RGBA", (2, 1), (255, 0, 0, 0)) as image, BytesIO() as buffer:
            image.putpixel((1, 0), (255, 0, 0, 128))
            image.save(buffer, format="PNG")
            response = await self.upload(buffer.getvalue())
        self.assertEqual(response.status_code, 200)
        decoded = self.analyze.call_args.kwargs["img_path"]
        np.testing.assert_array_equal(decoded[0], [[255, 255, 255], [127, 127, 255]])

    async def test_upload_limits_apply_when_app_is_mounted_at_a_prefix(self) -> None:
        parent = FastAPI()
        parent.mount("/preview", app)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=parent), base_url="http://testserver",
        ) as client:
            with patch("webapp.uploads.MAX_BODY_BYTES", 16):
                response = await client.post("/preview/api/emotion", files={"img": ("small.jpg", oriented_jpeg())})
        self.assertEqual(response.status_code, 413)
        self.analyze.assert_not_called()

    async def test_request_file_and_pixel_limits(self) -> None:
        image = oriented_jpeg()
        with patch("webapp.uploads.MAX_BODY_BYTES", 16):
            self.assertEqual((await self.upload(image)).status_code, 413)
        with patch("webapp.main.MAX_UPLOAD_BYTES", len(image) - 1):
            self.assertEqual((await self.upload(image)).status_code, 413)
        with patch("webapp.uploads.MAX_IMAGE_PIXELS", 31):
            self.assertEqual((await self.upload(image)).status_code, 413)
        self.analyze.assert_not_called()

    async def test_busy_request_releases_capacity_after_upload(self) -> None:
        upload_started = asyncio.Event()
        finish_upload = asyncio.Event()

        async def delayed_body():
            upload_started.set()
            await finish_upload.wait()
            yield b""

        pending = asyncio.create_task(self.client.post(EMOTION_PATH, content=delayed_body()))
        try:
            await asyncio.wait_for(upload_started.wait(), timeout=2)
            response = await self.upload(oriented_jpeg())
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["Retry-After"], "1")
        finally:
            finish_upload.set()
            await pending

        self.assertEqual((await self.upload(oriented_jpeg())).status_code, 200)

    async def test_upload_timeout_releases_capacity(self) -> None:
        async def delayed_body():
            await asyncio.sleep(10)
            yield b""

        with patch("webapp.uploads.UPLOAD_TIMEOUT_SECONDS", 0.01):
            response = await self.client.post(EMOTION_PATH, content=delayed_body())
        self.assertEqual(response.status_code, 408)
        self.assertEqual((await self.upload(oriented_jpeg())).status_code, 200)

    async def test_rate_limit_is_per_ip_and_resets(self) -> None:
        capped = LimitEmotionUploads(app, requests_per_minute=1)
        first = httpx.ASGITransport(app=capped, client=("192.0.2.1", 1000))
        second = httpx.ASGITransport(app=capped, client=("192.0.2.2", 1000))
        upload = {"img": ("sample.jpg", oriented_jpeg())}
        async with (
            httpx.AsyncClient(transport=first, base_url="http://testserver") as client,
            httpx.AsyncClient(transport=second, base_url="http://testserver") as other,
        ):
            with patch("webapp.uploads.monotonic", return_value=65.0) as clock:
                self.assertEqual((await client.post(EMOTION_PATH, files=upload)).status_code, 200)
                response = await client.post(EMOTION_PATH, files=upload)
                self.assertEqual(response.status_code, 429)
                self.assertEqual(response.headers["Retry-After"], "55")
                self.assertEqual((await other.post(EMOTION_PATH, files=upload)).status_code, 200)
                clock.return_value = 120.0
                self.assertEqual((await client.post(EMOTION_PATH, files=upload)).status_code, 200)
