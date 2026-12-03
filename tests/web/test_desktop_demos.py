"""Exercise the local demos without opening a camera or a Tk window."""

from pathlib import Path
from runpy import run_path
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import camera_demo
from deepface.modules.exceptions import FaceNotDetected

try:
    import tkinter
except ImportError:
    tkinter = None


class DesktopDemoTest(TestCase):
    def test_camera_draws_each_persons_seven_scores_in_a_separate_section(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        scores = dict.fromkeys(camera_demo.EMOTION_CN, 0)
        scores["happy"] = 100
        faces = [{
            "region": {"x": x, "y": 80, "w": 100, "h": 100},
            "dominant_emotion": "happy",
            "emotion": scores,
        } for x in (100, 300)]
        with patch("camera_demo.ImageDraw.Draw") as draw:
            annotated = camera_demo.annotate_frame(frame, faces, Mock())
        self.assertGreater(annotated.shape[1], frame.shape[1])
        texts = [(call.args[0], call.args[1]) for call in draw.return_value.text.call_args_list
                 if call.args[0][0] >= frame.shape[1]]
        self.assertEqual([label for _, label in texts if label.startswith("人脸")], ["人脸 1", "人脸 2"])
        self.assertEqual(len(texts), 16)
        self.assertEqual(len({position for position, _ in texts}), 16)

    def test_camera_releases_the_device_and_surfaces_a_model_failure(self):
        with (
            patch("camera_demo.cv2.VideoCapture") as video,
            patch("camera_demo.cv2.destroyAllWindows"),
            patch("camera_demo.ImageFont.truetype"),
            patch("camera_demo.DeepFace.analyze", side_effect=ValueError("model failure")),
            patch("builtins.print"),
        ):
            camera = video.return_value
            camera.read.side_effect = [(True, np.zeros((48, 64, 3), dtype=np.uint8)), (False, None)]
            with self.assertRaisesRegex(ValueError, "model failure"):
                camera_demo.main()
            camera.release.assert_called_once()

    @skipUnless(tkinter is not None, "Tk bindings are needed for the desktop photo demo")
    def test_photo_demo_displays_a_regular_empty_result_for_no_face(self):
        def widget(*args, **kwargs):
            return Mock()

        root = Path(__file__).resolve().parents[2]
        widgets = {name: widget for name in ("Tk", "Button", "Label", "Frame", "LabelFrame", "Scrollbar", "Text")}
        with (
            patch.multiple("tkinter", **widgets),
            patch("PIL.ImageFont.truetype"),
            patch("deepface.DeepFace.analyze", side_effect=FaceNotDetected("no face")),
            patch("tkinter.messagebox.showerror") as showerror,
        ):
            demo = run_path(str(root / "image_demo.py"))["analyze_image"]
            demo.__globals__["original_image"] = Image.new("RGB", (32, 24))
            demo()
            demo.__globals__["result_label"].config.assert_called_with(text="未检测到人脸")
            self.assertIsNone(demo.__globals__["result_image"])
            showerror.assert_not_called()
