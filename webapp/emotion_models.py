"""表情模型配置、权重校验和 MobileFaceNet 推理。"""

import os
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, NotRequired, TypedDict
from urllib.request import urlopen

import cv2
import numpy as np

from deepface.commons import backend_utils, folder_utils, package_utils
from deepface.commons.onnx_utils import PROVIDERS_ENV_VAR, build_session
from deepface.models.demography.DemographyUtils import EMOTION_LABELS
from deepface.modules import detection

EmotionSource = Literal["photo", "camera"]
SUPPORTED_EMOTION_MODELS = ("deepface", "mobilefacenet", "enet_b2_7")
SHARED_MODEL_SETTING = "DEEPFACE_EMOTION_MODEL"
SOURCE_MODEL_SETTINGS: dict[EmotionSource, tuple[str, str]] = {
    "photo": ("DEEPFACE_PHOTO_EMOTION_MODEL", "mobilefacenet"),
    "camera": ("DEEPFACE_CAMERA_EMOTION_MODEL", "mobilefacenet"),
}
MOBILE_WEIGHTS = "facial_expression_recognition_mobilefacenet_2022july.onnx"
MOBILE_WEIGHTS_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/facial_expression_recognition/{MOBILE_WEIGHTS}"
)
MOBILE_SHA256 = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
MOBILE_WEIGHTS_BYTES = 4_791_892
MOBILE_LABEL_ORDER = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
MOBILE_INPUT_SIDE = 112
LANDMARK_INPUT_SIDE = 160
LANDMARK_CROP_SIDE = 120
LANDMARK_SCORE_THRESHOLD = 0.70
LANDMARK_MIN_IOU = 0.35
WEIGHTS_DOWNLOAD_TIMEOUT_SECONDS = 30
YUNET_WEIGHTS = "face_detection_yunet_2023mar.onnx"
YUNET_WEIGHTS_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    f"models/face_detection_yunet/{YUNET_WEIGHTS}"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_WEIGHTS_BYTES = 232_589

# OpenCV Zoo 的五点模板与检测器的双眼、鼻尖和嘴角顺序对应。
REFERENCE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


class ExpressionScores(TypedDict):
    """分类器对外返回的七类分数，FER+ 可另带轻蔑分数。"""

    dominant_emotion: str | None
    emotion: dict[str, float]
    contempt_score: NotRequired[float]


def configure_inference() -> None:
    """在首次加载模型前选择推理后端，并准备权重缓存。"""
    os.environ.setdefault(backend_utils.BACKEND_ENGINE_ENV_VAR, backend_utils.ONNX)
    os.environ.setdefault(PROVIDERS_ENV_VAR, "cpu")

    # DeepFace 会缓存首次选中的引擎，因此先应用默认值，再查询引擎。
    if backend_utils.get_backend_engine() == backend_utils.TENSORFLOW:
        os.environ["TF_USE_LEGACY_KERAS"] = "1"
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        package_utils.validate_for_keras3()
        package_utils.configure_tensorflow_logging()

    folder_utils.initialize_folder()


def configured_emotion_model(
    name: str | None = None, *, setting: str = SHARED_MODEL_SETTING,
) -> str:
    value = name if name is not None else os.environ.get(SHARED_MODEL_SETTING, "deepface")
    value = value.strip().lower()
    if value not in SUPPORTED_EMOTION_MODELS:
        raise ValueError(f"{setting} must be one of {', '.join(SUPPORTED_EMOTION_MODELS)}")
    return value


def configured_source_models() -> dict[EmotionSource, str]:
    """每路优先使用自己的设置，其次使用共用设置，最后使用默认模型。"""
    models = {}
    shared = os.getenv(SHARED_MODEL_SETTING)
    for source, (setting, default) in SOURCE_MODEL_SETTINGS.items():
        override = os.getenv(setting)
        if override:
            models[source] = configured_emotion_model(override, setting=setting)
        elif shared:
            models[source] = configured_emotion_model(shared)
        else:
            models[source] = default
    return models


def verify_model_weights(
    filename: str, source_url: str, expected_hash: str, expected_size: int, model_name: str,
) -> Path:
    """校验缓存权重，下载完成且核对大小与哈希后才替换文件。"""
    folder_utils.initialize_folder()
    path = Path(folder_utils.get_deepface_home()) / ".deepface" / "weights" / filename
    if (
        path.is_file()
        and path.stat().st_size == expected_size
        and sha256(path.read_bytes()).hexdigest() == expected_hash
    ):
        return path
    try:
        with urlopen(source_url, timeout=WEIGHTS_DOWNLOAD_TIMEOUT_SECONDS) as response:
            data = response.read(expected_size + 1)
        if len(data) != expected_size or sha256(data).hexdigest() != expected_hash:
            raise ValueError("SHA-256 mismatch")
        temporary_path = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Cannot cache verified {model_name} weights at {path}: {error}"
        ) from error
    return path


def verify_yunet_weights() -> Path:
    """准备检测和五点对齐共用的 YuNet 权重。"""
    return verify_model_weights(
        YUNET_WEIGHTS, YUNET_WEIGHTS_URL, YUNET_SHA256, YUNET_WEIGHTS_BYTES, "YuNet",
    )


def verify_mobile_weights() -> None:
    verify_model_weights(
        MOBILE_WEIGHTS, MOBILE_WEIGHTS_URL, MOBILE_SHA256, MOBILE_WEIGHTS_BYTES, "MobileFaceNet",
    )


def extract_aligned_faces(
    image: np.ndarray, detector_backend: str, *, enforce_detection: bool = True,
) -> list[dict[str, Any]]:
    """使用 DeepFace 原有对齐流程，保留 BGR 像素值供分类器预处理。"""
    return detection.extract_faces(
        img_path=image, detector_backend=detector_backend, enforce_detection=enforce_detection,
        align=True, color_face="bgr", normalize_face=False,
    )


def analyze_expression_crops(
    *, img_path: np.ndarray, detector_backend: str, enforce_detection: bool,
    classify: Callable[[np.ndarray], ExpressionScores], **_kwargs: object,
) -> list[dict[str, Any]]:
    """逐张分类，并用原图上的区域坐标组装识别结果。"""
    faces = extract_aligned_faces(img_path, detector_backend, enforce_detection=enforce_detection)
    return [{"region": face["facial_area"], **classify(face["face"])} for face in faces]


def fit_crop(
    crop: np.ndarray, side: int, inner_side: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """在方形画布内按比例缩放裁图，并返回有效图像区域。"""
    height, width = crop.shape[:2]
    scale = inner_side / max(width, height)
    fitted_w = max(1, round(width * scale))
    fitted_h = max(1, round(height * scale))
    left, top = (side - fitted_w) // 2, (side - fitted_h) // 2
    canvas = np.zeros((side, side, 3), dtype=crop.dtype)
    canvas[top:top + fitted_h, left:left + fitted_w] = cv2.resize(crop, (fitted_w, fitted_h))
    return canvas, (left, top, fitted_w, fitted_h)


def landmark_transform(points: np.ndarray) -> np.ndarray:
    """拟合从模板到原图的相似变换，用于反向仿射采样。"""
    reference_center = REFERENCE_POINTS.mean(axis=0)
    source_center = points.mean(axis=0)
    reference = REFERENCE_POINTS - reference_center
    source = points - source_center
    energy = np.sum(reference ** 2)
    scale = np.sum(reference * source) / energy
    rotation = np.sum(reference[:, 0] * source[:, 1] - reference[:, 1] * source[:, 0]) / energy
    linear = np.array([[scale, -rotation], [rotation, scale]])
    return np.column_stack((linear, source_center - linear @ reference_center))


def mobile_input(aligned_bgr: np.ndarray) -> np.ndarray:
    """转换成 MobileFaceNet 使用的 NCHW RGB 张量，像素范围为 -1 到 1。"""
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None, ...])


def score_percentages(logits: np.ndarray, labels: tuple[str, ...]) -> dict[str, float]:
    """将已校验的 logits 转为百分制分数，先减最大值以稳定指数计算。"""
    weights = np.exp(logits - logits.max())
    return dict(zip(labels, (100 * weights / weights.sum()).tolist(), strict=True))


def mobile_scores(output: np.ndarray) -> ExpressionScores:
    logits = np.asarray(output, dtype=np.float64).reshape(-1)
    if logits.shape != (len(MOBILE_LABEL_ORDER),) or not np.isfinite(logits).all():
        raise ValueError("MobileFaceNet must return seven finite logits")
    scores = score_percentages(logits, MOBILE_LABEL_ORDER)
    return {
        "dominant_emotion": MOBILE_LABEL_ORDER[int(logits.argmax())],
        "emotion": {label: scores[label] for label in EMOTION_LABELS},
    }


class MobileFaceNet:
    """用五点对齐和 ONNX Runtime 为单张人脸生成七类表情分数。"""

    def __init__(self) -> None:
        verify_mobile_weights()
        self.session = build_session(file_name=MOBILE_WEIGHTS, source_url=MOBILE_WEIGHTS_URL)
        # 让 Python 读取权重，以兼容 Windows 上含中文的缓存路径。
        landmark_weights = np.frombuffer(verify_yunet_weights().read_bytes(), dtype=np.uint8)
        self.landmarks = cv2.FaceDetectorYN.create(
            "onnx", landmark_weights, np.empty(0, dtype=np.uint8),
            (LANDMARK_INPUT_SIDE, LANDMARK_INPUT_SIDE),
            LANDMARK_SCORE_THRESHOLD,
        )
        self.landmark_crop(np.zeros((LANDMARK_INPUT_SIDE, LANDMARK_INPUT_SIDE, 3), dtype=np.uint8))
        self.run(np.zeros((MOBILE_INPUT_SIDE, MOBILE_INPUT_SIDE, 3), dtype=np.uint8))

    def landmark_crop(self, crop: np.ndarray) -> tuple[np.ndarray, str]:
        """优先用匹配成功的五点对齐，回退到等比例缩放裁图。"""
        probe, (left, top, width, height) = fit_crop(crop, LANDMARK_INPUT_SIDE, LANDMARK_CROP_SIDE)
        _, detections = self.landmarks.detect(probe)
        if detections is not None and len(detections):
            # 在缩放后的画布坐标系里，用重叠面积匹配原有裁图与关键点。
            boxes = detections[:, :4]
            intersection_size = (
                np.minimum(boxes[:, :2] + boxes[:, 2:], (left + width, top + height))
                - np.maximum(boxes[:, :2], (left, top))
            )
            intersection = np.maximum(0, intersection_size).prod(axis=1)
            union = width * height + boxes[:, 2] * boxes[:, 3] - intersection
            overlaps = intersection / union
            best = int(overlaps.argmax())
            if overlaps[best] >= LANDMARK_MIN_IOU:
                points = detections[best, 4:14].reshape(5, 2)
                crop_h, crop_w = crop.shape[:2]
                points = (points - (left, top)) * (crop_w / width, crop_h / height)
                matrix = landmark_transform(points)
                if np.isfinite(matrix).all() and np.linalg.norm(matrix[0, :2]) > 0:
                    return cv2.warpAffine(
                        crop, matrix, (MOBILE_INPUT_SIDE, MOBILE_INPUT_SIDE),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    ), "five-point"
        aligned, _ = fit_crop(crop, MOBILE_INPUT_SIDE, MOBILE_INPUT_SIDE)
        return aligned, "crop"

    def run(self, aligned: np.ndarray) -> ExpressionScores:
        logits = self.session.run(["label"], {"data": mobile_input(aligned)})[0]
        return mobile_scores(logits)

    def predict(self, crop: np.ndarray) -> tuple[ExpressionScores, str]:
        aligned, mode = self.landmark_crop(crop)
        return self.run(aligned), mode

    def classify(self, crop: np.ndarray) -> ExpressionScores:
        return self.predict(crop)[0]

    def analyze(
        self, *, img_path: np.ndarray, detector_backend: str, enforce_detection: bool,
        **_kwargs: object,
    ) -> list[dict[str, Any]]:
        return analyze_expression_crops(
            img_path=img_path,
            detector_backend=detector_backend,
            enforce_detection=enforce_detection,
            classify=self.classify,
        )
