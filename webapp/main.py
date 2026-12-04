"""提供照片页、摄像头页，以及两者共用的 FastAPI 识别接口。"""

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from mimetypes import add_type
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat

from deepface.models.Detector import Detector
from deepface.modules import demography, modeling
from deepface.modules.exceptions import FaceNotDetected
from webapp.emotion_models import (
    EmotionSource,
    ExpressionScores,
    MobileFaceNet,
    analyze_expression_crops,
    configure_inference,
    configured_emotion_model,
    configured_source_models,
    verify_yunet_weights,
)
from webapp.face_crops import detect_then_align
from webapp.onnx_expression import OnnxExpression
from webapp.uploads import (
    EMOTION_PATH,
    MAX_UPLOAD_BYTES,
    LimitEmotionUploads,
    UploadError,
    decode_image,
)


logger = logging.getLogger(__name__)
PUBLIC_DIR = Path(__file__).resolve().parent / "public"
Emotion = Literal["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SUPPORTED_DETECTORS = ("opencv", "yunet")
DEFAULT_YUNET_SCORE_THRESHOLD = 0.85


class Region(BaseModel):
    """原图中的人脸区域，坐标和尺寸以像素计。"""

    x: int
    y: int
    w: int
    h: int


class FaceEmotion(BaseModel):
    region: Region
    dominant_emotion: Emotion
    emotion: Annotated[dict[Emotion, FiniteFloat], Field(min_length=len(get_args(Emotion)))]


class EmotionResponse(BaseModel):
    image_width: int
    image_height: int
    results: list[FaceEmotion]


@dataclass(frozen=True)
class FaceDetectorSettings:
    """描述两路请求共用的人脸检测和裁剪策略。"""

    backend: str = "opencv"
    yunet_score_threshold: float = DEFAULT_YUNET_SCORE_THRESHOLD
    yunet_detect_before_align: bool = False
    yunet_refine_input: bool = False

    def __post_init__(self) -> None:
        if self.backend not in SUPPORTED_DETECTORS:
            raise ValueError("DEEPFACE_FACE_DETECTOR must be 'opencv' or 'yunet'")
        if not 0 < self.yunet_score_threshold <= 1:
            raise ValueError("DEEPFACE_YUNET_SCORE_THRESHOLD must be a number in (0, 1]")

    @classmethod
    def from_env(cls) -> "FaceDetectorSettings":
        backend = os.getenv("DEEPFACE_FACE_DETECTOR", "yunet").strip().lower()
        raw = os.getenv("DEEPFACE_YUNET_SCORE_THRESHOLD", str(DEFAULT_YUNET_SCORE_THRESHOLD))
        try:
            threshold = float(raw)
        except ValueError as err:
            raise ValueError("DEEPFACE_YUNET_SCORE_THRESHOLD must be a number in (0, 1]") from err
        align_mode = os.getenv("DEEPFACE_YUNET_DETECT_BEFORE_ALIGN", "1").strip()
        if align_mode not in ("0", "1"):
            raise ValueError("DEEPFACE_YUNET_DETECT_BEFORE_ALIGN must be '0' or '1'")
        refinement = os.getenv("DEEPFACE_YUNET_REFINE_INPUT", "1").strip()
        if refinement not in ("0", "1"):
            raise ValueError("DEEPFACE_YUNET_REFINE_INPUT must be '0' or '1'")
        return cls(backend, threshold, align_mode == "1", refinement == "1")

    @property
    def detect_before_align(self) -> bool:
        return self.backend == "yunet" and self.yunet_detect_before_align

    @property
    def refine_input(self) -> bool:
        return self.detect_before_align and self.yunet_refine_input


def warm_up_models(
    settings: FaceDetectorSettings | None = None, emotion_model: str | None = None,
) -> Callable[..., Any]:
    """初始化检测器与分类器，返回已绑定配置的推理入口。"""
    settings = settings if settings is not None else FaceDetectorSettings.from_env()
    emotion_model = configured_emotion_model(emotion_model)
    configure_inference()
    if settings.backend == "yunet":
        os.environ["yunet_score_threshold"] = str(settings.yunet_score_threshold)
        # Upstream's download log may contain characters unavailable in Windows GBK pipes.
        verify_yunet_weights()

    detector = modeling.build_model(task="face_detector", model_name=settings.backend)
    detector.detect_faces(np.zeros((64, 64, 3), dtype=np.uint8))
    if emotion_model == "mobilefacenet":
        mobile = MobileFaceNet()
        analyze, classify = mobile.analyze, mobile.classify
    elif emotion_model == "enet_b2_7":
        classify = OnnxExpression(emotion_model).classify
        classify(np.zeros((64, 64, 3), dtype=np.uint8))
        analyze = partial(analyze_expression_crops, classify=classify)
    else:
        emotion = modeling.build_model(task="facial_attribute", model_name="Emotion")
        emotion.predict(np.zeros((224, 224, 3), dtype=np.float32))
        analyze, classify = demography.analyze, classify_deepface_crop
    if settings.detect_before_align:
        return partial(
            analyze_detected_faces, detector=detector, classify=classify,
            refine_input=settings.refine_input,
        )
    return partial(analyze, detector_backend=settings.backend)


def predict_faces(analyze: Callable[..., Any], image: np.ndarray) -> list[FaceEmotion]:
    """将推理结果校验成 API 数据，无人脸时返回空列表。"""
    try:
        predictions = analyze(
            img_path=image,
            actions=["emotion"],
            enforce_detection=True,
            silent=True,
        )
    except FaceNotDetected:
        return []
    return [FaceEmotion.model_validate(prediction) for prediction in predictions]


def classify_deepface_crop(image: np.ndarray) -> ExpressionScores:
    """用 DeepFace 原版表情模型分析已经裁好的人脸。"""
    analyze_crop = partial(demography.analyze, detector_backend="skip", align=False)
    result = predict_faces(analyze_crop, image)[0]
    return {"dominant_emotion": result.dominant_emotion, "emotion": dict(result.emotion)}


def analyze_detected_faces(
    *, img_path: np.ndarray, detector: Detector, classify: Callable[[np.ndarray], ExpressionScores],
    refine_input: bool = False, **_kwargs: object,
) -> list[dict[str, Any]]:
    """在原图定位人脸，再对齐和分类，同时保留原图坐标。"""
    output = []
    for face in detect_then_align(detector, img_path, refine_input=refine_input):
        area = face.facial_area
        output.append({
            "region": {"x": area.x, "y": area.y, "w": area.w, "h": area.h},
            **classify(face.img),
        })
    return output


def warm_up_source_models() -> dict[EmotionSource, Callable[..., Any]]:
    """按来源注册推理入口，同一个模型只预热一次。"""
    settings = FaceDetectorSettings.from_env()
    models = configured_source_models()
    analyzers = {model: warm_up_models(settings, model) for model in dict.fromkeys(models.values())}
    return {source: analyzers[model] for source, model in models.items()}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """模型预热完成后才让服务接收识别请求。"""
    application.state.analyzers = await run_in_threadpool(warm_up_source_models)
    try:
        yield
    finally:
        application.state.analyzers = None


app = FastAPI(title="Local Expression Web API", lifespan=lifespan)
app.add_middleware(
    LimitEmotionUploads, requests_per_minute=int(os.getenv("DEEPFACE_RATE_LIMIT_PER_MINUTE", "0"))
)
# 浏览器会拒绝把 text/plain 的 .mjs 加载为 JavaScript 模块。
add_type("text/javascript", ".mjs")
app.mount("/assets", StaticFiles(directory=PUBLIC_DIR / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "index.html", media_type="text/html")


@app.get("/camera", include_in_schema=False)
async def camera() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "camera.html", media_type="text/html")


@app.get("/healthz")
def healthz(request: Request) -> dict[str, str]:
    if getattr(request.app.state, "analyzers", None) is None:
        raise HTTPException(503, "识别服务尚未就绪。")
    return {"status": "ready"}


@app.post(
    EMOTION_PATH,
    responses={
        400: {"description": "图片文件无法读取"},
        408: {"description": "上传超时"},
        413: {"description": "文件大小或像素数超限"},
        429: {"description": "识别服务正忙"},
        500: {"description": "推理失败"},
        503: {"description": "识别服务尚未就绪"},
    },
)
def analyze_emotion(
    request: Request,
    img: Annotated[UploadFile, File(description="JPEG、PNG、BMP 或 WebP 图片，最大 10 MB")],
    source: Annotated[
        EmotionSource, Form(description="照片上传（photo）或摄像头帧（camera）")
    ] = "photo",
) -> EmotionResponse:
    """解码一张图片，按来源识别，并用解码后的尺寸和坐标返回结果。"""
    analyzers = getattr(request.app.state, "analyzers", None)
    if analyzers is None:
        raise HTTPException(503, "识别服务尚未就绪。")
    if img.size is not None and img.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "单张图片上限为 10 MB。")
    try:
        image = decode_image(img.file)
    except UploadError as err:
        raise HTTPException(err.status_code, str(err)) from err

    height, width = image.shape[:2]
    try:
        results = predict_faces(analyzers[source], image)
    except Exception as err:
        logger.exception("Emotion inference failed for upload source %s", source)
        raise HTTPException(500, "表情识别暂时失败，请稍后重试。") from err
    return EmotionResponse(image_width=width, image_height=height, results=results)
