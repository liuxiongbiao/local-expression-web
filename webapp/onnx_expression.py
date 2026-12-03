"""加载并校验第三方表情分类 ONNX 图，统一其输入和输出格式。"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from deepface.commons.onnx_utils import build_session
from deepface.models.demography.DemographyUtils import EMOTION_LABELS
from webapp.emotion_models import ExpressionScores, score_percentages, verify_model_weights


ENET_LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
FERPLUS_LABELS = ("neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ENET_INPUT_SIDE = 260
FERPLUS_INPUT_SIDE = 64


def enet_b2_7_input(crop: np.ndarray) -> np.ndarray:
    """转换成 ImageNet 标准化后的 NCHW RGB 张量。"""
    resized = cv2.resize(crop, (ENET_INPUT_SIDE, ENET_INPUT_SIDE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def ferplus_input(crop: np.ndarray) -> np.ndarray:
    """FER+ 接收保留 0 至 255 像素范围的单通道张量。"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = Image.fromarray(gray).resize(
        (FERPLUS_INPUT_SIDE, FERPLUS_INPUT_SIDE), Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.float32)[None, None]


@dataclass(frozen=True)
class ExpressionGraph:
    """描述一个固定版本的 ONNX 权重、类别顺序和预处理。"""

    filename: str
    source: str
    sha256: str
    size: int
    labels: tuple[str, ...]
    preprocess: Callable[[np.ndarray], np.ndarray]


EXPRESSION_GRAPHS = {
    "enet_b2_7": ExpressionGraph(
        filename="enet_b2_7.onnx",
        source=(
            "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/"
            "af833487321c3efdcb1768a91a6c656a1986fdf6/models/affectnet_emotions/onnx/enet_b2_7.onnx"
        ),
        sha256="7863032d8c0c0bc259aa0dd7b8ebf6b607af454e7a0ea82be2b37767914ecd0f",
        size=30_774_088,
        labels=ENET_LABELS,
        preprocess=enet_b2_7_input,
    ),
    "ferplus": ExpressionGraph(
        filename="emotion-ferplus-8.onnx",
        source=(
            "https://media.githubusercontent.com/media/onnx/models/4c46cd00fbdb7cd30b6c1c17ab54f2e1f4f7b177/"
            "validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
        ),
        sha256="a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
        size=35_040_571,
        labels=FERPLUS_LABELS,
        preprocess=ferplus_input,
    ),
}


def expression_scores(output: np.ndarray, labels: tuple[str, ...]) -> ExpressionScores:
    """映射成通用七类分数，FER+ 的轻蔑预测单独供评测使用。"""
    logits = np.asarray(output, dtype=np.float64).reshape(-1)
    if logits.shape != (len(labels),) or not np.isfinite(logits).all():
        raise ValueError(f"Expression model must return {len(labels)} finite logits")
    scores = score_percentages(logits, labels)
    highest = labels[int(logits.argmax())]
    result: ExpressionScores = {
        "dominant_emotion": highest if highest in EMOTION_LABELS else None,
        "emotion": {label: scores[label] for label in EMOTION_LABELS},
    }
    if "contempt" in scores:
        result["contempt_score"] = scores["contempt"]
    return result


class OnnxExpression:
    """为一个已注册模型保留推理会话，对外使用统一的分类接口。"""

    def __init__(self, name: str) -> None:
        self.graph = EXPRESSION_GRAPHS[name]
        verify_model_weights(
            self.graph.filename, self.graph.source, self.graph.sha256, self.graph.size, name,
        )
        self.session = build_session(file_name=self.graph.filename, source_url=self.graph.source)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def classify(self, crop: np.ndarray) -> ExpressionScores:
        tensor = self.graph.preprocess(crop)
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return expression_scores(output, self.graph.labels)
