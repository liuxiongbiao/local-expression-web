"""对原图做 YuNet 检测，再逐张裁剪和对齐人脸。"""

from collections.abc import Iterator
from dataclasses import replace
from math import atan2, ceil, cos, degrees, radians, sin

import cv2
import numpy as np

from deepface.models.Detector import DetectedFace, Detector, FacialAreaRegion
from deepface.models.face_detection.onnx.YuNet import INPUT_SIZE, NMS_THRESHOLD
from deepface.modules.detection import extract_face


LOW_LIGHT_GAMMA = 0.65
LOW_LIGHT_LUT = np.rint(255 * (np.arange(256) / 255) ** LOW_LIGHT_GAMMA).astype(np.uint8)
BRIGHTNESS_SAMPLE_SIDE = 64
LOW_LIGHT_THRESHOLD = 64  # 灰度中位数，范围为 0 到 255。
RECOVERY_TILE_FRACTION = 0.60  # 回查窗口占原图各边的比例。
MAX_FRONTAL_TILT_DEGREES = 12
MAX_ALIGNMENT_ANGLE_DEGREES = 45
MIN_EYE_SEPARATION_FRACTION = 0.15  # 双眼水平距离占脸宽的下限。
SIDE_VIEW_EYE_OFFSET_FRACTION = 0.075  # 眼睛中点偏离框中心的脸宽比例。
EDGE_DISTANCE_FRACTION = 0.03  # 相对短边的靠边判断阈值，下限为 2 像素。
CROP_PADDING_X_FRACTION = 0.12
CROP_PADDING_Y_FRACTION = 0.06


def clip_regions(
    regions: list[FacialAreaRegion], width: int, height: int,
) -> list[FacialAreaRegion]:
    """将矩形限制在图像边界内，剔除没有有效像素的区域。"""
    clipped = []
    for area in regions:
        x, y = max(0, area.x), max(0, area.y)
        w = min(width, area.x + area.w) - x
        h = min(height, area.y + area.h) - y
        if w > 0 and h > 0:
            clipped.append(replace(area, x=x, y=y, w=w, h=h))
    return clipped


def restore_tile_region(
    area: FacialAreaRegion, x: int, y: int, scale_x: float, scale_y: float,
) -> FacialAreaRegion:
    """将局部缩放图上的矩形和关键点还原成原图像素坐标。"""
    def point(local: tuple[int, int] | None) -> tuple[int, int] | None:
        if local is None:
            return None
        return x + round(local[0] * scale_x), y + round(local[1] * scale_y)

    left = x + round(area.x * scale_x)
    top = y + round(area.y * scale_y)
    right = x + round((area.x + area.w) * scale_x)
    bottom = y + round((area.y + area.h) * scale_y)
    return replace(
        area, x=left, y=top, w=right - left, h=bottom - top,
        left_eye=point(area.left_eye), right_eye=point(area.right_eye), nose=point(area.nose),
        mouth_left=point(area.mouth_left), mouth_right=point(area.mouth_right),
    )


def recover_regions(detector: Detector, image: np.ndarray) -> list[FacialAreaRegion]:
    """常规检测落空时，先尝试低光补偿，再放大局部回查。"""
    height, width = image.shape[:2]
    thumbnail = cv2.resize(
        image, (BRIGHTNESS_SAMPLE_SIDE, BRIGHTNESS_SAMPLE_SIDE), interpolation=cv2.INTER_AREA,
    )
    if np.median(cv2.cvtColor(thumbnail, cv2.COLOR_BGR2GRAY)) < LOW_LIGHT_THRESHOLD:
        image = cv2.LUT(image, LOW_LIGHT_LUT)
        lit_regions = clip_regions(detector.detect_faces(image), width, height)
        if lit_regions:
            return lit_regions

    # 放大相互重叠的窗口，让远处小脸在检测输入里占更多像素。
    tile_width = max(1, round(width * RECOVERY_TILE_FRACTION))
    tile_height = max(1, round(height * RECOVERY_TILE_FRACTION))
    zoom = INPUT_SIZE / max(tile_width, tile_height)
    scaled_width = max(1, round(tile_width * zoom))
    scaled_height = max(1, round(tile_height * zoom))
    interpolation = cv2.INTER_LINEAR if zoom > 1 else cv2.INTER_AREA
    regions = []
    for y in (0, height - tile_height):
        for x in (0, width - tile_width):
            tile = image[y:y + tile_height, x:x + tile_width]
            scaled = cv2.resize(tile, (scaled_width, scaled_height), interpolation=interpolation)
            regions.extend(
                restore_tile_region(
                    area, x, y, tile_width / scaled_width, tile_height / scaled_height,
                )
                for area in detector.detect_faces(scaled)
            )

    regions = clip_regions(regions, width, height)
    if len(regions) < 2:
        return regions
    # 同一张脸可能出现在多个窗口里，用 NMS 合并重叠候选框。
    keep = cv2.dnn.NMSBoxes(
        [[area.x, area.y, area.w, area.h] for area in regions],
        [area.confidence or 0.0 for area in regions], 0.0, NMS_THRESHOLD,
    )
    return [regions[int(index)] for index in np.asarray(keep).reshape(-1)]


def crop_with_context(image: np.ndarray, area: FacialAreaRegion) -> np.ndarray | None:
    """给侧脸、倾斜或靠边的人脸保留额外边缘，普通正脸走原有裁剪。"""
    height, width = image.shape[:2]
    left_eye, right_eye = area.left_eye, area.right_eye
    eyes_in_frame = left_eye is not None and right_eye is not None and all(
        0 <= x < width and 0 <= y < height for x, y in (left_eye, right_eye)
    )
    angle = 0.0
    side_view = False
    if eyes_in_frame:
        dx = left_eye[0] - right_eye[0]
        dy = left_eye[1] - right_eye[1]
        eyes_in_frame = dx >= MIN_EYE_SEPARATION_FRACTION * area.w
        if eyes_in_frame:
            angle = degrees(atan2(dy, dx))
            eye_midpoint = (left_eye[0] + right_eye[0]) / 2
            eye_offset_px = abs(eye_midpoint - (area.x + area.w / 2))
            side_view = eye_offset_px >= SIDE_VIEW_EYE_OFFSET_FRACTION * area.w

    edge_distance = min(area.x, area.y, width - area.x - area.w, height - area.y - area.h)
    near_edge = edge_distance <= max(2, round(EDGE_DISTANCE_FRACTION * min(area.w, area.h)))
    if eyes_in_frame and not side_view and not near_edge and abs(angle) < MAX_FRONTAL_TILT_DEGREES:
        return None

    pad_x = round(CROP_PADDING_X_FRACTION * area.w)
    pad_y = round(CROP_PADDING_Y_FRACTION * area.h)
    left, top = max(0, area.x - pad_x), max(0, area.y - pad_y)
    right, bottom = min(width, area.x + area.w + pad_x), min(height, area.y + area.h + pad_y)
    if angle == 0 or abs(angle) > MAX_ALIGNMENT_ANGLE_DEGREES:
        return image[top:bottom, left:right]

    crop_width, crop_height = right - left, bottom - top
    center = ((left + right - 1) / 2, (top + bottom - 1) / 2)
    # 扩大仿射输出画布，保留旋转后矩形的四角。
    theta = radians(angle)
    dst_width = ceil(crop_width * abs(cos(theta)) + crop_height * abs(sin(theta)))
    dst_height = ceil(crop_width * abs(sin(theta)) + crop_height * abs(cos(theta)))
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0, 2] += (dst_width - 1) / 2 - center[0]
    matrix[1, 2] += (dst_height - 1) / 2 - center[1]
    return cv2.warpAffine(
        image, matrix, (dst_width, dst_height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
    )


def align_face_crop(
    image: np.ndarray, area: FacialAreaRegion, *, refine_input: bool = False,
) -> DetectedFace:
    if refine_input:
        crop = crop_with_context(image, area)
        if crop is not None:
            return DetectedFace(img=crop, facial_area=area, confidence=area.confidence or 0)
    return extract_face(
        facial_area=area, img=image, align=True, expand_percentage=0,
        width_border=0, height_border=0, detector_backend="yunet",
    )


def detect_then_align(
    detector: Detector, image: np.ndarray, *, refine_input: bool = False,
) -> Iterator[DetectedFace]:
    """依次返回非空的人脸裁图，同时保留原图上的检测坐标。"""
    height, width = image.shape[:2]
    # YuNet 会截断缩放尺寸，短边不足一个像素时跳过检测。
    resize_ratio = INPUT_SIZE / max(1, height, width)
    if int(min(height, width) * resize_ratio) == 0:
        return
    areas = clip_regions(detector.detect_faces(image), width, height)
    if refine_input and not areas:
        areas = recover_regions(detector, image)
    for area in areas:
        # 扩边只用于单人场景，避免邻近人脸进入分类裁图。
        face = align_face_crop(image, area, refine_input=refine_input and len(areas) == 1)
        if face.img.size:
            yield face
