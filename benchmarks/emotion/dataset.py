"""Manifest validation and media loading for the local emotion benchmark."""

from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from math import ceil, floor, isfinite
from pathlib import Path
from typing import Annotated, Literal, Self

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from webapp.main import Emotion, Region
from webapp.uploads import MAX_UPLOAD_BYTES, decode_image

# 与浏览器摄像头页的采样参数对应。间隔为秒，尺寸为像素，画质为百分制。
CAMERA_FRAME_INTERVAL = 0.5
CAMERA_LONG_EDGES = (640, 960)
CAMERA_JPEG_QUALITY = 85


class AnnotationRegion(Region):
    model_config = ConfigDict(extra="forbid")
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    person_id: str = Field(min_length=1)
    region: AnnotationRegion
    emotion: Emotion | None = None


class FaceAnnotations(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    # None is unlabeled. An empty list is a labeled negative.
    faces: list[Annotation] | None = None

    @model_validator(mode="after")
    def validate_ids(self) -> Self:
        ids = [face.person_id for face in self.faces or []]
        if len(ids) != len(set(ids)):
            raise ValueError("A person may be annotated once per image or frame")
        return self


class PhotoSample(FaceAnnotations):
    kind: Literal["photo"]
    id: str = Field(min_length=1)
    path: Path
    scene: str = Field(min_length=1)


class VideoFrame(FaceAnnotations):
    time_s: FiniteFloat = Field(ge=0)


class VideoSample(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    kind: Literal["video"]
    id: str = Field(min_length=1)
    path: Path
    scene: str = Field(min_length=1)
    start_s: FiniteFloat = Field(ge=0)
    end_s: FiniteFloat = Field(gt=0)
    frames: list[VideoFrame] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_segment(self) -> Self:
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be greater than start_s")
        previous = -1.0
        labels: dict[str, Emotion] = {}
        for frame in self.frames or []:
            if frame.time_s <= previous or not self.start_s <= frame.time_s < self.end_s:
                raise ValueError("Frame times must be increasing within [start_s, end_s)")
            previous = frame.time_s
            for face in frame.faces or []:
                if face.emotion is None:
                    continue
                if labels.setdefault(face.person_id, face.emotion) != face.emotion:
                    raise ValueError(f"Unequal labels in stable segment for {face.person_id}")
        return self


Sample = Annotated[PhotoSample | VideoSample, Field(discriminator="kind")]


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[Sample] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_ids(self) -> Self:
        ids = [sample.id for sample in self.samples]
        if len(ids) != len(set(ids)):
            raise ValueError("Sample IDs must be unique")
        return self


@dataclass
class InputFrame:
    image: np.ndarray
    faces: list[Annotation] | None
    source_width: int
    source_height: int
    requested_time_s: float | None = None
    frame_index: int | None = None
    nominal_time_s: float | None = None
    jpeg_bytes: int | None = None


def video_inputs(path: Path, sample: VideoSample, long_edge: int) -> Iterator[InputFrame]:
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read the video or its frame rate: {path}")
        if count > 0 and sample.end_s > count / fps + 1e-6:
            raise ValueError("The annotated segment extends past the video duration")

        scheduled = sample.frames
        if scheduled is None:
            steps = ceil((sample.end_s - sample.start_s) / CAMERA_FRAME_INTERVAL)
            scheduled = [
                VideoFrame(time_s=sample.start_s + index * CAMERA_FRAME_INTERVAL)
                for index in range(steps)
                if sample.start_s + index * CAMERA_FRAME_INTERVAL < sample.end_s
            ]
        used_indices: set[int] = set()
        for frame in scheduled:
            index = floor(frame.time_s * fps + 1e-6)
            if index in used_indices:
                if sample.frames is not None:
                    raise ValueError("Multiple annotations refer to the same decoded frame")
                continue
            used_indices.add(index)
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Could not seek to video frame {index}")
            ok, image = capture.read()
            if not ok or image is None:
                raise ValueError(f"Could not decode video frame {index}")
            height, width = image.shape[:2]
            scale = min(1.0, long_edge / max(width, height))
            if scale < 1.0:
                image = cv2.resize(
                    image, (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, CAMERA_JPEG_QUALITY])
            if not ok:
                raise ValueError(f"Could not encode video frame {index} as JPEG")
            with BytesIO(jpeg.tobytes()) as encoded:
                yield InputFrame(
                    decode_image(encoded), frame.faces, width, height,
                    frame.time_s, index, index / fps, int(jpeg.size),
                )
    finally:
        capture.release()


def inputs(sample: Sample, root: Path, camera_long_edge: int = CAMERA_LONG_EDGES[0]) -> Iterator[InputFrame]:
    path = root / sample.path
    if not path.is_file():
        raise ValueError(f"Media file not found: {path}")
    if isinstance(sample, VideoSample):
        yield from video_inputs(path, sample, camera_long_edge)
        return
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Photo exceeds the API upload limit")
    with path.open("rb") as file:
        image = decode_image(file)
    height, width = image.shape[:2]
    yield InputFrame(image, sample.faces, width, height)
