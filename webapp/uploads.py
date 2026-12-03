"""处理识别接口的上传限额、并发控制和图片解码。"""

import asyncio
from math import ceil
from threading import BoundedSemaphore
from time import monotonic
from typing import BinaryIO

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from starlette._utils import get_route_path
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from webapp.image_rendering import oriented_rgb

EMOTION_PATH = "/api/emotion"
MAX_UPLOAD_BYTES = 10_000_000
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 64 * 1024  # 预留 multipart 的头部和边界。
MAX_IMAGE_PIXELS = 16_000_000
UPLOAD_TIMEOUT_SECONDS = 15
IMAGE_FORMATS = ("JPEG", "PNG", "BMP", "WEBP")
RATE_WINDOW_SECONDS = 60
MAX_RATE_CLIENTS = 4096


class UploadError(ValueError):
    """把上传或解码失败转换成可返回给客户端的状态码。"""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def decode_image(upload: BinaryIO) -> NDArray[np.uint8]:
    """校正方向后输出 DeepFace 使用的 BGR 像素数组。"""
    try:
        with Image.open(upload, formats=IMAGE_FORMATS) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise UploadError(413, "图片超过 1600 万像素。")
            return cv2.cvtColor(np.asarray(oriented_rgb(image)), cv2.COLOR_RGB2BGR)
    except UploadError:
        raise
    except Image.DecompressionBombError as err:
        raise UploadError(413, "图片超过 1600 万像素。") from err
    except (OSError, SyntaxError, ValueError, cv2.error) as err:
        raise UploadError(400, "无法读取图片，请上传有效的 JPEG、PNG、BMP 或 WebP 文件。") from err


async def read_request_body(receive: Receive) -> bytes | None:
    """在体积与时间上限内读取请求体，客户端断开时返回 None。"""
    body = bytearray()
    try:
        async with asyncio.timeout(UPLOAD_TIMEOUT_SECONDS):
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return None
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise UploadError(413, "上传请求过大，单张图片上限为 10 MB。")
                body.extend(chunk)
                if not message.get("more_body", False):
                    return bytes(body)
    except TimeoutError as err:
        raise UploadError(408, "图片上传超时，请重试。") from err


class LimitEmotionUploads:
    """只限制识别上传，并支持按 IP 计算每分钟配额。"""

    def __init__(self, app: ASGIApp, requests_per_minute: int = 0) -> None:
        if requests_per_minute < 0:
            raise ValueError("DEEPFACE_RATE_LIMIT_PER_MINUTE must be nonnegative")
        self.app = app
        self.admission = BoundedSemaphore(1)
        self.requests_per_minute = requests_per_minute
        self.rate_window = -1
        self.requests_by_address: dict[str, int] = {}

    def retry_after(self, address: str) -> int:
        now = monotonic()
        window = int(now // RATE_WINDOW_SECONDS)
        if self.rate_window != window:
            self.rate_window = window
            self.requests_by_address.clear()

        count = self.requests_by_address.get(address, 0)
        client_limit_reached = count == 0 and len(self.requests_by_address) >= MAX_RATE_CLIENTS
        if count >= self.requests_per_minute or client_limit_reached:
            return ceil((window + 1) * RATE_WINDOW_SECONDS - now)
        self.requests_by_address[address] = count + 1
        return 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not (
            scope["type"] == "http"
            and scope["method"] == "POST"
            and get_route_path(scope) == EMOTION_PATH
        ):
            await self.app(scope, receive, send)
            return

        if self.requests_per_minute:
            client = scope.get("client")
            retry = self.retry_after(client[0] if client else "unknown")
            if retry:
                await JSONResponse(
                    {"detail": "当前 IP 的识别请求过于频繁，请稍后重试。"},
                    status_code=429,
                    headers={"Retry-After": str(retry)},
                )(scope, receive, send)
                return

        if not self.admission.acquire(blocking=False):
            await JSONResponse(
                {"detail": "识别服务正忙，请稍后重试。"},
                status_code=429,
                headers={"Retry-After": "1"},
            )(scope, receive, send)
            return

        try:
            try:
                buffered_body = await read_request_body(receive)
            except UploadError as err:
                await JSONResponse({"detail": str(err)}, status_code=err.status_code)(
                    scope, receive, send
                )
                return
            if buffered_body is None:
                return

            # 把已校验体积的内容交还给 FastAPI 的 multipart 解析器。
            async def replay_body() -> Message:
                nonlocal buffered_body
                if buffered_body is None:
                    return await receive()
                buffered_message = {"type": "http.request", "body": buffered_body}
                buffered_body = None
                return buffered_message

            await self.app(scope, replay_body, send)
        finally:
            self.admission.release()
