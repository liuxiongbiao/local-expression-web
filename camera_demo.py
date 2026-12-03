"""用 OpenCV 显示摄像头画面、逐人检测框和表情分数。"""

import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from deepface import DeepFace
from deepface.modules.exceptions import FaceNotDetected


EMOTION_CN = {
    "angry": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "高兴",
    "sad": "悲伤",
    "surprise": "惊讶",
    "neutral": "平静",
}


def annotate_frame(
    frame: np.ndarray, results: list[dict], font: ImageFont.FreeTypeFont,
) -> np.ndarray:
    """保留原始人脸坐标，在视频右侧为每张脸留出分数区。"""
    if not results:
        return frame

    height, width = frame.shape[:2]
    line_height = 26
    panel_width = 210
    section_height = (len(EMOTION_CN) + 1) * line_height + 12
    rows_per_column = max(1, height // section_height)
    columns = (len(results) + rows_per_column - 1) // rows_per_column
    canvas_size = (width + columns * panel_width, max(height, section_height))
    image = Image.new("RGB", canvas_size, (24, 24, 24))
    image.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(image)
    green = (0, 255, 0)

    for index, result in enumerate(results):
        region = result["region"]
        x, y, w, h = (region[key] for key in ("x", "y", "w", "h"))
        emotion = result["dominant_emotion"]
        scores = result["emotion"]
        name = EMOTION_CN.get(emotion, emotion)
        draw.rectangle((x, y, x + w, y + h), outline=green, width=2)
        draw.text(
            (x, max(y - 30, 0)), f"{index + 1}. {name} {scores[emotion]:.1f}%",
            font=font, fill=green,
        )

        column, row = divmod(index, rows_per_column)
        left = width + column * panel_width + 10
        top = row * section_height + 6
        draw.text((left, top), f"人脸 {index + 1}", font=font, fill=green)
        sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        for line, (label, score) in enumerate(sorted_scores, start=1):
            draw.text(
                (left, top + line * line_height), f"{EMOTION_CN.get(label, label)} {score:.1f}%",
                font=font, fill=(235, 235, 235),
            )

    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main() -> None:
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开摄像头，请检查摄像头权限")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print("摄像头已启动，按 Q 键退出")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("读取摄像头画面失败")
                break

            frame = cv2.flip(frame, 1)
            start_time = time.perf_counter()
            try:
                results = DeepFace.analyze(
                    img_path=frame, actions=["emotion"], detector_backend="opencv",
                    enforce_detection=True, silent=True,
                )
            except FaceNotDetected:
                results = []

            frame = annotate_frame(frame, results, font)
            elapsed = time.perf_counter() - start_time
            fps = 1 / max(elapsed, 0.000001)
            cv2.putText(
                frame, f"Process FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )
            cv2.imshow("DeepFace Emotion Recognition", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
