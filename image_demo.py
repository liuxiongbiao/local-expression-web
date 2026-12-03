"""用 Tkinter 选择照片并显示本地表情识别结果。"""

import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

from deepface import DeepFace
from deepface.modules.exceptions import FaceNotDetected
from webapp.image_rendering import oriented_rgb

# 中文表情映射
EMOTION_CN = {
    "angry": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "高兴",
    "sad": "悲伤",
    "surprise": "惊讶",
    "neutral": "中性"
}

# 中文字体
font = ImageFont.truetype(
    "C:/Windows/Fonts/msyh.ttc", 24
)

# 全局图片对象
original_image = None
result_image = None


def show_image(image, label):
    """在窗口中显示图片"""

    preview = image.copy()
    preview.thumbnail((520, 480))

    photo = ImageTk.PhotoImage(preview)

    label.config(image=photo, text="")
    label.image = photo


def select_image():
    """选择本地图片"""

    global original_image, result_image

    file_path = filedialog.askopenfilename(
        title="选择需要识别的图片",
        filetypes=[
            ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("所有文件", "*.*")
        ]
    )

    if not file_path:
        return

    try:
        # 支持中文路径，并处理图片旋转方向
        with Image.open(file_path) as image:
            selected_image = oriented_rgb(image)

        show_image(selected_image, original_label)
        original_image = selected_image

        result_image = None

        # 清空之前的识别结果
        result_label.config(
            image="",
            text="等待识别"
        )
        result_label.image = None

        result_text.delete("1.0", tk.END)

        status_label.config(
            text="图片加载成功，请点击开始识别"
        )

    except Exception as e:
        messagebox.showerror("图片读取失败", str(e))


def analyze_image():
    """执行表情识别"""

    global result_image

    if original_image is None:
        messagebox.showwarning(
            "提示", "请先选择图片"
        )
        return

    try:
        status_label.config(text="正在进行表情识别...")
        root.update_idletasks()

        # 清空旧结果
        result_image = None
        result_label.config(image="", text="正在识别")
        result_label.image = None
        result_text.delete("1.0", tk.END)

        # 转换为 OpenCV 格式
        frame = cv2.cvtColor(
            np.array(original_image),
            cv2.COLOR_RGB2BGR
        )

        # 调用 DeepFace 表情识别
        results = DeepFace.analyze(
            img_path=frame,
            actions=["emotion"],
            detector_backend="opencv",
            enforce_detection=True,
            silent=True
        )

        # 复制图片，避免修改原始图片
        annotated_image = original_image.copy()
        draw = ImageDraw.Draw(annotated_image)

        # 遍历所有人脸
        for index, result in enumerate(results):

            region = result["region"]

            x = region["x"]
            y = region["y"]
            w = region["w"]
            h = region["h"]

            # 获取表情分类结果
            emotion = result["dominant_emotion"]
            scores = result["emotion"]
            score = scores[emotion]

            emotion_cn = EMOTION_CN.get(
                emotion, emotion
            )

            # 绘制人脸检测框
            draw.rectangle(
                (x, y, x + w, y + h),
                outline=(0, 255, 0),
                width=3
            )

            # 绘制中文表情标签
            draw.text(
                (x, max(y - 30, 0)),
                f"{index + 1}. {emotion_cn}: {score:.1f}%",
                font=font,
                fill=(0, 255, 0),
                stroke_width=1,
                stroke_fill=(0, 0, 0)
            )

            # 输出主要表情
            result_text.insert(
                tk.END,
                f"人脸 {index + 1}\n"
                f"主要表情：{emotion_cn}\n"
                f"分类得分：{score:.2f}%\n\n"
            )

            # 对七种表情得分进行排序
            sorted_scores = sorted(
                scores.items(),
                key=lambda item: item[1],
                reverse=True
            )

            # 输出所有表情得分
            for name, value in sorted_scores:

                name_cn = EMOTION_CN.get(name, name)

                result_text.insert(
                    tk.END,
                    f"{name_cn}：{value:.2f}%\n"
                )

            result_text.insert(
                tk.END,
                "\n" + "-" * 28 + "\n\n"
            )

        # 保存识别结果对象
        result_image = annotated_image

        # 显示识别后的图片
        show_image(result_image, result_label)

        status_label.config(
            text=f"识别完成，共检测到 {len(results)} 张人脸"
        )

    except FaceNotDetected:
        result_label.config(text="未检测到人脸")
        status_label.config(text="未检测到人脸，请选择清晰的人脸照片")
    except Exception as e:
        result_label.config(text="识别失败")
        status_label.config(text="识别失败")
        messagebox.showerror("识别失败", str(e))


def save_image():
    """保存识别结果图片"""

    if result_image is None:
        messagebox.showwarning(
            "提示", "请先完成图片识别"
        )
        return

    file_path = filedialog.asksaveasfilename(
        title="保存识别结果",
        defaultextension=".png",
        filetypes=[
            ("PNG 图片", "*.png"),
            ("JPEG 图片", "*.jpg")
        ]
    )

    if not file_path:
        return

    try:
        result_image.save(file_path)

        messagebox.showinfo(
            "保存成功",
            f"图片已保存至：\n{file_path}"
        )

    except Exception as e:
        messagebox.showerror("保存失败", str(e))


# =========================
# 创建图形界面
# =========================

root = tk.Tk()

root.title("DeepFace 图片表情识别系统")
root.geometry("1400x800")

# 页面标题
tk.Label(
    root,
    text="DeepFace 图片表情识别系统",
    font=("Microsoft YaHei", 22, "bold")
).pack(pady=15)

# 按钮区域
button_frame = tk.Frame(root)
button_frame.pack(pady=10)

tk.Button(
    button_frame,
    text="选择图片",
    command=select_image,
    font=("Microsoft YaHei", 12),
    width=14,
    height=2
).pack(side=tk.LEFT, padx=10)

tk.Button(
    button_frame,
    text="开始识别",
    command=analyze_image,
    font=("Microsoft YaHei", 12),
    width=14,
    height=2
).pack(side=tk.LEFT, padx=10)

tk.Button(
    button_frame,
    text="保存结果",
    command=save_image,
    font=("Microsoft YaHei", 12),
    width=14,
    height=2
).pack(side=tk.LEFT, padx=10)

# 状态提示
status_label = tk.Label(
    root,
    text="请选择需要识别的图片",
    font=("Microsoft YaHei", 12)
)
status_label.pack(pady=10)

# 主内容区域
content = tk.Frame(root)
content.pack(
    fill=tk.BOTH,
    expand=True,
    padx=15,
    pady=15
)

# 原始图片区域
original_frame = tk.LabelFrame(
    content,
    text="原始图片",
    font=("Microsoft YaHei", 12)
)
original_frame.pack(
    side=tk.LEFT,
    fill=tk.BOTH,
    expand=True,
    padx=5
)

original_label = tk.Label(
    original_frame,
    text="尚未选择图片"
)
original_label.pack(expand=True)

# 识别图片区域
result_frame = tk.LabelFrame(
    content,
    text="识别结果",
    font=("Microsoft YaHei", 12)
)
result_frame.pack(
    side=tk.LEFT,
    fill=tk.BOTH,
    expand=True,
    padx=5
)

result_label = tk.Label(
    result_frame,
    text="等待识别"
)
result_label.pack(expand=True)

# 表情得分区域
score_frame = tk.LabelFrame(
    content,
    text="表情分析结果",
    font=("Microsoft YaHei", 12)
)
score_frame.pack(
    side=tk.RIGHT,
    fill=tk.Y,
    padx=5
)

scrollbar = tk.Scrollbar(score_frame)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

result_text = tk.Text(
    score_frame,
    width=25,
    font=("Microsoft YaHei", 12),
    yscrollcommand=scrollbar.set
)
result_text.pack(
    side=tk.LEFT,
    fill=tk.Y,
    expand=True
)

scrollbar.config(command=result_text.yview)

# 启动程序
root.mainloop()
