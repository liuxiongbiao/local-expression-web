# 阶段 2 人脸检测优化交付报告

YuNet 在阈值 0.85 时对上了全部 8 个照片标注人脸，Haar 对上 7 个。YuNet 框住了帽檐下的人，去掉了两个背景误框，并保留了相邻的两张脸。建议先审核 YuNet 0.85。部署默认值暂定为 `opencv`，可通过环境变量开启 YuNet。

## 改动与实现

- `webapp/main.py` 使用 `DEEPFACE_FACE_DETECTOR` 选择 `opencv` 或 `yunet`。图片与摄像头共用 `POST /api/emotion`。预热和请求推理使用同一检测器，配置值无效时启动日志会列出环境变量名和允许的取值。
- `deploy/Dockerfile` 在构建时加载两种检测器及现有 DeepFace Emotion 模型，并校验 YuNet 和 Emotion 的 ONNX 权重 SHA-256。Haar 的级联文件随 OpenCV 安装。
- `deploy/compose.yml`、`deploy/.env.example`、`deploy/README.md` 提供检测器、YuNet 阈值和回退配置。`tests/web/test_emotion_api.py` 验证配置校验、预热和请求推理。

## 对照结果

在同一台 Intel Core i9-14900HX Windows 机器上，使用 ONNX Runtime CPU 和 OpenCV 5.1.0 运行同一清单。匹配阈值为 IoU 0.5。每个输入预热一次后计时三次，照片每组 24 次，合成视频每组 9 次。耗时包含人脸检测、表情推理和结果整理。网络耗时和摄像头采集耗时另行测量。

| 检测器 | 照片框对 | 照片漏检 | 照片背景误检框 | 照片重复框 | 照片 P50 / P95 | 视频 P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| Haar | 7/8 | 1 | 2 | 0 | 26.24 / 312.47 ms | 33.41 / 35.30 ms |
| YuNet 0.80 | 8/8 | 0 | 0 | 0 | 31.19 / 155.73 ms | 27.93 / 65.32 ms |
| YuNet 0.85 | 8/8 | 0 | 0 | 0 | 30.73 / 164.17 ms | 26.59 / 40.98 ms |
| YuNet 0.90 | 7/8 | 1 | 0 | 0 | 24.73 / 133.55 ms | 25.78 / 62.57 ms |

| 回归样例 | Haar | YuNet 0.85 |
|---|---|---|
| 仓库单人图 | 1 人 | 1 人 |
| 仓库双人图，人物头部有转动 | 2 人 | 2 人 |
| 降亮度样例 | 1 人 | 1 人 |
| 远距离样例 | 1 人 | 1 人 |
| 相邻双人 | 2 人 | 2 人 |
| 空白背景 | 0 框 | 0 框 |
| 帽檐截图 | 左侧背景 1 框，人物漏检 | 人脸 1 框，与标注 IoU 0.591 |
| 帽檐截图的树丛、岩石裁图 | 背景 1 框 | 0 框 |
| 合成短视频 | 3 帧均框对，按稳定片段计 1 人 | 3 帧均框对，按稳定片段计 1 人 |

帽檐样例中，Haar 将 `(6, 151, 66, 66)` 的背景框判为 `fear`。YuNet 0.85 在 `(157, 129, 110, 134)` 框到人物并输出 `happy`，0.90 漏检。帽檐样例只标注了人脸位置。换检测器后，双人图右侧人脸的模型输出也从 `sad` 变成了 `angry`，该图只用于验证人脸框。

从 0.80 提到 0.85，当前样本的检测结果相同。帽檐截图中分数最高的候选约为 0.899，因此暂定 0.85 作为审核起点。两张纯背景样例都通过，后续扩大背景集和遮挡场景才能确定阈值的适用范围。

在本地记录了内置非极大值抑制前后的候选数。它使用 0.30 的重叠阈值，帽檐样例由 5 个候选保留 1 个，相邻双人由 14 个候选保留 2 个。四组的返回结果均未复现同一张脸出两框，网页沿用内置去重。 [项目 YuNet 实现](https://github.com/serengil/deepface/blob/632617bfae55a9cc4d100bfbb9535249954d57a8/deepface/models/face_detection/onnx/YuNet.py) · [OpenCV NMSBoxes 文档](https://docs.opencv.org/4.13.0/d6/d0f/group__dnn.html)

四组均判对了有标签的 2 个照片目标和 1 个视频目标，全部标签为 `happy`，来自同一仓库样例及衍生素材。照片和视频各自的 95% 验收仍需补齐不同人员的七类表情标注、真实侧脸和远距离照片，以及使用目标摄像头在实际光照下录制的稳定表情片段。P95 来自本轮少量样本，包含高分辨率照片的处理波动。

## 测试与复跑

- `python -B -m unittest discover -s tests/web -v` 的 16 项测试通过。用无效检测器值启动 Uvicorn 时，启动按预期失败，日志指出了变量 `DEEPFACE_FACE_DETECTOR` 和合法取值。
- Windows 通过 Uvicorn 在本地回环端口启动。Linux x86-64 通过 Docker Desktop 构建和启动，Compose 的 `app` 在内部网络中从镜像加载权重。两边都完成了 `opencv → yunet 0.85 → opencv`，每次切换后都通过健康检查、单人返回 1 张脸、双人返回 2 张脸和空白返回 0 张脸。有人脸时均返回七类得分。
- 两边的帽檐截图分别返回横坐标 `6 → 157 → 6`，验证了运行中的 API 应用了检测器选择。此次容器验收使用了独立 Compose 项目，端口未暴露到主机。实际摄像头、Caddy 公网 HTTPS 和目标服务器仍待对应阶段验收。

使用阶段 1 的生成命令准备清单，然后从仓库根目录运行下方命令。原始数据保存在 Haar（本地文件 `benchmarks/results/emotion/compare-opencv.json`）、YuNet 0.80（本地文件 `benchmarks/results/emotion/compare-yunet-0.80.json`）、YuNet 0.85（本地文件 `benchmarks/results/emotion/compare-yunet-0.85.json`） 和 YuNet 0.90（本地文件 `benchmarks/results/emotion/compare-yunet-0.90.json`）。

```powershell
# 在仓库根目录运行

$env:PYTHONIOENCODING = 'utf-8'
$manifest = 'benchmarks/results/emotion/regression/manifest.json'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate $manifest --detector opencv --report benchmarks/results/emotion/compare-opencv.json --repeats 3
foreach ($threshold in @('0.80', '0.85', '0.90')) {
    .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate $manifest --detector yunet --yunet-threshold $threshold --report "benchmarks/results/emotion/compare-yunet-$threshold.json" --repeats 3
}
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
```

Windows 可用下面的命令启动。首行环境变量复用本轮缓存的权重。新检出可省略这一行，使用本机默认模型目录。在另一窗口运行健康检查并分别提交仓库单人和双人样图。切回时按 `Ctrl+C` 结束此次启动，将 `DEEPFACE_FACE_DETECTOR` 设为 `opencv` 后重跑 Uvicorn 命令。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

```powershell
curl.exe --fail http://127.0.0.1:8001/healthz
curl.exe --fail -F "img=@tests/web/fixtures/single.png" http://127.0.0.1:8001/api/emotion
curl.exe --fail -F "img=@tests/web/fixtures/pair.png" http://127.0.0.1:8001/api/emotion
```

从 Windows PowerShell 可通过 Docker Desktop 的 Linux 容器复验构建、启动、切换和回退。构建镜像后，本地 API 验证脚本（本地文件 `benchmarks/results/emotion/verify_detector_runtime.py`） 会执行三次启动并为每次检查两张人脸样图、空白图和帽檐截图。脚本使用本轮生成的本地回归文件和截图路径。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_SITE_ADDRESS = 'localhost'
$env:DEEPFACE_RELEASE = 'detector-check'
docker compose --project-name deepface-detector-check -f deploy/compose.yml config --quiet
docker compose --project-name deepface-detector-check -f deploy/compose.yml build app
.\.venv\Scripts\python.exe -B benchmarks/results/emotion/verify_detector_runtime.py windows
.\.venv\Scripts\python.exe -B benchmarks/results/emotion/verify_detector_runtime.py docker
```

使用 Compose 部署时，在对应环境的 `deploy/.env` 设定 `DEEPFACE_FACE_DETECTOR=yunet` 和 `DEEPFACE_YUNET_SCORE_THRESHOLD=0.85`，运行 `docker compose up -d --no-build --wait --wait-timeout 120 app`。切回时改设 `DEEPFACE_FACE_DETECTOR=opencv` 后运行同一命令。 [部署说明](../../deploy/README.md)
