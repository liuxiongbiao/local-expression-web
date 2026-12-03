# YuNet 远距离人脸检测改进报告

在 YuNet 0.85 的同一组六帧上，远距离小脸从 **0/6** 帧框对提高到 **6/6**。两种表情模型都判对了恢复的六帧。新路径可通过环境变量开启，供本地审核。

## 实现

旧路径先给整幅画面补黑边，再交给 YuNet 缩放，远处约 22–23×27 像素的人脸在模型输入里只剩约 11×14 像素。新路径先在原始上传帧上检测，再对每张脸复用已有的局部裁切和双眼对齐。识别响应使用上传帧上的人脸坐标。 [阶段 5 逐帧诊断](stage-5-report.md#远距离漏检定位)

- `webapp/face_crops.py` 负责原图检测及逐脸对齐，在图像边界裁切有效区域。
- `webapp/main.py` 接入选项 `DEEPFACE_YUNET_DETECT_BEFORE_ALIGN`，照片与摄像头共用。两个表情模型都消费对齐后的人脸裁图。
- Compose、批量评测和独立验收入口同步支持选项。当前设置值默认为 `0`，设为 `1` 时启用新路径。

## 同批素材前后对照

使用阶段 1 的 8 张照片和两轮合计的 6 段回归视频，共 33 个采样帧。比较时固定 YuNet 0.85、视频长边 640 和 IoU 0.5。稳定片段按同一个人计一次，视频标签经网页三帧平滑后汇总。

| 指标 | 原流程 | 先检测后对齐 |
|---|---:|---:|
| 远距离片段框对帧数 | 0/6 | 6/6 |
| 视频人脸目标框对 | 5/6 | 6/6 |
| 两种模型各自判对有标签的视频片段 | 3/4 | 4/4 |
| 照片人脸框对 | 8/8 | 8/8 |
| 两种模型各自判对有标签的照片目标 | 2/2 | 2/2 |
| 照片与视频背景误框 / 重复框 | 0 / 0 | 0 / 0 |

帽檐截图两条路径均返回一张脸，匹配 IoU 从 0.591 到 0.696。帽檐背景裁图和纯色背景均返回空，相邻双人样例在两条路径下都返回两张脸。额外生成了左右画面边缘的两张倾斜合成图，两条路径都匹配到两张标注脸。新路径在这两张图上的 IoU 分别为 0.643 和 0.622。这组图只标了人脸框。 错例明细（本地文件 `benchmarks/results/emotion/yunet-alignment/review.json`） · 靠边样例结果（本地文件 `benchmarks/results/emotion/yunet-alignment/edge-detect-first.json`）

另外用 DeepFace 在 960 像素档复跑阶段 3 视频。新路径框对 5/5 个稳定片段人脸目标，远距离段的 6 帧均判对，背景误框和重复框均为 0。 960 像素视频结果（本地文件 `benchmarks/results/emotion/yunet-alignment/detect-first-960.json`）

### CPU 耗时

在同一台 Windows 机器上使用 ONNX Runtime CPU。每个输入预热一次并计时三次。耗时涵盖检测、分类和结果整理。新路径让之前漏检的视频帧也进入了分类。

| 模型与媒体 | 原流程 P50 / P95 | 先检测后对齐 P50 / P95 |
|---|---:|---:|
| DeepFace 照片 | 33.48 / 152.90 ms | 26.35 / 122.41 ms |
| DeepFace 视频 | 16.92 / 64.21 ms | 25.82 / 58.09 ms |
| MobileFaceNet 照片 | 88.67 / 252.37 ms | 73.52 / 231.07 ms |
| MobileFaceNet 视频 | 46.20 / 171.07 ms | 61.63 / 115.82 ms |

原始报告有逐帧框、七类分数和每次推理耗时。 DeepFace 原流程（本地文件 `benchmarks/results/emotion/yunet-alignment/deepface-legacy.json`） · DeepFace 新流程（本地文件 `benchmarks/results/emotion/yunet-alignment/deepface-detect-first.json`） · MobileFaceNet 原流程（本地文件 `benchmarks/results/emotion/yunet-alignment/mobilefacenet-legacy.json`） · MobileFaceNet 新流程（本地文件 `benchmarks/results/emotion/yunet-alignment/mobilefacenet-detect-first.json`）

## 本地验收

- 28 项 Python 与 4 项 Node 测试通过。新增用例覆盖原图检测、靠边裁切和两种分类器的调用路径。
- Windows Chrome 用两种模型分别通过照片与模拟摄像头的单人、双人、画框、七类得分、640 与 960 切换以及 PNG 和 JPEG 下载。浏览器测试按响应里的实际上传分辨率匹配数据，便于复验切换过程。
- 本机 Linux Docker 镜像通过构建和权重校验。Compose 内部网络用同一张远距离帧复测，开关为 `0 → 1 → 0` 时，返回框数为 `0 → 1 → 0`。两种模型的单人、双人和纯背景 API 检查通过。
- 验收入口以 `--preview --yunet-detect-before-align` 复跑，输出照片 2/2 和视频 4/4，并记录为预演。 验收预演记录（本地文件 `benchmarks/results/emotion/yunet-alignment/acceptance-preview.json`）

## 启动和回退

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:PYTHONIOENCODING = 'utf-8'
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:DEEPFACE_YUNET_DETECT_BEFORE_ALIGN = '1'
$env:DEEPFACE_EMOTION_MODEL = 'deepface'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

启动后可打开 [照片页](http://127.0.0.1:8001/) 或 [摄像头页](http://127.0.0.1:8001/camera)。用 远距回归帧（本地文件 `benchmarks/results/emotion/yunet-alignment/distant.png`） 可直接在照片页验收。需要回退时，用 `Ctrl+C` 停止本次服务，改设 `DEEPFACE_YUNET_DETECT_BEFORE_ALIGN=0` 后重新运行 Uvicorn。Compose 的开关在 `deploy/.env` 中，使用新版镜像重启应用服务即可切换。 [Compose 启动与切换](../../deploy/README.md)

## 复跑命令

从项目根目录使用本轮已有合并清单，对同一输入序列复跑。

```powershell
$alignmentRun = 'benchmarks/results/emotion/yunet-alignment'
$manifest = 'benchmarks/results/emotion/stage-6/preview-manifest.json'
$reports = @()
foreach ($model in 'deepface','mobilefacenet') {
    foreach ($mode in 'legacy','detect-first') {
        $alignmentFlags = @(if ($mode -eq 'detect-first') { '--yunet-detect-before-align' })
        $target = "$alignmentRun/$model-$mode.json"
        .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate $manifest --detector yunet --yunet-threshold 0.85 --emotion-model $model --camera-long-edge 640 --repeats 3 @alignmentFlags --report $target
        $reports += $target
    }
}
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.review_errors @reports --report "$alignmentRun/review.json"
foreach ($mode in 'legacy','detect-first') {
    $alignmentFlags = @(if ($mode -eq 'detect-first') { '--yunet-detect-before-align' })
    .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate "$alignmentRun/edge-manifest.json" --detector yunet --yunet-threshold 0.85 --emotion-model deepface --repeats 3 @alignmentFlags --report "$alignmentRun/edge-$mode.json"
}
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
node --test tests/web/camera-results.test.mjs
```

Windows 浏览器测试在已设置 YuNet 与新路径的 PowerShell 中运行。以下检查使用现有 Playwright 和 Chrome。

```powershell
foreach ($model in 'deepface','mobilefacenet') {
    $env:DEEPFACE_EMOTION_MODEL = $model
    .\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video benchmarks/results/emotion/stage-3/camera.avi --pair-frame 90 --chromium 'C:\Program Files\Google\Chrome\Application\chrome.exe'
}
```

```powershell
$env:DEEPFACE_SITE_ADDRESS = 'localhost'
$env:DEEPFACE_RELEASE = 'yunet-alignment-check'
$env:DEEPFACE_YUNET_DETECT_BEFORE_ALIGN = '1'
docker compose --project-name deepface-yunet-alignment-build -f deploy/compose.yml config --quiet
docker compose --project-name deepface-yunet-alignment-build -f deploy/compose.yml build app
.\.venv\Scripts\python.exe -B tests/web/check_emotion_docker.py --release yunet-alignment-check --distant-frame "$alignmentRun/distant.png"
```

## 审核项

本轮表情标签仍为同一人的 `happy` 原图及衍生素材。需要用实际摄像头以及不同人员的独立七类标注集，复核远距离、真实侧脸、复杂背景和多人条件下的覆盖。正式 95% 结论待这些素材验收。
