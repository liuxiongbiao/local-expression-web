# 阶段 4 ONNX 表情模型对照与接入报告

当前默认使用 DeepFace Emotion。新增 OpenCV Zoo MobileFaceNet 作为可切换的候选。两种模型在这批已框对的带标签样例上都判对了 5 个目标，标签均为 `happy`，来自同一人的原图和衍生素材。候选在本机的分类及视频完整流程耗时更高。

## 模型、预处理和接口

- DeepFace 路径使用现有 `DeepFace.analyze`。它保持长宽比缩放并补边到 224×224，再由 Emotion 将输入转成 48×48 灰度送入 ONNX。
- MobileFaceNet 的 ONNX 输入是 FP32 `1×3×112×112`，通道顺序 RGB，像素从 `[0,255]` 映射到 `[-1,1]`。先复用选定检测器和 DeepFace 裁脸，再用裁图上的 YuNet 五点做相似变换。局部定位阈值取 0.70，关键点框与裁图的 IoU 至少为 0.35。关键点不足时，使用按比例补边的原裁图。本轮匹配的 35 张帧级人脸都取得了五点。 [OpenCV Zoo 预处理和类别实现](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/facial_expression_recognition/facial_fer_model.py)
- 候选模型原始类别依次为 `angry, disgust, fearful, happy, neutral, sad, surprised`。适配层将 `fearful` 和 `surprised` 映射为 `fear` 和 `surprise`，对输出的七个 logits 做 softmax，给接口返回合计约 100 的七类分数。 [OpenCV Zoo 模型说明](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition)
- `webapp/emotion_models.py` 实现候选适配，`webapp/main.py` 根据 `DEEPFACE_EMOTION_MODEL` 选择并预热。照片和摄像头继续使用 `POST /api/emotion` 的 `img` 字段，响应提供尺寸、框和分数。改动集中在网页接入层、评测、测试和部署文件。
- 容器在构建时预加载并校验 DeepFace Emotion、YuNet 和 MobileFaceNet 权重的 SHA-256。MobileFaceNet 使用上游 Git LFS 公布的摘要，Apache 2.0 许可证随应用复制到镜像。 [上游权重摘要](https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx) · [许可证](https://github.com/opencv/opencv_zoo/blob/main/LICENSE)

## 同一批人脸裁图对照

使用阶段 1 的照片和短视频，以及阶段 3 的同源测试视频。统一用 YuNet 0.85 检测，人工框按 IoU 0.5 一对一匹配。两个分类器接收同一块已匹配的裁图，并各自应用对应预处理。视频按稳定片段中的匹配帧投票，每人每段计一个目标。

测试使用本机 Windows Intel Core i9-14900HX 和 ONNX Runtime CPU。每个模型对每张裁图预热一次、计时五次。表中计时包含分类预处理和结果整理，候选的计时还包括裁图内的五点定位。

| 指标 | DeepFace Emotion | MobileFaceNet |
|---|---:|---:|
| 匹配的照片人脸 | 8 | 8 |
| 匹配的视频帧人脸 | 27 | 27 |
| 有表情标签且框对的照片目标 | 2/2 判对 | 2/2 判对 |
| 有表情标签且框对的视频片段目标 | 3/3 判对 | 3/3 判对 |
| 照片分类 P50 / P95 | 11.82 / 46.73 ms | 48.03 / 116.79 ms |
| 视频分类 P50 / P95 | 1.47 / 25.68 ms | 50.77 / 135.43 ms |

| 人工表情标签 | 照片 / 视频匹配目标数 | DeepFace 召回率 | MobileFaceNet 召回率 |
|---|---:|---:|---:|
| angry | 0 / 0 | — | — |
| disgust | 0 / 0 | — | — |
| fear | 0 / 0 | — | — |
| happy | 2 / 3 | 100% | 100% |
| sad | 0 / 0 | — | — |
| surprise | 0 / 0 | — | — |
| neutral | 0 / 0 | — | — |

两种模型的混淆矩阵相同。下表合计照片与视频，行是人工标签，列是预测结果。按媒体分开的完整矩阵和逐样本七类输出见 同裁图原始对照（本地文件 `benchmarks/results/emotion/stage-4/same-crops.json`）。

| 人工标签 | angry | disgust | fear | happy | sad | surprise | neutral | 无法判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| angry | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| disgust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| fear | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| happy | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| sad | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| surprise | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| neutral | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

三个无表情标签的照片人脸和六个无标签的视频帧人脸在换模型后改变了预测。仓库双人图的右侧人脸从 `angry` 变为 `sad`，相邻双人图的一侧从 `angry` 变为 `disgust`。帽檐截图两种模型都返回一个人脸框并输出 `happy`，该截图只标了人脸位置。

## 完整流程复测

同一台 CPU、同一清单和 YuNet 0.85。每输入预热一次、计时三次。完整流程耗时包含检测、分类和结果整理。

| 回归输入 | 两种模型各自框对 | 两种模型各自端到端表情判对 | DeepFace P50 / P95 | MobileFaceNet P50 / P95 |
|---|---:|---:|---:|---:|
| 阶段 1 照片 | 8/8 | 2/2 | 37.55 / 161.72 ms | 46.53 / 161.85 ms |
| 阶段 1 短视频 | 1/1 | 1/1 | 19.99 / 31.63 ms | 70.98 / 112.64 ms |
| 阶段 3 视频 | 4/5 | 2/3 | 11.83 / 60.50 ms | 42.57 / 124.16 ms |

两组的重复框和背景误框均为 0。阶段 3 的远距离小脸两种配置都漏检，因此计入完整流程的端到端分母。条件分类只覆盖框对的人脸。 照片与短视频 DeepFace（本地文件 `benchmarks/results/emotion/stage-4/regression-deepface.json`） · 照片与短视频 MobileFaceNet（本地文件 `benchmarks/results/emotion/stage-4/regression-mobilefacenet.json`） · 阶段 3 视频 DeepFace（本地文件 `benchmarks/results/emotion/stage-4/stage-3-deepface.json`） · 阶段 3 视频 MobileFaceNet（本地文件 `benchmarks/results/emotion/stage-4/stage-3-mobilefacenet.json`）

## Windows 网页验收

- 无头 Chrome 分别启动两种模型，用真实 API 检查图片与模拟摄像头的单人、双人、每人七类得分和画框。两种模型的照片页均下载了标注 PNG 和 JPEG，并用解码后的文件验证格式及尺寸。
- 复跑了摄像头镜像、请求串行、慢响应、停止和释放视频流。单独以 Windows Haar 检测器搭配 MobileFaceNet，仓库单人和双人图分别返回 1、2 张脸，每张都有七类得分。
- Python 21 项和 Node 4 项测试通过，包括 RGB 通道顺序、五点对齐、全部七类位置映射、缺少关键点及模型配置。

## Linux Docker 验收

构建 `deepface-web:emotion-model-check`。在独立的 Linux x86-64 Compose 内部网络中完成 `deepface → mobilefacenet → deepface`。每次均通过健康检查，单人、双人和纯背景分别返回 1、2、0 个框。切换的前后人脸框相同、表情得分有变化，切回后返回初始 DeepFace 得分。容器内的两个网页和摄像头 JavaScript 文件也通过读取检查。

## 本地启动和复跑

从 PowerShell 启动候选模型。该命令复用本轮测试缓存，冷缓存会从官方来源下载模型。浏览器可打开 [照片页](http://127.0.0.1:8001/) 和 [摄像头页](http://127.0.0.1:8001/camera)。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:DEEPFACE_EMOTION_MODEL = 'mobilefacenet'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

切回 DeepFace 时，按 `Ctrl+C` 停止本次服务，把 `$env:DEEPFACE_EMOTION_MODEL` 设为 `'deepface'`，再重跑 Uvicorn 命令。Compose 在 `deploy/.env` 使用同一变量，已有新版镜像时在部署目录执行 `docker compose up -d --no-build --wait --wait-timeout 120 app`。 [部署说明](../../deploy/README.md)

复跑前使用阶段 1、3 的生成命令准备两个原有清单。下方模型评测和测试从项目根目录运行。浏览器检查使用现有 Playwright 和 Chrome。

```powershell
$evidence = 'benchmarks/results/emotion/stage-4'
$photos = 'benchmarks/results/emotion/regression/manifest.json'
$video = 'benchmarks/results/emotion/stage-3/manifest.json'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.compare_models $photos $video --detector yunet --yunet-threshold 0.85 --repeats 5 --report "$evidence/same-crops.json"
foreach ($manifest in 'regression','stage-3') {
    foreach ($model in 'deepface','mobilefacenet') {
        .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate "benchmarks/results/emotion/$manifest/manifest.json" --detector yunet --yunet-threshold 0.85 --emotion-model $model --repeats 3 --report "$evidence/$manifest-$model.json"
    }
}
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
node --test tests/web/camera-results.test.mjs
foreach ($model in 'deepface','mobilefacenet') {
    $env:DEEPFACE_EMOTION_MODEL = $model
    .\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video benchmarks/results/emotion/stage-3/camera.avi --pair-frame 90 --chromium 'C:\Program Files\Google\Chrome\Application\chrome.exe'
}
```

```powershell
$env:DEEPFACE_SITE_ADDRESS = 'localhost'
$env:DEEPFACE_RELEASE = 'emotion-model-check'
docker compose --project-name deepface-emotion-model-check -f deploy/compose.yml config --quiet
docker compose --project-name deepface-emotion-model-check -f deploy/compose.yml build app
.\.venv\Scripts\python.exe -B tests/web/check_emotion_docker.py --release emotion-model-check
```

## 待审核

建议目前以 DeepFace 作为默认，MobileFaceNet 用于有标注样本的进一步对照。下一次比较需补不同人员的七类表情照片和真实摄像头片段，尤其是这次缺少标签的六类，以及出现标签分歧的多人场景。95% 目标仍待独立验收集和目标设备验证。
