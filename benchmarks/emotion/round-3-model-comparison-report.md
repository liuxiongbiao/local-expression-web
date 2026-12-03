# 第三轮 · 四模型同裁图对照与网页复测

2026 年 12 月 3 日，待审核。

- **新候选选用 EmotiEffLib 的 `enet_b2_7`。** 固定裁图上，它和现有 MobileFaceNet 都判对 17/28 个照片和视频目标，高于 FER+ 的 14/28。MobileFaceNet 的照片与视频结果更均衡，`enet_b2_7` 的照片结果更好。
- **接回网页流程后，`enet_b2_7` 的照片为 10/14，视频为 7/14。** 同次复测的 MobileFaceNet 在两端均为 8/14。照片多判对 2 例，视频少判对 1 例。两组在真实摄像头短片上均框对 28/28 帧。
- 建议审核时把 `enet_b2_7` 作为可切换候选。它在本批照片上的改善值得继续验证，摄像头端则以 MobileFaceNet 的正确率和耗时作为对照。

固定裁图与 SHA-256 清单（本地文件 `benchmarks/results/emotion/round-3-models/fixed-crops/manifest.json`） · 四模型汇总与混淆矩阵（本地文件 `benchmarks/results/emotion/round-3-models/comparison-summary.json`） · 接回网页后的指标（本地文件 `benchmarks/results/emotion/round-3-models/end-to-end-summary.json`）

## 固定裁图与评分口径

- 用第二轮审核的 **YuNet 0.85、先检测后对齐、开启输入优化**提取人脸。RAVDESS 的 14 张照片和 14 段标注视频共匹配 56 张人脸裁图，视频每段 3 帧，匹配阈值为 IoU 0.50。裁图以无损 PNG 保存。四个模型逐张读取并校验相同的裁图像素 SHA-256。[第二轮配置](round-2-localization-report.md) · 裁图档案（本地文件 `benchmarks/results/emotion/round-3-models/fixed-crops/manifest.json`）
- 每个模型使用独立进程，在同一台 Windows 机器的 Intel Core i9-14900HX CPU 上运行。环境使用 Python 3.11.9、OpenCV 5.1.0 和 ONNX Runtime 1.32.0 CPU。每张裁图预热 1 次、计时 5 次，共 280 次计时。计时包含各自的预处理、模型推理和输出转换。MobileFaceNet 的五点对齐计入它的分类耗时。
- 单张裁图统计每类 8 个输入。照片以一张为一目标，视频以一段为一目标，在分类对照中由 3 帧最高分标签的严格多数决定。对每类召回按目标统计时，分母为 4。选择顺序依次为 28 个目标的正确数、照片与视频较弱一端的正确数、分类 P95。
- `enet_b2_7` 使用 RGB 260×260 和 ImageNet 均值、标准差，按官方七类顺序读取图的输出。FER+ 使用灰度 64×64、0–255 浮点输入和八类 softmax。FER+ 若以 `contempt` 为最高分，将该裁图归为无法判定。两个权重使用固定版本，下载后验证了原文件的完整性。[EmotiEffLib 预处理](https://github.com/sb-ai-lab/EmotiEffLib/blob/main/emotiefflib/facial_analysis.py#L393) · [官方 RGB 示例](https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/main/docs/tutorials/python/One%20image%20emotion%20recognition.ipynb) · [FER+ 模型卡](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus)
- 本轮样本来自 4 位演员的表演标签，照片和视频各有两位不同演员。正式 95% 验收使用目标环境中另采、按人划分的独立素材。素材来源（本地文件 `benchmarks/dataset/emotion/ravdess-reference/README.txt`）

## 固定裁图对照

| 模型 | 照片 | 视频片段，多数票 | 目标合计 | 单裁图判对 | 分类 P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepFace Emotion | 7/14 | 6/14 | 13/28（46.43%） | 24/56 | 1.92 / 3.79 |
| MobileFaceNet | 8/14 | 9/14 | 17/28（60.71%） | 32/56 | 6.59 / 14.39 |
| EmotiEffLib `enet_b2_7` | 10/14 | 7/14 | 17/28（60.71%） | 32/56 | 9.57 / 11.20 |
| FER+ ONNX | 6/14 | 8/14 | 14/28（50.00%） | 28/56 | 2.24 / 2.68 |

### 七类召回率，按单裁图

每类有 8 张裁图。视频的同一片段贡献 3 帧。

| 表情 | DeepFace Emotion | MobileFaceNet | `enet_b2_7` | FER+ |
| --- | ---: | ---: | ---: | ---: |
| 生气 | 1/8（12.5%） | 3/8（37.5%） | 3/8（37.5%） | 1/8（12.5%） |
| 厌恶 | 0/8（0%） | 5/8（62.5%） | 7/8（87.5%） | 2/8（25%） |
| 害怕 | 4/8（50%） | 2/8（25%） | 5/8（62.5%） | 2/8（25%） |
| 高兴 | 3/8（37.5%） | 8/8（100%） | 5/8（62.5%） | 8/8（100%） |
| 悲伤 | 6/8（75%） | 6/8（75%） | 6/8（75%） | 3/8（37.5%） |
| 惊讶 | 4/8（50%） | 4/8（50%） | 2/8（25%） | 4/8（50%） |
| 中性 | 6/8（75%） | 4/8（50%） | 4/8（50%） | 8/8（100%） |

### 七类召回率，按照片和片段目标

| 表情 | DeepFace Emotion | MobileFaceNet | `enet_b2_7` | FER+ |
| --- | ---: | ---: | ---: | ---: |
| 生气 | 1/4 | 2/4 | 1/4 | 1/4 |
| 厌恶 | 0/4 | 3/4 | 4/4 | 1/4 |
| 害怕 | 2/4 | 1/4 | 3/4 | 1/4 |
| 高兴 | 2/4 | 4/4 | 3/4 | 4/4 |
| 悲伤 | 3/4 | 3/4 | 3/4 | 1/4 |
| 惊讶 | 2/4 | 2/4 | 1/4 | 2/4 |
| 中性 | 3/4 | 2/4 | 2/4 | 4/4 |

### 代表错例

| 目标 | 标注 | DeepFace Emotion | MobileFaceNet | `enet_b2_7` | FER+ |
| --- | --- | --- | --- | --- | --- |
| ravdess-01-disgust，照片 | 厌恶 | 生气 | 厌恶 | 厌恶 | 悲伤 |
| ravdess-02-fear，照片 | 害怕 | 害怕 | 悲伤 | 害怕 | 悲伤 |
| ravdess-01-sad，照片 | 悲伤 | 悲伤 | 中性 | 中性 | 中性 |
| ravdess-03-happy，视频 | 高兴 | 无法判定 | 高兴 | 厌恶 | 高兴 |
| ravdess-04-surprise，视频 | 惊讶 | 惊讶 | 惊讶 | 害怕 | 惊讶 |

`enet_b2_7` 对厌恶、害怕的召回较好。它在惊讶和生气的视频目标上仍有错例。原始多数票评分中，它有 3 个视频片段因单帧标签未形成多数而计为无法判定。FER+ 这批裁图中 `contempt` 排第一的次数为 0，相关映射已用单元测试覆盖。完整错例及混淆矩阵（本地文件 `benchmarks/results/emotion/round-3-models/comparison-summary.json`）

## 接回照片和摄像头的复测

`enet_b2_7` 已进入同一个 `POST /api/emotion` 后端。网页通过模型设置选择，单人和多人仍使用第二轮的人脸定位、裁剪和返回框。复测对 MobileFaceNet 和 `enet_b2_7` 都使用相同阈值、原始媒体和视频采样帧。视频表情分数经过网页现有的三帧平滑，再按片段判定。下面的耗时覆盖检测、裁剪、分类和结果整理，按每张照片或每帧统计。[模型切换入口](../../webapp/main.py#L113)

| 模型 | 照片正确率 | 视频正确率 | 合计 | 照片 P50 / P95（ms） | 视频 P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileFaceNet | 8/14（57.14%） | 8/14（57.14%） | 16/28（57.14%） | 41.53 / 87.45 | 47.00 / 93.64 |
| `enet_b2_7` | 10/14（71.43%） | 7/14（50.00%） | 17/28（60.71%） | 58.84 / 106.78 | 76.22 / 150.60 |

- 照片多判对 2 例，视频少判对 1 例。两端合计多判对 1 个目标。视频回放中，`ravdess-03-happy` 的标注为高兴，`enet_b2_7` 判为厌恶。前端平滑后，`ravdess-03-angry` 仍计为无法判定。接回网页后的全部错例（本地文件 `benchmarks/results/emotion/round-3-models/end-to-end-errors.json`）
- 4 段真实摄像头短片均用于框定位检查。两种模型都框对 28/28 帧，未匹配框和重复框各为 0。MobileFaceNet 的后端 P50 / P95 为 55.63 / 86.59 ms，`enet_b2_7` 为 90.79 / 147.51 ms。这组素材的表情结果用于观察页面输出，七类正确率由有标注的 RAVDESS 统计。真实摄像头复测汇总（本地文件 `benchmarks/results/emotion/round-3-models/end-to-end-summary.json`）
- Windows Chrome 的照片单人、双人、画框、七类得分、PNG/JPEG 下载及超时重试均通过。使用固定画面回放的摄像头页在 640 和 960 两档通过实际 API 请求，双人画框通过。受控慢请求测试中最短提交间隔为 504.6 ms，峰值并发请求数为 1。浏览器测试日志（本地文件 `benchmarks/results/emotion/round-3-models/browser-enet_b2_7.txt`）
- 47 项 Python 测试、4 项 Node 测试通过。两次照片与视频评测、两次真实摄像头评测及新模型验收预演均完成，样本读取错误为 0。Compose 可在选择 `enet_b2_7` 后构建对应预缓存权重的镜像。本轮运行验证使用 Windows，Linux Docker 需要在具备 Docker 的环境中复跑。预演输出（本地文件 `benchmarks/results/emotion/round-3-models/accept-preview.json`） · [镜像构建配置](../../deploy/Dockerfile)

## 本地审核与复跑

在 PowerShell 设置本次配置后启动。将 `DEEPFACE_EMOTION_MODEL` 改为 `mobilefacenet` 后重启，可复测现有视频对照组合。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$env:DEEPFACE_BACKEND_ENGINE = 'onnx'
$env:DEEPFACE_ONNX_PROVIDERS = 'cpu'
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:DEEPFACE_YUNET_DETECT_BEFORE_ALIGN = '1'
$env:DEEPFACE_YUNET_REFINE_INPUT = '1'
$env:DEEPFACE_EMOTION_MODEL = 'enet_b2_7'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

先导出裁图，然后让每个模型用独立进程读取这份裁图清单。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$python = '.venv/Scripts/python.exe'
$out = 'benchmarks/results/emotion/round-3-models'
$reference = 'benchmarks/dataset/emotion/ravdess-reference/manifest.json'
$archive = Join-Path $out 'fixed-crops/manifest.json'
& $python -B -m benchmarks.emotion.compare_models $reference --detector yunet --yunet-threshold 0.85 --yunet-detect-before-align --yunet-refine-input --camera-long-edge 640 --iou 0.5 --export-crops --report $archive
foreach ($model in @('deepface','mobilefacenet','enet_b2_7','ferplus')) {
    & $python -B -m benchmarks.emotion.compare_models $archive --from-crops --models $model --repeats 5 --report (Join-Path $out "crops-$model.json")
}
```

沿用上一段的 `$python`、`$out` 和 `$reference`，用同一批已标注照片和视频、真实摄像头短片复跑完整流程。

```powershell
$webcam = 'benchmarks/dataset/emotion/webcam-reference/manifest.json'
$reports = @()
foreach ($model in @('mobilefacenet','enet_b2_7')) {
    $flags = @('--detector','yunet','--yunet-threshold','0.85','--yunet-detect-before-align','--yunet-refine-input','--camera-long-edge','640','--iou','0.5','--repeats','3','--emotion-model',$model)
    $report = Join-Path $out "end-to-end-$model.json"
    & $python -B -m benchmarks.emotion.evaluate $reference @flags --report $report
    $reports += $report
    & $python -B -m benchmarks.emotion.evaluate $webcam @flags --report (Join-Path $out "webcam-$model.json")
}
& $python -B -m benchmarks.emotion.review_errors @reports --report (Join-Path $out 'end-to-end-errors.json')
```

复跑代码测试和 Chrome 回放时，保留启动命令中的环境变量。浏览器脚本会启动自己的本地服务。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -p 'test_*.py'
node --test tests/web/camera-results.test.mjs
.\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video 'benchmarks/results/emotion/stage-3/camera.avi' --chromium 'C:/Program Files/Google/Chrome/Application/chrome.exe' --pair-frame 90
```

DeepFace Emotion 逐裁图输出（本地文件 `benchmarks/results/emotion/round-3-models/crops-deepface.json`） · MobileFaceNet 逐裁图输出（本地文件 `benchmarks/results/emotion/round-3-models/crops-mobilefacenet.json`） · enet_b2_7 逐裁图输出（本地文件 `benchmarks/results/emotion/round-3-models/crops-enet_b2_7.json`） · FER+ 逐裁图输出（本地文件 `benchmarks/results/emotion/round-3-models/crops-ferplus.json`）
