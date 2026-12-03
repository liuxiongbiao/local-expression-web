# 第一轮 · 七类表情基线评测报告

2026 年 12 月 3 日，待审核。

- 两组 MobileFaceNet 都是**照片判对 8/14、视频判对 8/14**，端到端正确率各为 57.14%。默认组合 Haar + DeepFace Emotion 在两种媒体均判对 6/14。四组定位了全部标注照片和视频人脸，错例集中在表情判定。
- 在真实摄像头的 28 个标注帧上，**Haar 框对 14 帧，YuNet 框对 26 帧**。改善主要来自低头近景和侧光偏头两个片段。
- 建议审核 **YuNet 0.85、先检测后对齐**能否用于后续分类对照。保留 DeepFace Emotion 和 MobileFaceNet 两组分类基线，重点复查生气、害怕和惊讶。MobileFaceNet 修正了一部分错例，也把原本判对的害怕照片判成了悲伤。

评测汇总和完整混淆矩阵（本地文件 `benchmarks/results/emotion/round-1-baseline/summary.json`） · 逐样本错例 JSON（本地文件 `benchmarks/results/emotion/round-1-baseline/error-review.json`）

## 环境与统计口径

- RAVDESS 有 14 张照片和 14 个已标注的视频片段，每种媒体的七类表情各两个目标。照片组来自演员 01 和 02，视频组来自演员 03 和 04。标签使用源数据的表演类别，人脸框经过 Haar 初标和画面复核。素材是摄影棚单人样本。此处的正确率用于建立本地基线，正式 95% 验收用目标摄像头环境新采集的独立样本。七类评测清单（本地文件 `benchmarks/dataset/emotion/ravdess-reference/manifest.json`） · 来源与使用条件（本地文件 `benchmarks/dataset/emotion/ravdess-reference/README.txt`）
- DevEmo+ 的 4 个真实摄像头片段有 28 个标注帧，标注用于人脸框匹配。各片段都取 7 帧，片段级检测要求至少框对 4 帧。摄像头检测清单（本地文件 `benchmarks/dataset/emotion/webcam-reference/manifest.json`）
- Haar 使用项目的 `opencv` 检测器。YuNet 固定阈值 0.85，启用先检测后对齐。照片用原有尺寸，视频每 0.5 秒取帧，长边上限 640 像素，JPEG 质量 85。人脸框以 IoU ≥ 0.50 一对一匹配。[评测入口](evaluate.py#L197)
- 端到端正确率等于「框对且表情判对的目标数 ÷ 全部表情标注目标数」。漏检和无法判定计入分母。视频复用网页的三帧分数平滑，再以同一人的 3 个标注帧中的严格多数决定片段结果。每个片段计一个目标。每个媒体组只有 14 个目标，一例相当于 7.14 个百分点。[视频回放评分](review_errors.py#L50)
- 测试在 Intel Core i9-14900HX 上串行运行，使用 Windows build 26300、Python 3.11.9、ONNX Runtime 1.32.0 CPU、OpenCV 5.1.0 和 Node.js v26.13.0。每个输入预热 1 次后计时 3 次。RAVDESS 按原顺序和反向配置顺序各跑一次，两轮逐样本最终标签一致。下表合并两轮的 84 次照片推理和 252 次视频单帧推理，均按每组配置统计。真实摄像头几何测试每组计时 84 次。计时从图像解码结束到后端结果生成，覆盖检测、分类和结果整理。
- 两种表情分类都使用 ONNX Runtime CPU。MobileFaceNet 额外用 OpenCV 取五点关键点并对齐，运行时记录了 OpenCV 新图引擎的 `setPreferableTarget` 警告，所有样本均处理成功。各轮的 P95 和模型权重、清单 SHA-256 已写入汇总文件。[模型适配](../../webapp/emotion_models.py#L118) · 原始汇总（本地文件 `benchmarks/results/emotion/round-1-baseline/summary.json`）

## 照片结果

每组有 14 个表情目标。四组均匹配 14 张人脸，各组的未匹配预测框和重复框均为 0。

| 检测器 + 表情模型 | 框对且判对 | 正确率 | 表情判错 | P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| Haar + DeepFace Emotion | 6/14 | 42.86% | 8 | 81.40 / 231.63 |
| Haar + MobileFaceNet | 8/14 | 57.14% | 6 | 86.45 / 104.66 |
| YuNet + DeepFace Emotion | 7/14 | 50.00% | 7 | 45.13 / 113.94 |
| YuNet + MobileFaceNet | 8/14 | 57.14% | 6 | 65.64 / 192.77 |

两轮的照片 P95 波动较大。Haar + DeepFace Emotion 为 78.49 和 300.80 ms，YuNet + MobileFaceNet 为 224.21 和 121.24 ms。汇总值使用两轮的逐次计时计算，适合记录这台机器上的基线，部署配置的尾延迟仍需在目标 CPU 上核对。两轮耗时明细（本地文件 `benchmarks/results/emotion/round-1-baseline/summary.json`）

## 视频结果

每组有 14 个表情片段目标，全部 42 个标注帧均匹配人脸。四组各有 0 个未匹配预测框、0 个重复框和 0 个无法判定片段。耗时按单帧计。

| 检测器 + 表情模型 | 框对且判对 | 正确率 | 表情判错 | P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| Haar + DeepFace Emotion | 6/14 | 42.86% | 8 | 31.17 / 39.69 |
| Haar + MobileFaceNet | 8/14 | 57.14% | 6 | 41.34 / 151.66 |
| YuNet + DeepFace Emotion | 6/14 | 42.86% | 8 | 29.94 / 66.19 |
| YuNet + MobileFaceNet | 8/14 | 57.14% | 6 | 58.26 / 106.20 |

用单帧最高分直接投票时，两组 MobileFaceNet 都判对 9/14。使用网页三帧平滑后，两组均为 8/14。Haar + DeepFace Emotion 则从 5/14 变为 6/14，YuNet + DeepFace Emotion 两种评分均为 6/14。上表采用网页回放口径。原始投票与平滑结果（本地文件 `benchmarks/results/emotion/round-1-baseline/summary.json`）

## 真实摄像头检测

| 检测器 + 表情模型 | 匹配帧 | 匹配片段 | 未匹配预测框 / 重复框 | P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| Haar + DeepFace Emotion | 14/28 | 2/4 | 0 / 0 | 27.77 / 37.84 |
| Haar + MobileFaceNet | 14/28 | 2/4 | 0 / 0 | 34.94 / 46.34 |
| YuNet + DeepFace Emotion | 26/28 | 4/4 | 0 / 0 | 28.96 / 60.83 |
| YuNet + MobileFaceNet | 26/28 | 4/4 | 0 / 0 | 61.32 / 143.13 |

| 片段 | 场景 | Haar 匹配帧 | YuNet 匹配帧 |
| --- | --- | ---: | ---: |
| 001 | 低光、戴眼镜 | 4/7 | 5/7 |
| 080 | 近距离低头 | 0/7 | 7/7 |
| 155 | 侧光、脸部偏转 | 3/7 | 7/7 |
| 232 | 正脸、戴眼镜 | 7/7 | 7/7 |

YuNet 的两帧漏检都在片段 001，发生于 0.75 和 1.25 秒，两次均未返回人脸框。此处是按帧和片段计数的检测结果。纯背景误框和相邻双人分别保留两张脸的能力需要对应场景回归。实际摄像头逐帧结果（本地文件 `benchmarks/results/emotion/round-1-baseline/yunet-deepface-webcam.json`）

## 七类召回

每个单元格为对应类别中框对且判对的数量。每类各 2 个目标。完整混淆矩阵及漏检、无法判定列可在汇总 JSON 中检查。完整混淆矩阵（本地文件 `benchmarks/results/emotion/round-1-baseline/summary.json`）

### 照片

| 标注表情 | Haar + DeepFace | Haar + MobileFaceNet | YuNet + DeepFace | YuNet + MobileFaceNet |
| --- | ---: | ---: | ---: | ---: |
| 生气 | 1/2 | 1/2 | 1/2 | 1/2 |
| 厌恶 | 0/2 | 2/2 | 0/2 | 2/2 |
| 害怕 | 1/2 | 0/2 | 1/2 | 0/2 |
| 高兴 | 2/2 | 2/2 | 2/2 | 2/2 |
| 悲伤 | 0/2 | 1/2 | 1/2 | 1/2 |
| 惊讶 | 0/2 | 1/2 | 1/2 | 1/2 |
| 中性 | 2/2 | 1/2 | 1/2 | 1/2 |

### 视频

| 标注表情 | Haar + DeepFace | Haar + MobileFaceNet | YuNet + DeepFace | YuNet + MobileFaceNet |
| --- | ---: | ---: | ---: | ---: |
| 生气 | 0/2 | 0/2 | 0/2 | 0/2 |
| 厌恶 | 0/2 | 1/2 | 0/2 | 1/2 |
| 害怕 | 1/2 | 1/2 | 1/2 | 1/2 |
| 高兴 | 1/2 | 2/2 | 1/2 | 2/2 |
| 悲伤 | 1/2 | 2/2 | 1/2 | 2/2 |
| 惊讶 | 1/2 | 1/2 | 1/2 | 1/2 |
| 中性 | 2/2 | 1/2 | 2/2 | 1/2 |

## 逐样本错例

下面按错判的组合数排序。✓ 表示该组合预测与标注一致，其余为实际预测标签。用样本编号可以从原始 JSON 追到对应框、七类分数和每次耗时。

### 照片错例

| 样本编号 | 标注 | Haar + DeepFace | Haar + MobileFaceNet | YuNet + DeepFace | YuNet + MobileFaceNet | 错判组合数 |
| --- | --- | --- | --- | --- | --- | ---: |
| ravdess-01-angry | angry | neutral | neutral | sad | neutral | 4 |
| ravdess-01-fear | fear | sad | neutral | sad | neutral | 4 |
| ravdess-01-surprise | surprise | neutral | neutral | sad | neutral | 4 |
| ravdess-01-sad | sad | neutral | neutral | ✓ | neutral | 3 |
| ravdess-01-disgust | disgust | angry | ✓ | angry | ✓ | 2 |
| ravdess-01-neutral | neutral | ✓ | happy | ✓ | happy | 2 |
| ravdess-02-disgust | disgust | angry | ✓ | angry | ✓ | 2 |
| ravdess-02-fear | fear | ✓ | sad | ✓ | sad | 2 |
| ravdess-02-sad | sad | neutral | ✓ | disgust | ✓ | 2 |
| ravdess-02-neutral | neutral | ✓ | ✓ | angry | ✓ | 1 |
| ravdess-02-surprise | surprise | sad | ✓ | ✓ | ✓ | 1 |

### 视频错例

| 片段编号 | 标注 | Haar + DeepFace | Haar + MobileFaceNet | YuNet + DeepFace | YuNet + MobileFaceNet | 错判组合数 |
| --- | --- | --- | --- | --- | --- | ---: |
| ravdess-03-angry | angry | neutral | neutral | neutral | neutral | 4 |
| ravdess-03-surprise | surprise | sad | disgust | neutral | disgust | 4 |
| ravdess-04-angry | angry | fear | surprise | neutral | happy | 4 |
| ravdess-04-disgust | disgust | fear | sad | angry | angry | 4 |
| ravdess-03-fear | fear | ✓ | neutral | angry | neutral | 3 |
| ravdess-03-disgust | disgust | angry | ✓ | neutral | ✓ | 2 |
| ravdess-04-happy | happy | neutral | ✓ | neutral | ✓ | 2 |
| ravdess-04-sad | sad | neutral | ✓ | neutral | ✓ | 2 |
| ravdess-03-neutral | neutral | ✓ | surprise | ✓ | ✓ | 1 |
| ravdess-04-fear | fear | surprise | ✓ | ✓ | ✓ | 1 |
| ravdess-04-neutral | neutral | ✓ | ✓ | ✓ | sad | 1 |

### 更换分类器的净变化

同一检测器下，从 DeepFace Emotion 切换到 MobileFaceNet 后，逐样本比较两次预测。生气的两个视频片段四组都判错。MobileFaceNet 判对两张厌恶照片，同时把 `ravdess-02-fear` 从正确的 `fear` 判成 `sad`。这类同时发生的变化需要用更多不同人员样本确认。

| 固定检测器 | 媒体 | 错改对 | 对改错 | 净增正确数 |
| --- | --- | ---: | ---: | ---: |
| Haar | 照片 | 4 | 2 | +2 |
| Haar | 视频 | 4 | 2 | +2 |
| YuNet | 照片 | 4 | 3 | +1 |
| YuNet | 视频 | 3 | 1 | +2 |

## 复跑与核对

第一遍同时运行七类参考集和真实摄像头集，第二遍反向重复七类参考集。以下命令使用本机已有权重。可将 `$output` 换成另一个目录保存复跑记录。

```powershell
# 在仓库根目录运行

$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$env:DEEPFACE_HOME = '.venv/review-face-detector'

$python = '.venv/Scripts/python.exe'
$reference = 'benchmarks/dataset/emotion/ravdess-reference/manifest.json'
$webcam = 'benchmarks/dataset/emotion/webcam-reference/manifest.json'
$output = 'benchmarks/results/emotion/round-1-baseline'

$configs = @(
    @{Detector = 'opencv'; Model = 'deepface'}
    @{Detector = 'opencv'; Model = 'mobilefacenet'}
    @{Detector = 'yunet'; Model = 'deepface'}
    @{Detector = 'yunet'; Model = 'mobilefacenet'}
)

foreach ($pass in @('first', 'repeat')) {
    $directory = $output
    $order = 0..3
    if ($pass -eq 'repeat') {
        $directory = Join-Path $output 'repeat'
        $order = 3..0
    }
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    $reports = @()
    foreach ($index in $order) {
        $config = $configs[$index]
        $stem = "$($config.Detector)-$($config.Model)"
        $flags = @(
            '--detector', $config.Detector, '--emotion-model', $config.Model,
            '--iou', '0.5', '--camera-long-edge', '640', '--repeats', '3'
        )
        if ($config.Detector -eq 'yunet') {
            $flags += @('--yunet-threshold', '0.85', '--yunet-detect-before-align')
        }

        $report = Join-Path $directory "$stem.json"
        & $python -B -m benchmarks.emotion.evaluate $reference @flags --report $report
        if ($LASTEXITCODE -ne 0) { throw "Reference evaluation failed for $stem" }
        $reports += $report

        if ($pass -eq 'first') {
            $cameraReport = Join-Path $directory "$stem-webcam.json"
            & $python -B -m benchmarks.emotion.evaluate $webcam @flags --report $cameraReport
            if ($LASTEXITCODE -ne 0) { throw "Webcam evaluation failed for $stem" }
        }
    }
    & $python -B -m benchmarks.emotion.review_errors @reports --report (Join-Path $directory 'error-review.json')
    if ($LASTEXITCODE -ne 0) { throw "Error review failed for $pass" }
}
```

12 次评测命令均成功，样本处理错误为 0。现有评测测试 7 项、验收测试 5 项、摄像头判定测试 4 项均通过。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -p 'test_emotion_benchmark.py'
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -p 'test_emotion_acceptance.py'
node --test tests/web/camera-results.test.mjs
```

复跑逐样本错例（本地文件 `benchmarks/results/emotion/round-1-baseline/repeat/error-review.json`） · Haar + DeepFace 原始结果（本地文件 `benchmarks/results/emotion/round-1-baseline/opencv-deepface.json`） · Haar + MobileFaceNet 原始结果（本地文件 `benchmarks/results/emotion/round-1-baseline/opencv-mobilefacenet.json`） · YuNet + DeepFace 原始结果（本地文件 `benchmarks/results/emotion/round-1-baseline/yunet-deepface.json`） · YuNet + MobileFaceNet 原始结果（本地文件 `benchmarks/results/emotion/round-1-baseline/yunet-mobilefacenet.json`）
