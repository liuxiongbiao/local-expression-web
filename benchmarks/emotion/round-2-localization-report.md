# 第二轮 · YuNet 人脸定位和裁剪优化报告

2026 年 12 月 3 日，待审核。基线采用 YuNet 0.85、先检测后对齐，优化方案通过 `DEEPFACE_YUNET_REFINE_INPUT` 切换。

- **真实摄像头的框对帧数从 26/28 增至 28/28**。增量来自低光短片 `devemo-plus-clip-001` 的两帧。
- **额外的远距小脸对照从 6/10 增至 10/10**。恢复了两张单人图和一张双人图里的四张约 13 像素宽的小脸。该组来自固定的合成素材。
- **侧光偏头片段保留的标注框像素比例中位数从 76.3% 升至 93.6%**。靠边与帽檐案例也保留了更多可见脸部区域。

结果汇总（本地文件 `benchmarks/results/emotion/round-2-localization/summary.json`） · 逐例裁剪对照图（本地文件 `benchmarks/results/emotion/round-2-localization/crop-comparison.jpg`）

## 对照范围

两组表情模型各跑一遍基线和优化版，四次共同读取一份固定清单。共 57 个样本、136 个照片或视频帧输入、137 个按帧计的标注人脸目标。逐项检查了两边的输入帧号、时间、尺寸、JPEG 字节数和标注。视频按照 0.5 秒采样间隔、640 像素长边、JPEG 85 质量重放，框匹配使用 IoU 0.50。七类表情视频评分复用网页三帧平滑。

素材包括第一轮的 14 张照片、14 段七类表情视频和 4 段真实摄像头短片，以及之前的远距、低光、帽檐、倾斜靠边、相邻双人和背景回归。本轮加入固定的约 13–18 像素宽小脸和暗纹理背景测试，基线与优化版均使用同一组生成文件。合并清单（本地文件 `benchmarks/results/emotion/round-2-localization/manifest.json`） · 各组来源和清单哈希（本地文件 `benchmarks/results/emotion/round-2-localization/groups.json`）

## 低光和远距离定位

| 测试组 | 基线框对 | 优化后框对 |
| --- | ---: | ---: |
| 第一轮七类照片和视频，按输入帧计 | 56/56 | 56/56 |
| 真实摄像头全部标注帧 | 26/28 | 28/28 |
| 其中低光片段 001 | 5/7 | 7/7 |
| 原有约 22–23 像素宽远距视频片段 | 6/6 | 6/6 |
| 额外合成远距小脸，约 13–18 像素宽 | 6/10 | 10/10 |
| 全部组别合计 | 131/137 | 137/137 |

- 低光片段在 0.75 秒和 1.25 秒原先返回空。整图漏检后，若缩略图灰度中位数低于 64，以 gamma 0.65 补亮后再检测。两帧重新定位的 IoU 分别为 0.735 和 0.695，裁剪取自原始输入。
- 仍未框到脸时，取长宽均为画面 60% 的四个重叠区域，分别放大到模型输入尺寸。检测框与眼睛坐标按实际缩放比例映回上传画面。固定的 13 像素宽样例曾在多个重叠块产生重复框，因此对跨块结果复用 YuNet 的 0.30 IoU 去重。[回查实现](../../webapp/face_crops.py#L48)
- 新增的约 13 像素宽双人回归从 0/2 变为 2/2。原有近邻双人照片各保留两张脸，原双人视频的 6 帧均保留两张脸。9 个背景输入在前后对照中都返回空，所有样本的重复框数均为 0。逐样本结果（本地文件 `benchmarks/results/emotion/round-2-localization/summary.json`）

## 侧脸和靠边裁剪

单脸画面中，眼睛中点偏离脸框中心达到框宽的 7.5%、倾斜达到 12°、靠边或眼睛坐标不可靠时，从原图横向各留约 12%、纵向各留约 6% 的余量。对齐后的窗口覆盖旋转后的四角，超出画面的区域用黑色填充。返回框采用上传画面的定位坐标。[裁剪实现](../../webapp/face_crops.py#L84)

以下两列使用同一个检测框。把标注框像素作为标记，通过两种裁剪后统计保留比例，按片段取中位数。这是裁剪区域的几何检查。

| 样例 | 对照帧数 | 原裁剪保留的标注框像素 | 优化后保留的标注框像素 |
| --- | ---: | ---: | ---: |
| 真实摄像头 080，近距离低头 | 7 | 73.4% | 90.3% |
| 真实摄像头 155，侧光偏头 | 7 | 76.3% | 93.6% |
| 帽檐照片 | 1 | 67.7% | 98.2% |
| 左边缘倾斜脸 | 1 | 61.6% | 96.8% |
| 右边缘倾斜脸 | 1 | 60.1% | 94.7% |

两段真实摄像头片段的定位均为 7/7，裁剪窗口覆盖的可见脸部区域增加。裁剪对照图（本地文件 `benchmarks/results/emotion/round-2-localization/crop-comparison.jpg`） · 逐帧覆盖比例（本地文件 `benchmarks/results/emotion/round-2-localization/crop-check.json`）

## 七类表情和耗时

| 表情模型 | 照片端到端正确数 | 视频端到端正确数 |
| --- | --- | --- |
| DeepFace Emotion | 7/14 → 7/14 | 6/14 → 6/14 |
| MobileFaceNet | 8/14 → 8/14 | 8/14 → 8/14 |

DeepFace Emotion 的 `ravdess-03-fear` 由预测 `angry` 变为预测 `neutral`，按标注 `fear` 两次都计为错判。该组结果用于观察定位与裁剪改动对已有分类基线的影响。逐目标错例（本地文件 `benchmarks/results/emotion/round-2-localization/error-review.json`）

Windows ONNX Runtime CPU，Intel Core i9-14900HX。每个输入预热一次、计时三次，按相同顺序串行运行。下表为解码结束到推理结果输出的单张或单帧耗时。

| 分组 | 表情模型 | 基线 P50 / P95（ms） | 优化后 P50 / P95（ms） |
| --- | --- | ---: | ---: |
| 有标签照片 | DeepFace Emotion | 25.02 / 53.38 | 53.73 / 106.74 |
| 有标签视频 | DeepFace Emotion | 24.36 / 65.12 | 29.13 / 55.69 |
| 真实摄像头 | DeepFace Emotion | 26.60 / 57.50 | 28.96 / 69.58 |
| 额外小脸与背景 | DeepFace Emotion | 24.61 / 49.91 | 34.27 / 144.92 |
| 有标签照片 | MobileFaceNet | 71.44 / 119.03 | 112.56 / 244.08 |
| 有标签视频 | MobileFaceNet | 65.38 / 124.65 | 66.15 / 117.41 |
| 真实摄像头 | MobileFaceNet | 71.30 / 129.48 | 77.85 / 164.02 |
| 额外小脸与背景 | MobileFaceNet | 42.75 / 128.91 | 104.47 / 222.67 |

漏检输入触发额外的检测，代价集中在小脸和空背景测试上。普通输入的单轮耗时也有波动，部署选型以目标 CPU 上的复测为准。耗时和定位汇总（本地文件 `benchmarks/results/emotion/round-2-localization/summary.json`）

## 验证与本地审核

- 43 项 Python 测试、4 项 Node 测试均通过。API 测试文件原有的首行缩进问题已修正。新增回归核对了原图取裁剪、跨块坐标回映、两个相邻目标的保留、旋转保留四角以及画面外的补边。[定位与裁剪测试](../../tests/web/test_yunet_alignment.py)
- 使用两个实际模型和两种开关设置分别启动 FastAPI 测试客户端。照片页、摄像头页和健康接口均返回 200，20 次上传通过。确认低光、极小单脸和极小双人的结果分别从 0 框变为 1、1、2 框，近邻双人输出 2 框，背景输出 0 框。返回的人脸框都在上传画面范围内，表情字段覆盖七类。
- 四组批量评测各处理 57 个样本，样本错误为 0。使用新开关的 `accept --preview` 也成功完成。验收预演（本地文件 `benchmarks/results/emotion/round-2-localization/accept-preview.json`）
- Compose 配置已转发开关。本轮的启动和推理实测在 Windows 完成，当前环境没有 Docker 命令，容器运行留待有 Docker 的环境验证。[Compose 配置](../../deploy/compose.yml#L15)

在本机使用优化版审核。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:DEEPFACE_YUNET_DETECT_BEFORE_ALIGN = '1'
$env:DEEPFACE_YUNET_REFINE_INPUT = '1'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

将 `DEEPFACE_YUNET_REFINE_INPUT` 设为 `0` 后重启，回到你已审核的 YuNet 0.85、先检测后对齐基线。

### 复跑评测

使用本轮保存的合并清单。将 `$reportDir` 换成新目录可以保存另一轮输出。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$python = '.venv/Scripts/python.exe'
$source = 'benchmarks/results/emotion/round-2-localization'
$reportDir = $source
$manifest = Join-Path $source 'manifest.json'
$reports = @()

foreach ($model in @('deepface', 'mobilefacenet')) {
    foreach ($mode in @('baseline', 'refined')) {
        $flags = @()
        if ($mode -eq 'refined') { $flags = @('--yunet-refine-input') }
        $target = Join-Path $reportDir "$mode-$model.json"
        & $python -B -m benchmarks.emotion.evaluate $manifest --detector yunet --yunet-threshold 0.85 --yunet-detect-before-align @flags --emotion-model $model --camera-long-edge 640 --iou 0.5 --repeats 3 --report $target
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $model / $mode" }
        $reports += $target
    }
}

& $python -B -m benchmarks.emotion.review_errors @reports --report (Join-Path $reportDir 'error-review.json')
$sampleFlags = @(
    '--sample-id', 'devemo-plus-clip-080',
    '--sample-id', 'devemo-plus-clip-155',
    '--sample-id', 'hat',
    '--sample-id', 'edge-left',
    '--sample-id', 'edge-right'
)
& $python -B -m benchmarks.emotion.check_localization_crops $manifest @sampleFlags --report (Join-Path $reportDir 'crop-check.json') --sheet (Join-Path $reportDir 'crop-comparison.jpg')
```

[合成小脸生成入口](make_localization_cases.py) · 基线 DeepFace 逐帧结果（本地文件 `benchmarks/results/emotion/round-2-localization/baseline-deepface.json`） · 优化后 DeepFace 逐帧结果（本地文件 `benchmarks/results/emotion/round-2-localization/refined-deepface.json`） · 基线 MobileFaceNet 逐帧结果（本地文件 `benchmarks/results/emotion/round-2-localization/baseline-mobilefacenet.json`） · 优化后 MobileFaceNet 逐帧结果（本地文件 `benchmarks/results/emotion/round-2-localization/refined-mobilefacenet.json`）
