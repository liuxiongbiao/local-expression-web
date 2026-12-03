# 阶段 6 照片与摄像头验收报告

**正式状态为待验收。** 本机已跑通评分入口。工作区缺少独立验收清单和验证清单。目前有表情标签的素材仅来自同一人的 `happy` 原图及衍生样例，视频为合成片段。

## 完成内容

- 新增 `benchmarks/emotion/accept.py`。对照片和摄像头分别核对七类标注的覆盖、媒体文件的可读性，以及与训练或验证资料的人和文件是否重叠。使用 `person_id` 检查同一个人跨媒体出现，使用 SHA-256 发现复制或改名的相同文件。人工标注时需让同一人沿用同一个编号。
- 抽取 `benchmarks/emotion/evaluate.py` 中的公共评测入口，复用当前网页的图片解码、识别及视频三帧平滑逻辑。评测视频来自本地短片，CPU 计时覆盖检测、分类和结果整理。
- 报告记录两种媒体各自的端到端正确率、可判定比例、七类召回率、场景、样本数、输入尺寸和 CPU P50 与 P95。漏检和模型无法判定均计入正确率分母，错判参与可判定比例。背景误框与重复框独立记录。

## 正式数据检查

| 清单 | 实际状态 |
|---|---|
| `benchmarks\dataset\emotion\acceptance\manifest.json` | 缺少 |
| `benchmarks\dataset\emotion\validation\manifest.json` | 缺少 |

正式命令生成了待验收记录，退出码为 2。照片与视频均需用独立的七类标注素材按同一配置验收。两种媒体的端到端正确率都至少为 95%，总体才通过。 正式数据检查原始结果（本地文件 `benchmarks/results/emotion/stage-6/acceptance-report.json`）

## 回归预演

在 Windows 的 ONNX Runtime CPU 上使用阶段 1 和阶段 3 的现有素材。照片共 8 张，含 2 个表情标签。视频共 6 个片段及 33 个采样帧，含 4 个表情标签。视频以 640 像素长边上传并复用网页三帧平滑。测试覆盖普通单人、低光、远距、双人、帽檐和纯背景。帽檐与双人只核对框，全部表情标签为 `happy`。

| 检测器与分类器 | 媒体 | 表情判对 / 有标签目标 | 有标签漏检 | 可判定比例 | 背景误框 / 重复框 | CPU P50 / P95 |
|---|---|---:|---:|---:|---:|---:|
| Haar + DeepFace | 照片 | 2/2 | 0 | 100% | 2 / 0 | 27.14 / 300.56 ms |
| Haar + DeepFace | 视频 | 4/4 | 0 | 100% | 0 / 0 | 24.50 / 36.13 ms |
| YuNet 0.85 + DeepFace | 照片 | 2/2 | 0 | 100% | 0 / 0 | 30.81 / 165.14 ms |
| YuNet 0.85 + DeepFace | 视频 | 3/4 | 1 | 75% | 0 / 0 | 17.83 / 37.38 ms |

此次预演框对后判错及无法判定均为 0。YuNet 再次漏掉远距离小脸。文件检查识别出全部 8 张照片及 6 个视频片段已用于上一轮。同一清单以正式模式提交时被标为待验收。 Haar 预演结果（本地文件 `benchmarks/results/emotion/stage-6/preview-opencv.json`） · YuNet 预演结果（本地文件 `benchmarks/results/emotion/stage-6/preview-yunet.json`） · 重复数据检查（本地文件 `benchmarks/results/emotion/stage-6/reused-data-check.json`）

## 测试

25 项 Python 测试与 4 项 Node 测试通过。覆盖同人跨媒体识别、文件改名后摘要重复、七类标签检查，以及 19/20 正确达到 95%、漏检和无法判定纳入分母的边界。

```powershell
# 在仓库根目录运行

.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
node --test tests/web/camera-results.test.mjs
```

## 正式验收所需素材与命令

将独立人员的照片、目标摄像头录像和清单放入 `benchmarks/dataset/emotion/acceptance`。清单采用现有标注格式，摄像头按稳定片段标记起止时间，每 0.5 秒标框并标出可见的各个人员。保留用于调参的 `validation` 清单，已使用训练资料时也传入该清单用于交叉检查。采集时记录设备、实际采集尺寸、光照和距离。 [已有标注模板](annotations.example.json) · [阶段 5 补采清单](stage-5-report.md#需要准备的验证素材)

根据实际部署选定一次配置。下方命令使用当前网页默认的 Haar、DeepFace 和 640 像素。验收报告退出码 0 表示两种媒体通过，1 表示有已测媒体低于目标，2 表示待验收。新增训练清单时用另一个 `--against` 传入。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:PYTHONIOENCODING = 'utf-8'
$acceptance = 'benchmarks/dataset/emotion/acceptance/manifest.json'
$validation = 'benchmarks/dataset/emotion/validation/manifest.json'
$output = 'benchmarks/results/emotion/stage-6'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.accept $acceptance --against $validation --detector opencv --emotion-model deepface --camera-long-edge 640 --report "$output/acceptance-report.json"
```

用本轮合并的回归清单重放两种检测器时，均显式设置 `--preview`。该模式退出码 0 表示预演已运行，结果状态保留为 `preview`。

```powershell
$previewManifest = "$output/preview-manifest.json"
foreach ($detector in 'opencv','yunet') {
    .\.venv\Scripts\python.exe -B -m benchmarks.emotion.accept $previewManifest --against benchmarks/results/emotion/regression/manifest.json --against benchmarks/results/emotion/stage-3/manifest.json --preview --detector $detector --emotion-model deepface --camera-long-edge 640 --report "$output/preview-$detector.json"
}
```

浏览器启动、模型切换和回退方法见 [阶段 4 的本地验收步骤](stage-4-report.md#本地启动和复跑)。
