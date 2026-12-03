# 阶段 5 错例归因与微调判断

**当前建议暂缓微调。** 已标注的失败出在检测阶段，本轮没有出现框对后判错。所有已标注表情都来自同一个人的 `happy` 原图及衍生样例。需要用真实照片和摄像头片段补齐七类标签，再判断分类器是不是主要误差来源。

## 错例复跑

对阶段 1 照片和短视频、阶段 3 视频分别运行三种配置。视频按长边 640、间隔 0.5 秒抽帧，并重放网页的三帧平滑。同一个人在一段稳定表情里计一个视频目标。所有评测输入均成功读取。

| 检测器与分类器 | 媒体 | 框对 / 全部人脸标注 | 表情判对 / 有表情标签 | 有标签漏检 | 框对后判错 | 框对后无法判定 | 背景误框 |
|---|---|---:|---:|---:|---:|---:|---:|
| Haar + DeepFace | 照片 | 7/8 | 2/2 | 0 | 0 | 0 | 2 |
| YuNet 0.85 + DeepFace | 照片 | 8/8 | 2/2 | 0 | 0 | 0 | 0 |
| YuNet 0.85 + MobileFaceNet | 照片 | 8/8 | 2/2 | 0 | 0 | 0 | 0 |
| Haar + DeepFace | 视频 | 6/6 | 4/4 | 0 | 0 | 0 | 0 |
| YuNet 0.85 + DeepFace | 视频 | 5/6 | 3/4 | 1 | 0 | 0 | 0 |
| YuNet 0.85 + MobileFaceNet | 视频 | 5/6 | 3/4 | 1 | 0 | 0 | 0 |

三种配置均没有重复框。Haar 漏掉帽檐照片里的人脸，并在该照片及其背景裁图各多返回一框。帽檐照片只有人脸位置标注。两个 YuNet 配置都在阶段 3 的远距离片段漏掉同一个人。 逐类计数与错例明细（本地文件 `benchmarks/results/emotion/stage-5/error-review.json`）

## 远距离漏检定位

远距离样例在上传帧里的人工框约为 22–23×27 像素。针对同样的六帧，单独调用检测并按 IoU 0.5 比较。YuNet 的分数阈值全程为 0.85。

| 检测调用 | 框对帧数 | 匹配框 IoU |
|---|---:|---:|
| Haar，现有对齐路径 | 6/6 | 0.738–0.792 |
| YuNet，现有对齐路径 | 0/6 | — |
| YuNet，定位诊断中设 `align=False` | 6/6 | 0.727–0.875 |

当前对齐路径会在检测前给四边各补半幅黑边，再由 YuNet 把长边缩到 640。这个样例中的脸进入检测器时约为 11×14 像素。关闭检测前补边的对照恢复了这六帧的定位。该实验只验证检测，实际采用何种对齐方式还需同时核对靠边、侧脸、帽檐、多人和分类表现。 远距离逐帧结果（本地文件 `benchmarks/results/emotion/stage-5/distant-detector-check.json`） · [检测前补边实现](https://github.com/serengil/deepface/blob/632617bfae55a9cc4d100bfbb9535249954d57a8/deepface/modules/detection.py) · [YuNet 输入尺寸实现](https://github.com/serengil/deepface/blob/632617bfae55a9cc4d100bfbb9535249954d57a8/deepface/models/face_detection/onnx/YuNet.py)

## 需要准备的验证素材

| 优先补采的对象 | 需要的素材 |
|---|---|
| 七类标签 | 补齐愤怒、厌恶、恐惧、悲伤、惊讶、中性，并采集不同人的高兴样本。每类同时保留照片和目标摄像头拍摄的稳定片段。 |
| 远距离和小脸 | 用实际使用的设备录正常距离与最远使用距离，记录设备、实际采集尺寸、距离和光照。保留在 640 采样时脸很小的样本。 |
| 帽檐、侧脸与光照 | 拍摄正常室内光、低光或侧光下的正脸和侧脸，加入帽檐遮挡及背景纹理较多的场景。 |
| 多人和纯背景 | 同帧人员分别标框、分别标表情。保留相邻双人、进出画面以及场景里无人的照片和片段。 |

起步验证可按 10 人每人七类采集，得到约 70 张照片和 70 段视频。稳定动作可录 3–4 秒，标记实际稳定的时间范围。再用不同人员另采独立验收集，覆盖相同的使用条件。第一批验证素材按实测分布继续补充稀少类和误差集中的场景。

复制 [已有标注模板](annotations.example.json)，验证集可放在 `benchmarks\dataset\emotion\validation`，独立验收集放在同级的 `acceptance`。使用固定的 `person_id` 贯通同一个人的照片和视频。多人素材中同帧出现的人员要分到同一组。视频的每个标注片段包含起止秒数及抽帧时刻的框。人脸框使用原始解码后的画面坐标，人工无法确定表情时记 `emotion: null`，确认为无人时记 `faces: []`。 [标注与计分说明](README.md)

验证集用于比较模型和阈值。独立验收集保留到配置确定以后。如获准安排训练，再建立人员独立的训练组。照片和摄像头各自计算端到端正确率。

## 微调触发条件与算力

拿到覆盖目标场景的验证素材后，比较有表情标注目标的漏检、框对后判错和无法判定。只有评测显示主要失败来自框对后分类错误，才进入微调方案审核。

本轮评测在 Intel Core i9-14900HX 上使用 ONNX Runtime CPU。机器还识别到 NVIDIA RTX 5060 Laptop GPU，驱动上报显存 8151 MiB。后续训练算力预算要随候选起点模型、输入规格和样本量一起评估。

## 复跑与测试

新增 `benchmarks/emotion/review_errors.py` 归集各类错例，并复用网页三帧平滑的现有离线回放。扩展 `tests/web/test_emotion_benchmark.py` 检查表情判错、有标签漏检和仅有框标注的漏检分别计数。Python 22 项与 Node 4 项测试通过。

在项目根目录使用现有虚拟环境。阶段 1 与阶段 3 已有生成命令可重建清单。对帽檐案例使用同一张原截图。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:PYTHONIOENCODING = 'utf-8'
$stageFive = 'benchmarks/results/emotion/stage-5'
$reports = @()
foreach ($configuration in @('opencv/deepface','yunet/deepface','yunet/mobilefacenet')) {
    $detector, $model = $configuration.Split('/')
    foreach ($source in @('regression','stage-3')) {
        $result = "$stageFive/$source-$detector-$model.json"
        .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate "benchmarks/results/emotion/$source/manifest.json" --detector $detector --yunet-threshold 0.85 --emotion-model $model --camera-long-edge 640 --repeats 3 --report $result
        $reports += $result
    }
}
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.review_errors @reports --report "$stageFive/error-review.json"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
node --test tests/web/camera-results.test.mjs
```

复现远距离逐帧定位对照可用下方命令。每行输出帧号和三种调用各自的最高 IoU。

```powershell
$env:DEEPFACE_BACKEND_ENGINE = 'onnx'
$env:DEEPFACE_ONNX_PROVIDERS = 'cpu'
$env:yunet_score_threshold = '0.85'
@'
from pathlib import Path
from benchmarks.emotion.dataset import Manifest, inputs
from benchmarks.emotion.evaluate import projected_references
from benchmarks.emotion.metrics import iou
from deepface import DeepFace
from deepface.modules.exceptions import FaceNotDetected
from webapp.main import Region

folder = Path("benchmarks/results/emotion/stage-3")
manifest = Manifest.model_validate_json((folder / "manifest.json").read_text(encoding="utf-8"))
sample = next(item for item in manifest.samples if item.id == "distant-smile")
for frame in inputs(sample, folder, 640):
    reference = projected_references(frame)[0].region
    overlaps = []
    for detector, align in (("opencv", True), ("yunet", True), ("yunet", False)):
        try:
            faces = DeepFace.extract_faces(frame.image, detector_backend=detector, align=align)
        except FaceNotDetected:
            faces = []
        overlaps.append(max((iou(reference, Region.model_validate(face["facial_area"])) for face in faces), default=0))
    print(frame.frame_index, *[round(value, 3) for value in overlaps])
'@ | .\.venv\Scripts\python.exe -B -
```

本轮交付的是评测和数据准备。网页本地启动、模型切换和回退可按上一阶段的命令操作。 [阶段 4 本地验收和回退](stage-4-report.md#本地启动和复跑)
