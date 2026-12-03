# 第五轮 · 错例归因与微调准备

2026 年 12 月 3 日，待审核。

沿用第四轮的照片 `enet_b2_7`、摄像头 MobileFaceNet 和当前时序规则。七类参考集的 28 个目标全部框对，照片判对 **10/14（71.43%）**，视频判对 **8/14（57.14%）**。10 个失败目标中，9 个在框对后给出了错误标签，1 个无法判定。现有结果支持进入微调方案审核。训练所需的目标场景标注素材和独立验收素材仍待补齐。分流配置和逐样本结果（本地文件 `benchmarks/results/emotion/round-5-error-analysis/accept-preview.json`）

## 错误来自哪里

使用 YuNet 0.85、先检测后对齐和输入优化。以 IoU ≥ 0.50 一对一匹配人脸框。视频按长边 640、每 0.5 秒采样，以同一个人的稳定片段为一个目标，用网页的加权平滑和不明确规则回放。Windows 上使用 ONNX Runtime CPU，每个输入预热 1 次、计时 3 次，耗时从解码后开始。[第四轮配置](round-4-camera-report.md)

| 媒体 | 框对 | 表情判对 | 漏检 | 框对后判错 | 无法判定 | 可判定比例 | 后端 P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 照片 `enet_b2_7` | 14/14 | 10/14 | 0 | 4 | 0 | 14/14 | 83.62 / 173.62 ms |
| 视频 MobileFaceNet | 14/14 | 8/14 | 0 | 5 | 1 | 13/14 | 55.47 / 112.99 ms |

| 表情 | 照片召回 | 视频召回 |
| --- | ---: | ---: |
| 生气 | 1/2 | 0/2 |
| 厌恶 | 2/2 | 1/2 |
| 害怕 | 2/2 | 1/2 |
| 高兴 | 2/2 | 2/2 |
| 悲伤 | 1/2 | 2/2 |
| 惊讶 | 1/2 | 1/2 |
| 中性 | 1/2 | 1/2 |

- 照片的 4 个错例集中在同一位演员。该演员的悲伤、生气、惊讶都被判成中性，中性被判成高兴。每类每端只有两个目标，补采时应覆盖同一表情在多个人身上的表现。
- 视频的 `ravdess-03-surprise` 标注为惊讶，3 帧的框 IoU 为 0.75–0.80，平滑后都判成厌恶。`ravdess-04-angry` 标注为生气，原始帧的两次高兴输出分别为 63.04 和 96.07 分，片段最终也判成高兴。
- `ravdess-03-angry` 的原始帧标签为「中性、生气、生气」，加权规则输出「中性、中性、生气」。这是一个原始多数票判对、经过平滑后判错的片段。`ravdess-03-neutral` 平滑后的前两帧分差分别为 0.96、5.67 个百分点，只有第三帧显示明确的中性，整个片段计为无法判定。
- 原始帧多数票判对 9/14，当前网页规则判对 8/14。原始多数票已有 4 段判错和 1 段无法判定，分类模型的错例和时序规则的影响都需要在目标设备的标注集上复核。逐帧分数与全部错例（本地文件 `benchmarks/results/emotion/round-5-error-analysis/accept-preview.json`）

## 定位回归与数据审核

复跑第二轮的 57 个样本，共读取 136 帧或照片。与标注一对一匹配的帧级人脸为 **137/137**，9 个标注为无人的输入均返回空。全部样本的背景误框、重复框和读取错误均为 0。定位复测原始记录（本地文件 `benchmarks/results/emotion/round-5-error-analysis/localization-split.json`）

| 场景组 | 匹配的帧级人脸 |
| --- | ---: |
| 七类照片和短片 | 56/56 |
| 4 段真实摄像头录制 | 28/28 |
| 近距、低光、远距、双人视频回归 | 30/30 |
| 单人、多人、帽檐等照片回归 | 11/11 |
| 靠边侧脸 | 2/2 |
| 更小的远距脸、相邻小脸与背景 | 10/10 |

帽檐照片框住人物，帽檐照片的背景裁图返回空。远距笑脸片段 6/6 帧框对，叠区小脸的双人帧保留两张脸。4 段真实摄像头录制目前只有框标注。定位样本分组（本地文件 `benchmarks/results/emotion/round-2-localization/groups.json`） · 真实摄像头素材说明（本地文件 `benchmarks/dataset/emotion/webcam-reference/README.txt`）

将已用于调参的 RAVDESS 小集送入正式验收时，审核识别到照片和视频各 14 份素材重复，每端各有 2 个重叠人员，返回 `blocked` 和退出码 2。显式使用 `--preview` 会生成诊断结果。本轮的 71.43% 和 57.14% 属于预演结果。95% 目标待按人员分开的独立素材验收。正式验收拦截结果（本地文件 `benchmarks/results/emotion/round-5-error-analysis/acceptance-audit.json`）

## 补采和训练方案

1. **先补目标环境的七类标签。** 照片优先生气、惊讶、悲伤和中性。摄像头优先生气，再覆盖厌恶、害怕、惊讶和中性。起步验证可按约 10 位参与者，每人每类采一张照片和一段 3–5 秒稳定短片，约 70 张、70 段。补拍日常光、低光、侧脸、远距离和相邻双人。记录设备、场景、稳定时间及人脸框，易混样本可安排双人复标。[标注模板](annotations.example.json) · 目标摄像头补采清单（本地文件 `benchmarks/dataset/emotion/target-capture.txt`）
2. **按人锁定数据用途。** 同一人的照片、录像、裁图及增强版本进入同一组。多人同框的素材按参与者关联后整体划分。验证集用于选模型和阈值，训练集另行采集，独立验收集留到参数确定后使用。人员使用固定匿名编号，保留原始录像的对应关系。把用于训练及验证的清单传入 `--against`，审核人员、媒体指纹、七类标签和采样间隔。[数据审核入口](accept.py)
3. **照片先验证冻结骨干的分类层训练。** EmotiEffLib 提供 `enet_b2_7.pt`。先在固定裁图上核对该权重和当前 ONNX 的类别顺序、预处理和分数。拿到授权训练集后，先训练七类分类层，用独立验证组比较召回率与端到端指标。收益稳定后，再考虑以较低学习率解冻末端的少量层。[EmotiEffLib 原始权重](https://github.com/sb-ai-lab/EmotiEffLib/blob/main/models/affectnet_emotions/enet_b2_7.pt)
4. **摄像头可保留 MobileFaceNet 骨干训练轻量分类层。** 官方发布了当前使用的 ONNX 图。本机在临时内存副本中把最后 `Gemm` 的输入张量 `481` 额外暴露为 512 维输出，同时保留 `label` 输出。第三轮的 56 张固定裁图通过现有五点对齐和预处理后，增加特征输出的图与原图在 56/56 张上的最高标签相同，七类 logits 的最大绝对差为 0。这个验证为后续复用冻结特征提供了起点。之后可用授权样本训练一个七类线性分类层，再用当前规则比较片段准确率、覆盖率、标签跳变和 CPU 耗时。[OpenCV Zoo 模型目录](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) · 本机特征验证（本地文件 `benchmarks/results/emotion/round-5-error-analysis/mobile-head-probe.json`）
5. **先做小规模训练和导出对照。** 本机识别到 RTX 5060 Laptop GPU，驱动报告 8151 MiB 显存。评测虚拟环境已配置 ONNX Runtime CPU，训练时另建环境并验证 CUDA，按实际显存测定批量大小。确定候选后导出新 ONNX，核对七类映射和逐样本分数，再在目标 CPU 复测端到端指标及照片、摄像头的真实回归。实际训练待用户审核及授权数据到齐后启动。

## 实现与复跑

评测及验收支持 `--photo-emotion-model` 和 `--camera-emotion-model`，使用同一个模型时只预热一次。`review_errors` 和 `accept` 可以通过 `--video-rule camera-default` 使用网页当前规则。原有共享模型参数和等权视频评测仍可用于复跑历史结果。53 项 Python 和 6 项 Node 测试通过。[批量评测](evaluate.py) · [错例工具](review_errors.py)

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$python = '.\.venv\Scripts\python.exe'
$evidence = 'benchmarks/results/emotion'
$out = "$evidence/round-5-error-analysis"
$reference = 'benchmarks/dataset/emotion/ravdess-reference/manifest.json'
$localization = "$evidence/round-2-localization/manifest.json"
$flags = @('--detector','yunet','--yunet-threshold','0.85','--yunet-detect-before-align','--yunet-refine-input','--camera-long-edge','640','--repeats','3','--photo-emotion-model','enet_b2_7','--camera-emotion-model','mobilefacenet')

& $python -B -m benchmarks.emotion.accept $reference @flags --against $localization --video-rule camera-default --report "$out/acceptance-audit.json"
if ($LASTEXITCODE -ne 2) { throw 'The reused reference samples should be blocked by the acceptance audit' }
& $python -B -m benchmarks.emotion.accept $reference @flags --against $localization --video-rule camera-default --preview --report "$out/accept-preview.json"
& $python -B -m benchmarks.emotion.evaluate $localization @flags --report "$out/localization-split.json"
& $python -B -m benchmarks.emotion.review_errors "$out/localization-split.json" --video-rule camera-default --report "$out/error-review.json"
& $python -B -m unittest discover -s tests/web -p 'test_*.py'
node --test tests/web/camera-results.test.mjs
```

错例工具的报告包含第二轮回归和素材定位用例。七类准确率以上方 RAVDESS 预演为准。本地启动和模型切换使用第四轮启动命令。标注参考预演（本地文件 `benchmarks/results/emotion/round-5-error-analysis/accept-preview.json`） · 回归错例明细（本地文件 `benchmarks/results/emotion/round-5-error-analysis/error-review.json`） · [网页启动与切换](round-4-camera-report.md#L60)
