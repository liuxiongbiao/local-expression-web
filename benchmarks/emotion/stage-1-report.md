# 阶段 1 批量评测与 Haar 基线交付报告

本阶段交付本地照片和短视频批量评测、标注模板，以及切换检测器前的 Haar 基线。评测和网页共享表情推理入口，使用现有 DeepFace Emotion 权重。

## 完成项

- `evaluate.py` 为每个输入记录人脸框、七类分数和推理耗时。照片按标注脸计数，视频按同一个人在一段稳定表情里计数。
- `metrics.py` 以 IoU 0.5 和一对一匹配区分漏检、背景误检、重复框及分类错误。视频用已标注帧的严格多数决定该段结果，票数不足记为无法判定。
- `annotations.example.json` 提供照片、纯背景和视频片段模板。`make_regression.py` 从仓库样例生成远距离、相邻双人、纯色背景和移动短视频，另可加入用户提供的帽檐截图。
- 14 项网页和评测测试通过，覆盖多人匹配、重复框与背景误检区分、视频按段投票和数据错误处理。

## 实测基线

Windows 本机使用 ONNX Runtime CPU 和 OpenCV 5.1.0。每个输入先执行 1 次不计时的推理，再计时 3 次。耗时包含检测、分类和结果整理。

| 指标 | 8 张照片 | 1 段合成视频 |
|---|---:|---:|
| 标注人脸目标 | 8 | 1 |
| 框对的人脸目标 | 7 | 1 |
| 漏检 | 1 | 0 |
| 背景误检框 | 2 | 0 |
| 重复框 | 0 | 0 |
| 有表情标注的目标 | 2 | 1 |
| 表情判对 | 2 | 1 |
| 判错或无法判定 | 0 | 0 |
| 推理中位数 / P95 | 26.34 / 274.95 ms | 31.56 / 34.03 ms |

帽檐截图漏掉人物，并在左侧背景返回一个框。仅保留树丛和岩石的背景裁图也返回一个框。空白图没有框，原双人图和相邻双人合成图均匹配到两张脸。视频在 0、0.5 和 1 秒的三帧都匹配到同一个人，汇总计一个目标。

表情标注只覆盖清晰微笑的原图及同源衍生样例。正式评估 95% 需要不同人员、七类表情、实际设备录制的短视频和事先保留的独立验收集。

## 复跑命令

以下命令从仓库根目录运行。帽檐截图会从本机路径读取。若临时文件已清理，生成器会报告缺项并继续生成其余样例。基线原始结果保存在 baseline-haar.json（本地文件 `benchmarks/results/emotion/baseline-haar.json`）。

```powershell
# 在仓库根目录运行

$env:PYTHONIOENCODING = 'utf-8'
$hatScreenshot = 'benchmarks/results/emotion/hat.png'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.make_regression --output-dir benchmarks/results/emotion/regression --hat-screenshot $hatScreenshot
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate benchmarks/results/emotion/regression/manifest.json --detector opencv --report benchmarks/results/emotion/baseline-haar-replay.json --repeats 3
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
```
