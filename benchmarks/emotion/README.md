# 表情识别本地评测

评测使用与网页相同的图片解码、检测和表情推理。结果为 JSON，包含每张照片或视频采样帧的检测框、七类得分、匹配结果和各次推理耗时，并分别汇总照片与视频。

## 运行回归样例

在仓库根目录的 PowerShell 中运行。公开夹具包含生成的单人、双人和纯背景图片。下方命令基于这些素材生成近景、低光、远距离和合成视频。原始帽檐截图可在取得使用许可后，通过 `--hat-screenshot` 传入已有的 398 × 459 像素截图。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.make_regression --output-dir benchmarks/results/emotion/regression

$manifest = 'benchmarks/results/emotion/regression/manifest.json'
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate $manifest --detector opencv --emotion-model mobilefacenet --report benchmarks/results/emotion/compare-opencv.json --repeats 3
foreach ($threshold in @('0.80', '0.85', '0.90')) {
    .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate $manifest --detector yunet --yunet-threshold $threshold --yunet-detect-before-align --yunet-refine-input --emotion-model mobilefacenet --report "benchmarks/results/emotion/compare-yunet-$threshold.json" --repeats 3
}
```

模型首次加载时会下载缺少的权重。可用 `DEEPFACE_HOME` 指向包含 `.deepface/weights` 的模型缓存根目录。评测入口使用 ONNX Runtime CPU。命令显式选用 MobileFaceNet，便于和公开网页的默认模型对照。

## 浏览器回归

安装 [测试依赖](../../requirements_web_test.txt)及 Playwright 的 Chromium 后，用公开素材生成短片。测试使用模拟摄像头和实际 API，可检查上传大小、多人框、镜像、时序和图片下载。已有本机 Chrome 时也可给测试传入 `--chromium` 可执行文件路径。

```powershell
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.make_camera_regression --output-dir benchmarks/results/emotion/public-camera
.\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video benchmarks/results/emotion/public-camera/camera.avi --pair-frame 95 --compare-smoothing
```

## 历史参考集

参考数据的原始媒体分别从 [RAVDESS](https://zenodo.org/records/1188976) 和 [DevEmo+](https://zenodo.org/records/21293919) 获取。按数据源条款将本地样本整理到 `benchmarks/dataset/emotion/`，使用[标注模板](annotations.example.json)建立清单。历史报告中的 `benchmarks/results/` 路径是对应命令的输出位置。 [样本构成与选取方式](round-1-baseline-report.md) · [许可说明](../../THIRD_PARTY_NOTICES.md)

## 标注自己的数据

- 复制 `annotations.example.json`。路径相对于清单所在目录，也可以使用绝对路径。用稳定的 `person_id` 关联同一个人的照片和视频。每帧标出该帧的全部目标人脸，一张脸标一次。
- 人脸框使用解码后原始画面的 `x`、`y`、`w`、`h`，照片以校正 EXIF 后的方向为准。表情值使用 `angry`、`disgust`、`fear`、`happy`、`sad`、`surprise`、`neutral`。`emotion: null` 表示只评人脸框。
- `faces: []` 是人工标注的无人脸样本，省略 `faces` 或设为 `null` 只记录模型输出。正式验收使用按人分开的独立人工标注集。
- 视频片段采用 `[start_s, end_s)`。恒定帧率视频中，每个 `time_s` 取不晚于该时间的名义帧，报告保存请求时间和帧号。省略 `frames` 时每 0.5 秒离线采样一帧。视频用 OpenCV 模拟网页的长边上限和 JPEG 85 质量，默认长边上限为 640，也可用 `--camera-long-edge 960`。报告保存采集尺寸、缩放后的尺寸和 JPEG 字节数，原始标注框按实际缩放转换。 [OpenCV 视频读帧属性](https://docs.opencv.org/4.13.0/d4/d15/group__videoio__flags__base.html)

## 读取指标

- 检测框按 IoU 一对一匹配，默认阈值 0.5。未匹配的标注计为漏检，未匹配预测与某个人脸框重叠达阈值时计为重复框，其余未匹配预测计为背景误检。负样本误检率的分母是人工标注的无人脸输入。
- 照片按标注脸计数。每段视频中同一个人计一次，按已标注出现帧的严格多数确定是否检测到，以及哪一类是最终表情。检测达到多数、表情投票未达多数时计为无法判定。背景和重复框仍按已标注帧计数。
- 端到端正确率的分母只含有人工表情标签的目标，漏检和无法判定计入分母。有数据读取错误的媒体分组会抑制汇总比率，仍保留已测明细。命令完成报告后以非零状态报告输入错误。
- 每个输入预热 1 次，再按 `--repeats` 计时。P50 和 P95 包含检测、分类及结果整理，计时范围从图片解码结束到结果生成。

## 摄像头稳定性

运行 `python -m benchmarks.emotion.camera_summary` 时可传入一份或多份评测 JSON。工具调用 Node.js 复用网页的历史关联、加权平滑和分数判断逻辑。`smoothed` 对应等权基线，`camera-default` 对应网页当前配置。输出包含相邻清晰标签的切换次数、含「表情不明确」的显示变化、可判定比例和端到端正确率。加入 `--timing-repeats 100` 可记录平滑和标签判定的 CPU 耗时。参见 [第四轮复跑命令与对照](round-4-camera-report.md)。

## 表情模型对照

使用 `python -m benchmarks.emotion.compare_models` 对一个或多个标注清单做同人脸裁图对照。它只对匹配到人工框的人脸比较分类，并报告各类召回率、混淆矩阵和单张脸耗时。先用 `--export-crops` 保存无损裁图，后用 `--from-crops --models` 让各模型在独立进程里读取同一份裁图清单。四模型对照使用 YuNet 0.85、`--yunet-detect-before-align` 和 `--yunet-refine-input`。用 `evaluate --emotion-model enet_b2_7` 可复跑新候选的完整流程。[第三轮四模型对照](round-3-model-comparison-report.md)

## 错例归因

用 `python -m benchmarks.emotion.review_errors` 读取已经生成的评测 JSON。照片按标注目标计数，视频通过 Node.js 重放选定规则后按人及稳定片段计数。输出按类别列出漏检、框对后判错及无法判定，几何误检独立记录。用 `--video-rule camera-default` 复跑第四轮选定的摄像头规则。[第五轮分流配置的错例和补采清单](round-5-error-analysis-report.md)

## 独立验收

确定网页的检测器、分类模型和摄像头采样设置后，用 `python -m benchmarks.emotion.accept` 跑一次固定配置。验收清单包含照片及目标摄像头视频。通过 `--against` 传入已用于调参的数据清单，检查人员编号或原始文件复用。照片和摄像头分别评分，每类都列出样本量和召回率。`--preview` 可以在回归素材上演练。 [阶段 6 的验收结果和命令](stage-6-report.md)

`evaluate` 和 `accept` 接受 `--photo-emotion-model` 和 `--camera-emotion-model`。未单独设定的入口使用 `--emotion-model`。复跑第四、五轮时，显式指定 `--photo-emotion-model enet_b2_7 --camera-emotion-model mobilefacenet`。评测公开默认配置时，两路使用 `--emotion-model mobilefacenet`，并在 `accept` 加上 `--video-rule camera-default`。 [第五轮复跑命令](round-5-error-analysis-report.md#实现与复跑)

正式验收会列出重复照片、同一录像中同一人的重叠片段，以及相隔不足 0.5 秒的摄像头标注帧。修正清单后再跑对应媒体。

评测和验收均可为 YuNet 添加 `--yunet-detect-before-align`，与网页的环境变量 `DEEPFACE_YUNET_DETECT_BEFORE_ALIGN=1` 对应。 [YuNet 远距离前后对照](yunet-alignment-report.md)
