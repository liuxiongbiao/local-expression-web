# 表情识别本地评测

评测使用与网页相同的图片解码、检测和表情推理。结果为 JSON，包含每张照片或视频采样帧的检测框、七类得分、匹配结果和各次推理耗时，并分别汇总照片与视频。

## 运行回归样例

在仓库根目录的 PowerShell 中运行。下方命令用仓库自带的单人、双人和纯背景图片生成近景、低光、远距离和合成视频样例，再比较 OpenCV Haar 和不同阈值下的 YuNet。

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

## 标注自己的数据

- 将获得使用授权的照片和短片放在本地。复制模板填写文件路径，可以使用相对清单所在目录的路径或绝对路径。用稳定的 `person_id` 关联同一个人的照片和视频。每帧标出该帧的全部目标人脸，一张脸标一次。 [标注模板](annotations.example.json)
- 人脸框使用解码后原始画面的 `x`、`y`、`w`、`h`，照片以校正 EXIF 后的方向为准。表情值使用 `angry`、`disgust`、`fear`、`happy`、`sad`、`surprise`、`neutral`。`emotion: null` 表示只评人脸框。
- `faces: []` 是人工标注的无人脸样本，省略 `faces` 或设为 `null` 只记录模型输出。正式验收使用按人分开的独立人工标注集。
- 视频片段采用 `[start_s, end_s)`。恒定帧率视频中，每个 `time_s` 取不晚于该时间的名义帧，报告保存请求时间和帧号。省略 `frames` 时每 0.5 秒离线采样一帧。视频用 OpenCV 模拟网页的长边上限和 JPEG 85 质量，默认长边上限为 640，也可用 `--camera-long-edge 960`。报告保存采集尺寸、缩放后的尺寸和 JPEG 字节数，原始标注框按实际缩放转换。 [OpenCV 视频读帧属性](https://docs.opencv.org/4.13.0/d4/d15/group__videoio__flags__base.html)

## 读取指标

- 检测框按 IoU 一对一匹配，默认阈值 0.5。未匹配的标注计为漏检，未匹配预测与某个人脸框重叠达阈值时计为重复框，其余未匹配预测计为背景误检。负样本误检率的分母是人工标注的无人脸输入。
- 照片按标注脸计数。每段视频中同一个人计一次，按已标注出现帧的严格多数确定是否检测到，以及哪一类是最终表情。检测达到多数、表情投票未达多数时计为无法判定。背景和重复框仍按已标注帧计数。
- 端到端正确率的分母只含有人工表情标签的目标，漏检和无法判定计入分母。有数据读取错误的媒体分组会抑制汇总比率，仍保留已测明细。命令完成报告后以非零状态报告输入错误。
- 每个输入预热 1 次，再按 `--repeats` 计时。P50 和 P95 包含检测、分类及结果整理，计时范围从图片解码结束到结果生成。

## 摄像头稳定性

运行 `python -m benchmarks.emotion.camera_summary` 时可传入一份或多份评测 JSON。工具调用 Node.js 复用网页的人脸关联、加权平滑和分数判断逻辑。`smoothed` 使用等权平滑，`camera-default` 使用网页当前配置。输出包含相邻清晰标签的切换次数、含「表情不明确」的显示变化、可判定比例和端到端正确率。加入 `--timing-repeats 100` 可记录平滑和标签判定的 CPU 耗时。

## 表情模型对照

使用 `python -m benchmarks.emotion.compare_models` 对一个或多个标注清单做同人脸裁图对照。工具对匹配到人工框的人脸比较分类，并报告各类召回率、混淆矩阵和单张脸耗时。先用 `--export-crops` 保存无损裁图，再用 `--from-crops` 读取裁图清单并用 `--models` 指定要对比的模型。要测试从检测到表情分类的完整流程，用 `evaluate` 的 `--emotion-model` 指定对应模型。

## 错例归因

用 `python -m benchmarks.emotion.review_errors` 读取已经生成的评测 JSON。照片按标注目标计数，视频通过 Node.js 重放选定规则后按人及稳定片段计数。输出按类别列出漏检、框对后判错及无法判定，背景误检和重复框独立记录。使用 `--video-rule camera-default` 可按网页的摄像头规则汇总。

## 独立验收

用 `python -m benchmarks.emotion.accept` 按固定配置测量端到端正确率。验收清单需要有人工标注的照片及目标摄像头视频。通过 `--against` 传入已用于调参的数据清单，检查人员编号或原始文件复用。报告按照片和摄像头分别评分，每类都列出样本量和召回率。

生成回归样例后，可用默认网页配置预览验收报告。

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.accept benchmarks/results/emotion/regression/manifest.json --preview --detector yunet --yunet-threshold 0.85 --yunet-detect-before-align --yunet-refine-input --emotion-model mobilefacenet --video-rule camera-default --report benchmarks/results/emotion/accept-preview.json
```

按自己部署的配置评测时，可使用 `--photo-emotion-model` 和 `--camera-emotion-model` 分别指定模型，两者留空时使用 `--emotion-model`。正式验收时传入独立标注清单并去掉 `--preview`。如报告列出重复照片、同一人重叠的录像片段或过于密集的帧标注，修正清单后再运行。
