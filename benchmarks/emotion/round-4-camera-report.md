# 第四轮 · 照片与摄像头独立选模及摄像头稳定性复测

2026 年 12 月 3 日，待审核。

- 照片使用 `enet_b2_7`，摄像头使用 MobileFaceNet。两页共用第二轮确认的 YuNet 0.85、先检测后对齐和输入优化配置。Windows Chrome 已验证两个入口能分别使用选定模型。
- 14 段有标注短片仍判对 **8/14（57.14%）**。明确表情之间的跳变由 **10 次降至 8 次**，计入「表情不明确」的全部显示变化由 **10 次降至 9 次**。有明确标签的匹配帧由 42/42 变为 40/42。
- 照片保留第三轮的结果，`enet_b2_7` 判对 **10/14（71.43%）**，MobileFaceNet 对照为 8/14（57.14%）。

## 改动与选择

- 上传继续使用 `POST /api/emotion` 的 `img` 字段。可选 `source` 字段指定 `photo` 或 `camera`，省略时走照片模型。启动时预热所选模型，两路使用同一模型时共用一次预热。分别用 `DEEPFACE_PHOTO_EMOTION_MODEL`、`DEEPFACE_CAMERA_EMOTION_MODEL` 配置，旧的 `DEEPFACE_EMOTION_MODEL` 可作为共同回退值。[模型配置](../../webapp/emotion_models.py#L53) · [API 路由](../../webapp/main.py#L217)
- 同一张脸最近三次结果按从旧到新 `1∶1∶2` 加权，只有两次结果时按 `1∶2` 加权。从平滑得分接受新标签时，最高分至少 45，且前两名至少差 8 个百分点。如果上一标签仍至少有 32 分，且离当前最高分不超过 10 个百分点，可以保留它一帧。连续证据偏弱时显示「表情不明确」，仍保留画框和七项得分。阈值依据本轮短片选择。[平滑和判定实现](../../webapp/public/assets/camera-results.mjs#L6)
- 每张脸独立关联和保留历史。人脸离开、关联存在歧义、旧结果过期或切换采样尺寸时，对应历史清空。摄像头请求继续串行，每 500 毫秒最多开始一次。打开 `/camera?smoothing=baseline` 可对照原有的等权三帧规则，同一浏览器会话中的模型配置仍由服务端决定。[摄像头上传与渲染](../../webapp/public/assets/camera.js#L153)
- Compose 分别传入两路模型设置，构建镜像时按同一规则预缓存所需权重。本轮 Windows 进程和浏览器已实测，Linux Docker 的构建和启动仍待实跑。[部署配置](../../deploy/README.md)

## 同批短片对照

使用第三轮同一批 RAVDESS 标注短片和 DevEmo+ 摄像头短片。逐条核对过样本编号、采样帧号、标注、上传尺寸和 JPEG 字节数。长边 640，采样间隔 0.5 秒，使用同一轮 MobileFaceNet 的检测和七类分数回放各条规则。人脸按标注框 IoU ≥ 0.50 一对一匹配，每人每段计一个目标，表情由该人的标注帧严格多数决定。无法判定和漏检都占正确率分母。RAVDESS 原始逐帧结果（本地文件 `benchmarks/results/emotion/round-4-camera/reference-mobilefacenet.json`） · 真实摄像头原始逐帧结果（本地文件 `benchmarks/results/emotion/round-4-camera/webcam-mobilefacenet.json`）

### 14 段有表情标注的短片

「明确标签跳变」只统计同一人连续匹配且两帧都有确定标签时的切换。「全部显示变化」也计入从确定标签变为不明确、从不明确重新得到标签。后者各规则都比较同样的 28 对相邻匹配结果。

| 显示规则 | 片段判对 | 片段可判定 | 明确标签跳变 / 可比对 | 全部显示变化 / 可比对 | 明确标签帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单帧直接取最高分 | 9/14 | 13/14 | 14/28 | 14/28 | 42/42 |
| 原等权三帧 | 8/14 | 14/14 | 10/28 | 10/28 | 42/42 |
| 等权三帧，最高分至少 60 | 6/14 | 8/14 | 0/11 | 11/28 | 27/42 |
| 仅对最新帧加权 | 8/14 | 13/14 | 11/28 | 11/28 | 42/42 |
| 加权并使用 45 分和 8 点分差 | 7/14 | 10/14 | 6/20 | 13/28 | 36/42 |
| **网页当前规则，加入一帧保留** | **8/14** | **13/14** | **8/26** | **9/28** | **40/42** |

选取当前规则时优先保住等权基线的片段正确率，再比较全部显示变化。单帧规则多判对 1 段，但有 14 次明确标签切换。最高分设为 60 的规则只在 11 对相邻帧上有两个明确标签，仍有 11 次全部显示变化。当前规则的帧级判对数与基线均为 23/42。全部规则汇总和逐帧标签（本地文件 `benchmarks/results/emotion/round-4-camera/smoothing-comparison.json`）

- `ravdess-04-neutral` 的标注为中性。等权规则给出「悲伤、悲伤、中性」，当前规则给出「悲伤、中性、中性」，片段由判错变为判对。
- `ravdess-03-neutral` 的标注为中性。当前规则在前两帧显示不明确，第三帧显示中性，片段由判对变为无法判定。
- `ravdess-04-angry` 的「高兴、惊讶、高兴」仍会跳变，`ravdess-03-surprise` 的三帧仍被判为厌恶。当前规则保留了这些高分错例的模型输出。

### 4 段真实摄像头短片

两种平滑规则都匹配到 28/28 帧，背景误框和重复框均为 0。明确标签跳变从 1/24 降至 0/21，计入不明确后的全部显示变化均为 1/24。显示明确标签的帧从 28/28 变为 25/28。`devemo-plus-clip-080` 的后三帧由高兴变为不明确。这组短片只标了人脸框，用于定位和稳定性对照。

## CPU 耗时与网页验证

Windows Intel Core i9-14900HX，ONNX Runtime CPU。检测及分类从解码后计时，每个输入预热一次，再计时三次。平滑两种方案共用同一份推理结果，网页平滑本身在 Node.js 对每个输入和规则各额外计时 100 次。响应时间在 Chrome 用同一段受控标签变化测量。

| 计时范围 | 原规则 P50 / P95 | 当前规则 P50 / P95 |
| --- | ---: | ---: |
| 42 个标注视频帧的后端检测及分类 | 62.88 / 107.56 ms | 62.88 / 107.56 ms |
| 28 个真实摄像头帧的后端检测及分类 | 64.52 / 115.56 ms | 64.52 / 115.56 ms |
| 42 个标注视频帧的前端关联和标签判定 | 1.1 / 1.9 µs | 1.1 / 1.5 µs |
| 28 个真实摄像头帧的前端关联和标签判定 | 1.2 / 2.1 µs | 1.1 / 1.6 µs |

- Chrome 受控序列中，从持续改变后第一帧开始提交到标签翻转，两次运行的等权规则结果为 529.0 和 527.8 ms，当前规则为 527.0 和 529.3 ms。当前规则两次的最短提交间隔均超过 504 ms，峰值并发为 1。
- Chrome 用 640 和 960 两档走真实摄像头上传 API，单人和双人得分及画框通过。镜像、低置信度显示、多人进出、旧结果清理、慢请求、停止、重开及退出通过。照片单人、双人、PNG/JPEG 下载及超时重试通过。相同双人图提交给两路模型时，坐标相同，得分不同。省略 `source` 时复现照片结果。Chrome 验收日志（本地文件 `benchmarks/results/emotion/round-4-camera/browser-split-models.txt`）
- 51 项 Python 测试和 6 项 Node 测试通过。覆盖两路模型分发、共用模型回退、多人历史隔离、低置信度保留上限及跳变统计。
- 照片的后端 P50 / P95 为 `enet_b2_7` 97.15 / 155.20 ms，MobileFaceNet 62.91 / 129.84 ms。两次 RAVDESS 运行与一次真实摄像头运行的样本错误均为 0。照片复测原始结果（本地文件 `benchmarks/results/emotion/round-4-camera/reference-enet-b2-7.json`）
- 本轮样本用于调参和回归。95% 目标仍需使用目标设备采集、有七类表情标签且人物独立的照片与摄像头验收集。

## 本地启动与复跑

使用当前 `.venv` 和已有权重缓存。启动后打开 [照片页](http://127.0.0.1:8001/) 或 [摄像头页](http://127.0.0.1:8001/camera)。对照等权规则时打开 [摄像头基线页](http://127.0.0.1:8001/camera?smoothing=baseline)。如需恢复两页共用模型，清除两个页面的模型设置，将 `DEEPFACE_EMOTION_MODEL` 设为共同模型，再重启服务。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$env:DEEPFACE_BACKEND_ENGINE = 'onnx'
$env:DEEPFACE_ONNX_PROVIDERS = 'cpu'
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:DEEPFACE_YUNET_DETECT_BEFORE_ALIGN = '1'
$env:DEEPFACE_YUNET_REFINE_INPUT = '1'
$env:DEEPFACE_PHOTO_EMOTION_MODEL = 'enet_b2_7'
$env:DEEPFACE_CAMERA_EMOTION_MODEL = 'mobilefacenet'
.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

在另一终端进入项目目录，使用同一权重缓存重跑评测和前后对照。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = '.venv/review-face-detector'
$python = '.\.venv\Scripts\python.exe'
$data = 'benchmarks/dataset/emotion'
$out = 'benchmarks/results/emotion/round-4-camera'
$flags = @('--detector','yunet','--yunet-threshold','0.85','--yunet-detect-before-align','--yunet-refine-input','--camera-long-edge','640','--iou','0.5','--repeats','3')
& $python -B -m benchmarks.emotion.evaluate "$data/ravdess-reference/manifest.json" @flags --emotion-model mobilefacenet --report "$out/reference-mobilefacenet.json"
& $python -B -m benchmarks.emotion.evaluate "$data/webcam-reference/manifest.json" @flags --emotion-model mobilefacenet --report "$out/webcam-mobilefacenet.json"
& $python -B -m benchmarks.emotion.evaluate "$data/ravdess-reference/manifest.json" @flags --emotion-model enet_b2_7 --report "$out/reference-enet-b2-7.json"
& $python -B -m benchmarks.emotion.camera_summary "$out/reference-mobilefacenet.json" "$out/webcam-mobilefacenet.json" --timing-repeats 100 --report "$out/smoothing-comparison.json"
```

保留第一段的环境变量后运行代码测试和 Chrome 验收。浏览器脚本会起一个单独的本地服务。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -p 'test_*.py'
node --test tests/web/camera-results.test.mjs
.\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video 'benchmarks/results/emotion/stage-3/camera.avi' --chromium 'C:/Program Files/Google/Chrome/Application/chrome.exe' --pair-frame 90 --compare-smoothing --expect-split-models
```
