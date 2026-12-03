# 阶段 3 摄像头采样与稳定性交付报告

摄像头页可以在 640 和 960 像素上传上限之间切换，并显示实时采集尺寸、上传尺寸、JPEG 大小和最近一次识别耗时。当前默认 640。网页对匹配到同一张脸的最近三帧七类分数取平均，再按最高分展示表情。

## 修改范围

- `webapp/public/camera.html`、`webapp/public/assets/camera.css` 和 `camera.js` 增加采样选项和实时指标。浏览器优先请求 1280×720，页面显示设备实际提供的视频尺寸。上传按比例缩小，采集长边低于所选上限时按原尺寸编码。 [W3C 采集约束](https://www.w3.org/TR/mediacapture-streams/)
- `webapp/public/assets/camera-results.mjs` 按相邻帧人脸框 IoU 关联。同一对框需达到 0.35 且双方都只有一个匹配候选。多人独立取平均，未匹配、匹配歧义或人脸离开时对应的历史结束。
- `camera.js` 每 500 毫秒最多发起一次上传。切换尺寸会清除历史并丢弃在途的旧尺寸结果。距采样超过 1.5 秒的结果会清除或丢弃。停止及退出时取消在途请求和定时器，并释放媒体轨道。
- `emotion-ui.js` 可展示「表情不明确」和七类分数。当前网页按三帧平均后的最高分展示，两个分数阈值作为离线候选。
- `benchmarks/emotion/` 增加双分辨率视频生成、JPEG 字节数记录和稳定性回放。回放复用网页的 JavaScript 逻辑及阶段 1 的标注计分。测试入口为 `tests/web/camera-results.test.mjs` 和 `tests/web/check_camera_browser.py`。

## 640 与 960 采样对照

使用同一段 1280×720、10 FPS 的合成视频，覆盖近距离、低光、远距离、双人和纯背景。每个场景 3 秒，采样间隔 0.5 秒，共 30 帧。检测器使用 YuNet 0.85，两个分辨率都按 JPEG 85 质量编码。Windows ONNX Runtime CPU 每帧预热一次并计时三次。表中延迟从图片解码完成算起，包含检测、表情推理和结果整理。

| 指标 | 长边 640 | 长边 960 |
|---|---:|---:|
| 实际上传尺寸 | 640×360 | 960×540 |
| JPEG 大小中位数 | 11.0 KiB | 19.8 KiB |
| 框对的稳定片段人脸目标 | 4/5 | 4/5 |
| 背景误框 / 重复框 | 0 / 0 | 0 / 0 |
| 原始标签跳变 / 可比相邻对 | 5/20 | 6/20 |
| 三帧平均后标签跳变 / 可比相邻对 | 3/20 | 2/20 |
| CPU 推理 P50 / P95 | 10.31 / 51.30 ms | 21.04 / 67.75 ms |

近距离和低光片段均检测到人脸并判为 `happy`，双人片段每个采样帧保留两张脸，空场景均返回空。远距离样例的脸在 640 像素输入中只有约 23 像素宽，两档在该段都漏检。960 的 JPEG 中位数约为 640 的 1.8 倍，检测命中相同，因此 640 作为默认值。

双人片段占全部 20 对可比相邻结果中的 10 对。640 档仍有 3 次跳变，960 档仍有 2 次。双人的标注只用于验证人脸框和观察标签变化。

## 分数阈值对照

以下规则应用于三帧平均后的七类分数。最高分和分差按接口输出的百分制数值比较。

| 展示规则 | 640 已框对且有标签输出的帧目标 | 960 已框对且有标签输出的帧目标 | 两档各自的稳定片段可判定比例 | 两档各自的端到端正确率 |
|---|---:|---:|---:|---:|
| 按最高分 | 24/24 | 24/24 | 2/3 | 2/3 |
| 最高分至少 60 | 18/24 | 18/24 | 2/3 | 2/3 |
| 前两名至少差 10 个百分点 | 22/24 | 21/24 | 2/3 | 2/3 |
| 同时满足两项 | 18/24 | 18/24 | 2/3 | 2/3 |

可判定比例以全部有表情标注的稳定片段目标为分母，漏检仍占一个目标。三个目标均为同源素材的 `happy`，远距离片段漏检。两个阈值都会减少已有框的单帧标签输出，按片段判对的目标均为 2/3。扩大七类实拍验证集后，再决定是否在网页显示「表情不明确」。

## 浏览器验收

- 在 Windows 无头 Chrome 中注入 1280×720 的测试视频源，两档都通过浏览器 JPEG 编码和真实 `POST /api/emotion`。YuNet 和 Haar 都正确返回单人和七类得分，照片页也通过单人及七类得分检查。
- 浏览器单人帧的 JPEG 为 13.5 / 23.7 KiB。按 640 / 960 的顺序，从画面采样到浏览器读完 API 响应，YuNet 单次为 33 / 65 ms，Haar 单次为 52 / 99 ms。这组耗时包含 JPEG 编码和本机 HTTP。
- 用固定 API 序列覆盖单帧表情尖峰、持续表情变化、镜像坐标、多人进出、空画面、慢请求、停止、重开、离开页面。视频源和表情变化均由测试脚本控制。
- 起效的最短提交间隔约 504 毫秒，峰值同时请求数为 1。旧结果在采样超过 1.5 秒后消失，1.85 秒才返回的帧没有重绘。中途停止的请求被取消，退出后视频轨道已结束。
- 从持续改变后第一帧发出请求到标签翻转，控制序列测得约 0.53 秒。目标设备上从实际做出表情到标签变化的时间待实测。
- Python 网页与评测测试 16 项、Node 平滑与分数规则测试 4 项均通过。

## 复跑与本地启动

逐帧数据见 640 像素结果（本地文件 `benchmarks/results/emotion/stage-3/yunet-640.json`）、960 像素结果（本地文件 `benchmarks/results/emotion/stage-3/yunet-960.json`） 和 平滑及阈值对照（本地文件 `benchmarks/results/emotion/stage-3/comparison.json`）。以下命令使用本机的现有虚拟环境和阶段 2 缓存。浏览器检查需要 Playwright 和本机 Chrome，离线回放需要 Node.js。

```powershell
# 在仓库根目录运行

$env:DEEPFACE_HOME = (Resolve-Path .venv/review-face-detector).Path
$env:DEEPFACE_FACE_DETECTOR = 'yunet'
$env:DEEPFACE_YUNET_SCORE_THRESHOLD = '0.85'
$env:PYTHONIOENCODING = 'utf-8'
$cameraRun = 'benchmarks/results/emotion/stage-3'

.\.venv\Scripts\python.exe -B -m benchmarks.emotion.make_camera_regression --output-dir $cameraRun
foreach ($edge in @(640,960)) {
    .\.venv\Scripts\python.exe -B -m benchmarks.emotion.evaluate "$cameraRun/manifest.json" --detector yunet --yunet-threshold 0.85 --camera-long-edge $edge --repeats 3 --report "$cameraRun/yunet-$edge.json"
}
.\.venv\Scripts\python.exe -B -m benchmarks.emotion.camera_summary "$cameraRun/yunet-640.json" "$cameraRun/yunet-960.json" --report "$cameraRun/comparison.json"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web -v
node --test tests/web/camera-results.test.mjs
.\.venv\Scripts\python.exe -B tests/web/check_camera_browser.py --video "$cameraRun/camera.avi" --chromium 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```

用以下命令启动后，打开 [本地摄像头页](http://127.0.0.1:8001/camera)。保持同一位置和光照，开启摄像头并分别选择 640 与 960，查看实际采集、上传尺寸和识别耗时。切回 640 可立即恢复默认采样。切回 Haar 时先停止本次 Uvicorn，再将 `DEEPFACE_FACE_DETECTOR` 设为 `opencv` 并重跑启动命令。

```powershell
# 在仓库根目录运行

.\.venv\Scripts\python.exe -B -m uvicorn webapp.main:app --host 127.0.0.1 --port 8001
```

如果要在 Compose 环境恢复阶段 2 网页，使用阶段 2 已构建的应用镜像标签，随后在 `deploy` 目录重新启动 `app` 服务。本机阶段 2 验收镜像的 `DEEPFACE_RELEASE` 值为 `detector-check`。 [部署回退方式](../../deploy/README.md)

## 待审核

本轮用可重跑的模拟视频验证采样和响应。需要在常用浏览器及目标摄像头确认实际采集尺寸、不同距离和光照下的识别效果，以及动作到标签变化的时间。核验 95% 目标还需要由人员隔离的独立七类表情标注集，覆盖照片和实际录制的稳定视频片段。
