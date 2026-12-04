# Local Expression Web

基于 [DeepFace](https://github.com/serengil/deepface) 二次开发的本地表情识别与评测项目。用浏览器上传照片，或开启摄像头实时查看多人画框和七类表情得分。推理默认使用 ONNX Runtime CPU，由 [liuxiongbiao](https://github.com/liuxiongbiao) 维护。

Run seven-class facial expression estimation on photos and webcam frames with a local FastAPI server and CPU inference.

![用双人测试图运行照片识别页](docs/demo-photo.png)

## 上游来源与二次开发

DeepFace 提供人脸检测、对齐、原版 Emotion 模型及 ONNX 推理工具。本项目在这些接口之上加入网页应用和评测流程。安装时锁定上游提交 [`632617b`](https://github.com/serengil/deepface/tree/632617bfae55a9cc4d100bfbb9535249954d57a8)，版本及归档校验值记录在 [运行依赖](requirements_web.txt)。

| 升级项 | 增加的功能 | 对应代码 |
| --- | --- | --- |
| 浏览器识别 | 用 FastAPI 接入照片与摄像头页面，共用一个多人表情 API。照片支持预览、切换人脸得分及下载带框的 PNG 或 JPEG。 | [后端](webapp/main.py) · [照片页](webapp/public/index.html) · [摄像头页](webapp/public/camera.html) |
| 人脸定位和裁剪 | 默认用 YuNet 0.85 在原图中定位，再逐张脸对齐。低光或小脸场景可补检，重叠候选框会合并。可切回 OpenCV Haar 对照。 | [定位与裁剪](webapp/face_crops.py) |
| 表情模型与输入来源 | 接入 OpenCV Zoo MobileFaceNet 与 EmotiEffLib ENet，并支持 DeepFace Emotion 对照。照片和摄像头可以独立选模。离线评测还支持 FER+。 | [模型配置](webapp/emotion_models.py) · [ONNX 候选模型](webapp/onnx_expression.py) |
| 摄像头稳定性 | 支持长边 640 或 960 像素，每秒最多提交两帧并串行请求。按人关联结果、平滑最近三帧得分，显示低置信度提示并及时清理旧框。 | [采集与上传](webapp/public/assets/camera.js) · [时序规则](webapp/public/assets/camera-results.mjs) |
| 回归评测与交付 | 提供照片和视频标注、固定裁图对照、错例归因及 CPU 延迟统计。包括可公开分享的测试素材、自动化回归和 Docker Compose 部署。 | [评测工具](benchmarks/emotion/README.md) · [测试夹具](tests/web/fixtures/README.md) · [部署说明](deploy/README.md) |

## 快速开始

### Windows PowerShell

使用 Git 下载时，在要保存项目的目录执行下面两行。

```powershell
git clone https://github.com/liuxiongbiao/local-expression-web.git
Set-Location .\local-expression-web
```

也可以从仓库页面下载并解压 ZIP，然后在包含 `requirements_web.txt` 的目录打开 PowerShell。需要 Python 3.11。第一次安装及下载默认模型权重时，需要能访问 PyPI 和 GitHub。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements_web.txt
.\.venv\Scripts\python.exe -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

启动完成后打开以下页面。已有可用环境时，日常启动可以直接执行最后一行。

| 地址 | 用途 |
| --- | --- |
| [图片识别](http://127.0.0.1:8000/) | 上传 JPEG、PNG、BMP 或 WebP，查看结果并导出标注图片。 |
| [摄像头识别](http://127.0.0.1:8000/camera) | 允许浏览器使用摄像头，查看实时画框和表情分数。 |
| [交互式接口文档](http://127.0.0.1:8000/docs) | 查看请求格式，并在浏览器内测试 API。 |
| [健康检查](http://127.0.0.1:8000/healthz) | 模型就绪后返回 `{"status":"ready"}`。 |

可先上传[单人、双人和纯背景测试图](tests/web/fixtures/README.md)，预期分别得到 **1、2、0** 张脸。摄像头页面通过本机回环地址或 HTTPS 使用。开启后，抽样帧会发送给当前连接的 FastAPI 服务，并在该服务上处理。

### Docker

从仓库根目录运行。镜像构建时下载并校验默认的 YuNet、MobileFaceNet 权重。以下命令将服务绑定到本机，页面地址与 Windows 启动方式相同。

```bash
docker build -f deploy/Dockerfile -t local-expression-web:local .
docker run --rm -p 127.0.0.1:8000:8000 local-expression-web:local
```

Linux 服务器上的 Compose、Caddy、HTTPS、访问权限和回退配置见[部署说明](deploy/README.md)。

## 接口与模型配置

`POST /api/emotion` 接收 multipart 表单。`img` 是图片文件，上限为 10 MB 和 1600 万像素。`source` 可选 `photo` 或 `camera`，省略时按照片处理。

```powershell
curl.exe --fail -F "img=@tests/web/fixtures/pair.png" -F "source=photo" http://127.0.0.1:8000/api/emotion
```

响应包含解码后的 `image_width`、`image_height` 和 `results`。每张脸有 `region`（像素坐标 `x`、`y`、`w`、`h`）、`dominant_emotion` 和七类 `emotion` 得分。画面没有检测到脸时，`results` 为 `[]`。七类标签为愤怒、厌恶、恐惧、高兴、悲伤、惊讶和中性，表示模型对画面中可见表情的估计。 [接口实现](webapp/main.py#L233)

公开默认配置为 **YuNet 0.85 + MobileFaceNet**，两页都使用同一套检测设置。环境变量在启动前设置。

| 变量 | 默认行为 |
| --- | --- |
| `DEEPFACE_FACE_DETECTOR` | 默认为 `yunet`，设为 `opencv` 可以使用 Haar 检测器。 |
| `DEEPFACE_YUNET_SCORE_THRESHOLD` | YuNet 检测阈值，默认 `0.85`。 |
| `DEEPFACE_YUNET_DETECT_BEFORE_ALIGN` | 默认 `1`，先在原图定位，再对齐每张脸。 |
| `DEEPFACE_YUNET_REFINE_INPUT` | 默认 `1`，在定位路径中启用低光补偿与小脸回查。 |
| `DEEPFACE_PHOTO_EMOTION_MODEL`、`DEEPFACE_CAMERA_EMOTION_MODEL` | 可以分别设为 `mobilefacenet`、`enet_b2_7` 或 `deepface`。单页变量留空时继承 `DEEPFACE_EMOTION_MODEL`，三项留空时两页均用 MobileFaceNet。 |

复测历史照片配置时，可在 PowerShell 中设置 `$env:DEEPFACE_PHOTO_EMOTION_MODEL = 'enet_b2_7'` 后重启。使用可选权重前，查阅模型对应的来源条款。容器内的权重挂载与配置切换见 [部署说明](deploy/README.md#切换与回退) 和 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 评测记录

| 对照 | 样本与结果 |
| --- | --- |
| 人脸定位 | 4 段真实摄像头记录的 28 个标注帧中，YuNet 裁剪与输入优化前后的人脸框匹配从 **26/28 提升到 28/28**。 [定位报告](benchmarks/emotion/round-2-localization-report.md) |
| 多模型对照 | DeepFace Emotion、MobileFaceNet、ENet 和 FER+ 用相同的 **56 张人脸裁图**比较，记录各类召回与 CPU 耗时。 [模型报告](benchmarks/emotion/round-3-model-comparison-report.md) |
| 摄像头稳定性 | 同一批 14 段有标注短片上，显示标签变化从 **10 次降到 9 次**，包含进入或退出「表情不明确」。片段正确数为 **8/14**。 [摄像头报告](benchmarks/emotion/round-4-camera-report.md) |
| 端到端参考结果 | 历史照片配置 ENet 判对 **10/14**，后端 P50 / P95 为 **83.62 / 173.62 ms**。历史摄像头配置 MobileFaceNet 判对 **8/14**，后端 P50 / P95 为 **55.47 / 112.99 ms**。 [错例报告](benchmarks/emotion/round-5-error-analysis-report.md) |

端到端正确率以人工标注目标为分母，人脸框匹配且表情判对计为正确。漏检、重复框、背景误检和无法判定分别统计。表中结果对应当时的配置和参考样本，正式正确率需要目标环境中按人员划分的独立验收集。 [评测口径与复跑命令](benchmarks/emotion/README.md)

## 目录与验证

| 路径 | 内容 |
| --- | --- |
| [`webapp/`](webapp/) | FastAPI、图片解码、检测裁剪及表情推理。 |
| [`webapp/public/`](webapp/public/) | 照片与摄像头页面及静态资源。 |
| [`tests/web/`](tests/web/) | API、模型、桌面示例、摄像头回归及公开样图。 |
| [`benchmarks/emotion/`](benchmarks/emotion/) | 批量评测、标注模板和历史对照报告。 |
| [`deploy/`](deploy/) | Dockerfile、Compose 和 Caddy 配置。 |
| [`camera_demo.py`](camera_demo.py) 和 [`image_demo.py`](image_demo.py) | Windows 桌面演示入口。摄像头演示需要带 GUI 功能的 OpenCV 环境，图片演示使用 Tkinter。 |

在 Windows 上安装测试依赖后运行 Python 测试。摄像头时序测试还需要 Node.js，仓库 CI 使用 Node.js 22。

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements_web_test.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web
node --test tests/web/camera-results.test.mjs
```

浏览器回归使用模拟摄像头和真实本地 API，可以复测多人画框、镜像、停止和下载。需要重新打包源码时，运行 `python scripts/export_expression_web.py`。 [浏览器回归说明](benchmarks/emotion/README.md#浏览器回归) · [打包脚本](scripts/export_expression_web.py)

## 许可与致谢

应用使用 [MIT](LICENSE)。DeepFace 由 Sefik Ilkin Serengil 及贡献者开发，保留上游版权及许可。YuNet、MobileFaceNet、其他候选模型和评测素材各自适用其来源条款。公开夹具中的单人和双人图片是本项目生成的虚构人像，纯背景由代码生成。 [第三方许可与模型来源](THIRD_PARTY_NOTICES.md) · [引用信息](CITATION.cff)
