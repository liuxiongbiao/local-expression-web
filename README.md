# Local Expression Web

基于 DeepFace 的本地七类表情识别与评测工具。支持浏览器上传照片、摄像头实时画框及 CPU 推理。由 [jg2ryn96-arch](https://github.com/jg2ryn96-arch) 维护。

CPU-first browser app for seven-class facial expression estimation. It serves a photo page, a webcam page, and a benchmark suite for comparing detection and classification. Built on [DeepFace](https://github.com/serengil/deepface).

![图片页对双人测试素材的画框和七类得分](docs/demo-photo.png)

## 快速开始 · Quick start

克隆 GitHub 仓库或解压下载的 ZIP，在包含 `requirements_web.txt` 的目录打开终端。Windows 快速开始使用 Python 3.11，第一次安装和启动需访问 PyPI 和 GitHub，用于下载依赖及 YuNet、MobileFaceNet 权重。已有可用虚拟环境时，可以直接执行最后一行。

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements_web.txt
.\.venv\Scripts\python.exe -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

**Docker**

```bash
docker build -f deploy/Dockerfile -t local-expression-web:local .
docker run --rm -p 127.0.0.1:8000:8000 local-expression-web:local
```

| 地址 | 功能 |
| --- | --- |
| [http://127.0.0.1:8000/](http://127.0.0.1:8000/) | 上传照片，查看人脸位置、七类得分，下载 PNG 或 JPEG |
| [http://127.0.0.1:8000/camera](http://127.0.0.1:8000/camera) | 授权摄像头，实时查看多人表情和低置信度提示 |
| [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) | 查看 API，向 `POST /api/emotion` 上传 `img`，可用 `source=photo` 或 `source=camera` |

用[单人、双人和纯背景图片](tests/web/fixtures/README.md)试跑，预期分别检测到 1、2、0 张脸。摄像头需要浏览器授权，使用本机回环地址或 HTTPS。启用摄像头后，抽样帧会发送给所连接的服务处理。

[Linux 与 Caddy 部署](deploy/README.md) · [评测与标注](benchmarks/emotion/README.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

## 应用层开发

- **界面与接口** · FastAPI 提供照片、摄像头与共用的多脸识别接口。前端显示每张脸的分数，支持导出带标注图片。 [服务入口](webapp/main.py)
- **检测与裁剪** · 默认 YuNet 0.85，先检测再对齐，并在需要时进行低光补偿、小脸回查和重叠候选合并。支持切换到 OpenCV Haar。 [人脸裁剪](webapp/face_crops.py) · [第二轮评测](benchmarks/emotion/round-2-localization-report.md)
- **模型对照** · 在固定裁图上比较 DeepFace Emotion、MobileFaceNet、ENet 与 FER+。照片和摄像头支持分别配置模型。公开版两路默认 MobileFaceNet。 [第三轮评测](benchmarks/emotion/round-3-model-comparison-report.md)
- **摄像头稳定性** · 每秒最多提交两帧，按人关联人脸框，对三帧得分做时序平滑，并显示低置信度提示。 [结果处理](webapp/public/assets/camera-results.mjs) · [第四轮评测](benchmarks/emotion/round-4-camera-report.md)
- **评测与部署** · 按标注框匹配并统计漏检、误检、重复框、表情错判和 CPU 延迟，提供自动化测试和 Compose 部署。 [评测脚本](benchmarks/emotion/README.md) · [部署配置](deploy/compose.yml)

## 已记录的参考结果

| 测试 | 样本与结果 |
| --- | --- |
| 定位优化 | 真实摄像头标注帧中，IoU 匹配从 26/28 提升到 28/28。 [定位报告](benchmarks/emotion/round-2-localization-report.md) |
| 照片表情 | 历史照片配置 `enet_b2_7`，14 张中判对 10 张，后端 P50 / P95 为 83.62 / 173.62 ms。 [错例报告](benchmarks/emotion/round-5-error-analysis-report.md) |
| 视频表情 | 历史摄像头配置 MobileFaceNet，14 段中判对 8 段，后端 P50 / P95 为 55.47 / 112.99 ms。 [错例报告](benchmarks/emotion/round-5-error-analysis-report.md) |

上述结果来自小规模参考素材。正式正确率在目标环境的独立标注集上分别验收照片和摄像头。输出标签描述模型对可见面部表情的估计。

## 配置与测试

照片与摄像头的模型由 `DEEPFACE_PHOTO_EMOTION_MODEL` 和 `DEEPFACE_CAMERA_EMOTION_MODEL` 指定。复跑历史分流配置时，在启动命令前执行以下 PowerShell 设置，并遵循模型的来源条款。具体权重来源见[第三方说明](THIRD_PARTY_NOTICES.md)。

```powershell
$env:DEEPFACE_PHOTO_EMOTION_MODEL = 'enet_b2_7'
$env:DEEPFACE_CAMERA_EMOTION_MODEL = 'mobilefacenet'
```

恢复公开版模型默认值时，清除这两项以及旧的共用变量 `DEEPFACE_EMOTION_MODEL`，然后重启服务。检测、构建和回退步骤见[部署说明](deploy/README.md)。

安装测试依赖后，在仓库根目录运行 Python 和 Node.js 回归。浏览器复测及短片生成命令见[评测说明](benchmarks/emotion/README.md)。

```powershell
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements_web_test.txt
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/web
node --test tests/web/camera-results.test.mjs
```

## 公开源码包

在开发工作区运行 `python scripts/export_expression_web.py`，生成 `dist/local-expression-web.zip`。解压后的 `local-expression-web` 目录可作为独立 Git 仓库的根目录。包内提供应用、评测、测试、部署、生成的测试夹具和许可文件。DeepFace 源码由安装命令按固定提交获取。

## 许可与致谢

应用使用 [MIT](LICENSE)。DeepFace 由 Sefik Ilkin Serengil 及上游贡献者开发，本项目使用固定的上游依赖。模型、数据和测试素材来源见[第三方许可与引用](THIRD_PARTY_NOTICES.md)及[引用文件](CITATION.cff)。
