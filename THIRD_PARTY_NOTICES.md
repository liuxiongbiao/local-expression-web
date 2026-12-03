# 第三方项目与素材

Local Expression Web 的应用开发由 [jg2ryn96-arch](https://github.com/jg2ryn96-arch) 维护，开发过程使用了 Codex。应用代码按 [MIT](LICENSE) 发布，其中保留了 DeepFace 的原版权与许可声明。组件、权重和数据各自适用下列来源的条款。

## 代码和模型

| 项目 | 用途与版本 | 许可与发布方式 |
| --- | --- | --- |
| [DeepFace](https://github.com/serengil/deepface) | 人脸检测、对齐与 ONNX 推理接口。锁定上游提交 `632617bfae55a9cc4d100bfbb9535249954d57a8`，安装时校验归档 SHA-256。 | [Sefik Ilkin Serengil，MIT](https://github.com/serengil/deepface/blob/632617bfae55a9cc4d100bfbb9535249954d57a8/LICENSE)。公开应用通过依赖安装，仓库与 Docker 构建上下文只携带应用代码。 |
| [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 默认检测和五点定位。权重为 `face_detection_yunet_2023mar.onnx`，应用下载时校验大小和 SHA-256。 | [Shiqi Yu，MIT](webapp/third_party/opencv-zoo-yunet/LICENSE)。源码包提供许可和来源，镜像构建从上游缓存权重。 |
| [OpenCV Zoo Facial Expression Recognition](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) | 默认七类表情模型。权重为 `facial_expression_recognition_mobilefacenet_2022july.onnx`，应用下载时校验大小和 SHA-256。 | [Apache-2.0](webapp/third_party/opencv-zoo-mobilefacenet/LICENSE)。源码包提供许可和来源，镜像构建从上游缓存权重。 |
| [DeepFace Emotion](https://github.com/serengil/deepface_models) | 历史基线与可选对照模型。权重为 `facial_expression_model_weights.onnx`。 | 上游权重仓库提示适用所集成模型的条款。具体权重的再分发授权待确认，公开包仅保留对照入口。 |
| [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib/tree/af833487321c3efdcb1768a91a6c656a1986fdf6) | 历史照片候选。权重为 `enet_b2_7.onnx`，固定源提交 `af833487321c3efdcb1768a91a6c656a1986fdf6`。 | 上游声明代码为 Apache-2.0，当前权重的再分发授权待确认。公开包仅保留可选运行和对照入口。请按上游要求引用论文。 |
| [ONNX Model Zoo FER+](https://github.com/onnx/models/blob/main/validated/vision/body_analysis/emotion_ferplus/README.md) | 离线候选。权重为 `emotion-ferplus-8.onnx`，固定源提交 `4c46cd00fbdb7cd30b6c1c17ab54f2e1f4f7b177`。 | 官方模型卡标为 MIT。公开包提供评测适配器，运行对照时按模型卡取得文件并保留署名。 |

[Python 依赖](requirements_web.txt)和 [Linux 约束](deploy/constraints-linux.txt)记录 FastAPI、Uvicorn 等运行库的版本。依赖包的许可文件随各包安装。Docker 构建使用 [Python 官方镜像](https://hub.docker.com/_/python)，部署反向代理使用 [Caddy](https://github.com/caddyserver/caddy/blob/master/LICENSE)。

## 测试夹具与数据

- [测试夹具](tests/web/fixtures/README.md)中的单人和双人照片是本项目生成的虚构人像，纯背景由代码生成。演示截图使用同一批素材。公开包中的夹具用于检查画框、数量和 API，历史准确率来自当时的带标签参考素材。
- 历史七类对照使用 [RAVDESS](https://zenodo.org/records/1188976)（CC BY-NC-SA 4.0）。真实摄像头的人脸定位对照使用 [DevEmo+](https://zenodo.org/records/21293919)（CC BY-NC 4.0）。公开包提供指标、方法和标注模板，原始媒体按各数据集的适用条件获取。
- 原 DeepFace Logo 由 [Adrien Coquet](https://thenounproject.com/coquet_adrien/) 创作，上游标注 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。公开界面使用本应用的 CSS 标识。发布范围以应用源码、说明、重新生成的测试夹具和演示为准。
