# Local Expression Web 部署

FastAPI 通过 ONNX Runtime CPU 推理。容器内使用一个 Uvicorn 进程，Caddy 负责 HTTPS。应用服务在 Docker 内部网络运行。公共镜像的构建步骤从上游下载并校验 YuNet 与 MobileFaceNet，容器启动时读取映像中的缓存。 [模型与再分发条款](../THIRD_PARTY_NOTICES.md)

## 本机验收

从仓库根目录构建镜像并绑定本机回环地址。浏览器可以在 `http://127.0.0.1:8000/` 上传图片，在 `/camera` 授权摄像头。

```bash
docker build -f deploy/Dockerfile -t local-expression-web:local .
docker run --rm -p 127.0.0.1:8000:8000 local-expression-web:local
```

可在另一终端向接口上传测试夹具。单人、双人、纯背景的预期检测数分别为 1、2、0。

```bash
curl --fail http://127.0.0.1:8000/healthz
curl --fail -F 'img=@tests/web/fixtures/pair.png' http://127.0.0.1:8000/api/emotion
curl --fail -F 'img=@tests/web/fixtures/pair.png' -F 'source=camera' http://127.0.0.1:8000/api/emotion
```

独立 Compose 项目可检查 Linux 容器、两路 API、许可文件和检测器回退，运行后自动清理验收容器。

```bash
python tests/web/check_emotion_docker.py --release local
```

## Linux 与 Caddy

准备装有 Docker Engine 与 Compose 插件的 Linux 服务器，将域名解析到服务器，并允许入站 TCP 80 和 443。使用公网站点时，通过 HTTPS 为摄像头授权。 [Docker 安装](https://docs.docker.com/engine/install/) · [Caddy 自动 HTTPS](https://caddyserver.com/docs/automatic-https)

从仓库根目录进入 `deploy`，为部署创建单独的环境配置。

```bash
cd deploy
test -e .env || cp .env.example .env
chmod 600 .env
```

在 `.env` 中填写 `DEEPFACE_SITE_ADDRESS` 和 `DEEPFACE_RELEASE`。选择 `private` 时，设置账号并把生成的密码哈希写入 `DEEPFACE_AUTH_HASH='哈希'`，保留单引号。选择 `public` 可供访客直接访问。 [Caddy 基本认证](https://caddyserver.com/docs/caddyfile/directives/basic_auth)

```bash
docker run --rm -it caddy:2.11.9-alpine caddy hash-password
docker compose config --quiet
docker compose build app
docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
docker compose up -d --no-build --wait --wait-timeout 120
docker compose ps
```

检查域名的 HTTP 跳转、HTTPS 证书、`/healthz`，以及图片与摄像头页。指定人员模式可用 `curl --user reviewer` 交互输入访问口令。诊断时运行 `docker compose logs --tail 100 app caddy`。

## 切换与回退

| 设置 | 默认与用法 |
| --- | --- |
| `DEEPFACE_FACE_DETECTOR` | 默认 `yunet`。设为 `opencv` 使用 Haar。 |
| `DEEPFACE_YUNET_SCORE_THRESHOLD` | 默认 `0.85`。 |
| `DEEPFACE_YUNET_DETECT_BEFORE_ALIGN` | 默认 `1`，先定位再对齐。设为 `0` 可对照旧流程。 |
| `DEEPFACE_YUNET_REFINE_INPUT` | 默认 `1`，启用低光补偿和小脸回查。 |
| `DEEPFACE_PHOTO_EMOTION_MODEL`、`DEEPFACE_CAMERA_EMOTION_MODEL` | 默认留空。页面设置优先，其次继承 `DEEPFACE_EMOTION_MODEL`，三项为空时两页均用 `mobilefacenet`。 |

修改后运行 `docker compose up -d --no-build --wait --wait-timeout 120 app`。回到公开默认配置时，恢复 YuNet 和两个默认裁剪开关，再把三项表情模型变量清空。摄像头页可用 `/camera?smoothing=baseline` 对照旧平滑规则。

需运行 ENet 或 DeepFace Emotion 的历史配置时，先核对模型的适用条款。Compose 应用网络为内部网络，私有验收需通过 Compose 覆盖文件为应用挂载已准备好的权重目录到 `/home/deepface/.deepface/weights`。绑定整个目录时，保留同目录的两个默认权重。公开构建始终使用默认模型。 [权重及文件名](../THIRD_PARTY_NOTICES.md)

更新时使用新的镜像标签，旧标签经测试后可用于回退。回退时把 `DEEPFACE_RELEASE` 改回已构建的标签并重新创建服务。迁移旧部署时，可用 `docker compose --project-name deepface-web` 沿用原有 Caddy 数据卷。
