# Web 测试夹具

这些图片可用来测试单人、多人以及无脸时的 API、页面与画框。标注框是针对固定图片做的几何参考。

| 文件 | 预期检测数 | 来源 |
| --- | --- | --- |
| `single.png` | 1 | 为本项目生成的虚构成人正脸，使用 OpenAI 图像生成工具 |
| `pair.png` | 2 | 为本项目生成的两位虚构成人正脸，使用 OpenAI 图像生成工具 |
| `blank.png` | 0 | 代码生成的 400 × 300 纯灰背景 |

摄像头回归短片可由 `python -m benchmarks.emotion.make_camera_regression --output-dir benchmarks/results/emotion/public-camera` 生成。正式正确率评测使用带人工标签的目标场景数据。
