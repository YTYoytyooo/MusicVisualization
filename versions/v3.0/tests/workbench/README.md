# V3 工作台离线回归

在仓库根目录运行以下命令。若使用其他已配好的 Python 环境，可以把 `$py` 指向对应解释器。

```powershell
$py = ".\data\training\next_va\env\Scripts\python.exe"
& $py versions/v3.0/tests/workbench/run_checks.py
```

默认检查只需要程序、测试和本地依赖。测试临时生成短音频、带缺口的时间轴和测试用模型清单。它会实际编码和解码短视频，但不会加载权重、执行推理、训练或读取用户作品。临时目录在 `data/v3.0/test-workbench/` 下。请使用可写的工作副本。

本机验证环境为 Windows、Python 3.13、NumPy 2.4.4、OpenCV 4.13、Pillow 12.2、SoundFile 0.13.1、librosa 0.11、SciPy 1.17、Node.js 24 及带 libx264 和 AAC 的 FFmpeg 8.1。若 FFmpeg 没有放在应用已有的搜索路径中，可用 `$env:STUDIO_FFMPEG` 指定本机可执行文件。入口不会联网安装依赖，找不到 FFmpeg 时直接报错。

脚本按顺序核验前端语法、Python 和 JavaScript 的运动及视觉采样一致性、独立的 `check_*.cjs` 与 `test_*.py`。任一步失败都会返回非零退出码。独立检查覆盖原生时钟、掩码、编辑与历史、草稿、队列、渲染及坏文件拒绝。自动检查无法判断听感或模型预测质量。

## 可选的真实浏览器回归

需要本机 Node.js 可加载的 `playwright` 包和已有的 Chromium 或 Chrome。用 `--chrome` 指定可执行文件，省略时使用 Playwright 已安装的 Chromium。以下命令不会下载安装浏览器。

```powershell
& $py versions/v3.0/tests/workbench/browser_smoke.py --chrome "C:\Program Files\Google\Chrome\Application\chrome.exe" --screenshots
```

脚本在随机本机端口启动隔离服务，使用 12 秒静音和带有单维缺口的测试曲线。测试覆盖 320 像素窄屏原曲加载失败和就地重试、同源双标签编辑冲突、写入成功但读取暂时失败、重试读取、390 像素窄屏找回旧草稿，以及 8.2 至 8.3 秒的 30 FPS 输出帧数预估。测试结束后直接核对磁盘上的修订内容、父版本与原文件哈希。整个过程关闭素材发现和任务队列，不执行视频生成。可选的截图保存在新建的 `data/v3.0/test-workbench/screenshots-*` 目录。

## 带本机历史证据的额外核验

```powershell
& $py versions/v3.0/tests/workbench/run_checks.py --with-local-evidence
```

此模式额外读取两份历史作品和已校验的运动、视觉缓存，使用 2026 年 10 月 24 日保存的参照文件执行 `check_axis_extents`、`check_acoustic_draw_cache` 和 `check_visual_draw_cache`。这些输入保留在本地，不在 Git 中分发。缺少参照文件或缓存身份不符时核验失败。请勿用当前代码生成的副本替代历史参照。
