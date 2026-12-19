# V3 工作台离线回归

在仓库根目录运行以下命令。若使用其他已配好的 Python 环境，可以把 `$py` 指向对应解释器。

```powershell
$py = ".\data\training\next_va\env\Scripts\python.exe"
& $py versions/v3.0/tests/workbench/run_checks.py
```

默认检查只需要程序、测试和本地依赖。测试临时生成短音频、带缺口的时间轴和测试用模型清单。它会实际编码和解码短视频，但不会加载权重、执行推理、训练或读取用户作品。临时目录在 `data/v3.0/test-workbench/` 下。请使用可写的工作副本。

本机验证环境为 Windows、Python 3.13、NumPy 2.4.4、OpenCV 4.13、Pillow 12.2、SoundFile 0.13.1、librosa 0.11、SciPy 1.17、Node.js 24 及带 libx264 和 AAC 的 FFmpeg 8.1。若 FFmpeg 没有放在应用已有的搜索路径中，可用 `$env:STUDIO_FFMPEG` 指定本机可执行文件。入口不会联网安装依赖，找不到 FFmpeg 时直接报错。

脚本按顺序核验前端语法、Python 和 JavaScript 的运动及视觉采样一致性、独立的 `check_*.cjs` 与 `test_*.py`。任一步失败都会返回非零退出码。独立检查覆盖原生时钟、掩码、编辑与历史、草稿、队列、渲染及坏文件拒绝。自动检查无法判断听感或模型预测质量。

## 带本机历史证据的额外核验

```powershell
& $py versions/v3.0/tests/workbench/run_checks.py --with-local-evidence
```

此模式额外读取两份历史作品和已校验的运动、视觉缓存，使用 2026 年 10 月 24 日保存的参照文件执行 `check_axis_extents`、`check_acoustic_draw_cache` 和 `check_visual_draw_cache`。这些输入保留在本地，不在 Git 中分发。缺少参照文件或缓存身份不符时核验失败。请勿用当前代码生成的副本替代历史参照。
