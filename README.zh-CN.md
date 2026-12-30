# ENVI 多光谱影像去条带插件 SAM-ERASY-TW

[English](README.md) · **简体中文**

插件用三个波段识别道路，以道路为边界划分田块，再从一个参考波段估计条带方向和周期，输出校正后的多波段 GeoTIFF。

## 在 Windows 上安装

1. 准备 Python 3.10 环境。激活环境后，在解压的项目目录运行 `python -m pip install -r requirements.txt` 安装依赖。运行 `python -c "import sys; print(sys.executable)"`，记下显示的解释器路径，运行插件时第一栏要用到。
2. 在 ENVI 中打开 **File → Preferences → Directories**。找到 **Extensions Directory***，在文件资源管理器中打开右侧显示的文件夹。下图已遮挡所有本机路径，请以自己 ENVI 界面显示的位置为准。
3. 将 **envi_sam_erasy_tw.sav** 和整个 **SAM-ERASY-TW_Runtime** 文件夹直接复制到这个目录，两者放在同一级。安装 ZIP 已含两个模型权重。如果使用 Git 源码，请将 **farm_best.ckpt** 和 **sam_vit_b_01ec64.pth** 放入 `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/`。
4. 完全退出并重新打开 ENVI。在 Toolbox 中搜索 **SAM-ERASY-TW**，双击 **Extensions** 下的同名工具。

![在 ENVI 首选项中查找个人扩展目录](docs/install-zh.png)

## 处理一幅影像

![运行窗口各项填写说明](docs/run-zh.png)

完成后，ENVI 会打开 **repaired_all_bands.tif**。输出目录还包含校正前后对比图和 **stats.json**。若处理失败，可查看运行时目录中的 **envi_pipeline.log**。

## 源码与许可

IDL 界面源码位于 `src/`，Python 处理代码位于 `SAM-ERASY-TW_Runtime/`。项目代码采用 [MIT 许可证](LICENSE)。随附的 [SAM-Road](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/LICENSE) 和 [Segment Anything](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/segment_anything/LICENSE) 分别保留其许可证。模型权重随安装包提供。
