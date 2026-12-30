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

| 步骤 | 界面字段 | 填写方法 |
|---|---|---|
| 1 | Python.exe | 点击 Browse，选择安装依赖时记下的 python.exe。 |
| 2 | Input raster | 选择至少有三个波段的本地多光谱栅格。ENVI 会先把选中的影像导出为临时 TIFF。 |
| 3 | Output folder | 选择可写的输出文件夹。不同影像建议分别建文件夹，避免同名结果覆盖。 |
| 4 | Road RGB bands | 从左到右填写用于道路识别的红、绿、蓝波段号。按影像元数据核对波段顺序。默认 **3、2、1**，编号从 1 开始，三个编号必须不同。 |
| 5 | Stripe reference band | 填写条带清晰的波段号，默认 **1**。插件用该波段估计方向和周期，再对各波段进行校正。 |
| 6 | Run | 点击 **Run** 并查看状态栏。首次显示进度前，导出临时 TIFF 可能需要一些时间。 |

完成后，ENVI 会打开 **repaired_all_bands.tif**。输出目录还包含校正前后对比图和 **stats.json**。若处理失败，可查看运行时目录中的 **envi_pipeline.log**。

## 源码与许可

IDL 界面源码位于 `src/`，Python 处理代码位于 `SAM-ERASY-TW_Runtime/`。项目代码采用 [MIT 许可证](LICENSE)。随附的 [SAM-Road](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/LICENSE) 和 [Segment Anything](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/segment_anything/LICENSE) 分别保留其许可证。模型权重随安装包提供。
