<div align="center">

# SAM-ERASY-TW for ENVI

**基于 SAM-Road 的 ENVI 5+ 多光谱农田分块自适应去条带插件**

[![ENVI](https://img.shields.io/badge/ENVI-5.6%2B-0078D4?style=flat-square)](https://www.nv5geospatialsoftware.com/Products/ENVI)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)](LICENSE)

[English](README.md) · **简体中文**

</div>

**SAM-ERASY-TW** 是一款面向 **ENVI 5+** 的多光谱/高光谱农田影像去条带插件（同时支持脱离 ENVI 的命令行批处理）。与直接对整幅影像做全局列校正不同，本工具先利用微调后的 **SAM-Road** 模型识别田间道路，以道路为“墙”将农田切分为独立地块与路段，再对每个地块和路段分别估计二维/一维乘性增益场来消除航带明暗条纹，在保留原始全分辨率、空间参考与各地块辐射中值的同时，避免道路与不同作物地块之间互相干扰。

## 核心特性

- **波段数无关**：支持任意波段数 `>= 3` 的多光谱或高光谱影像（如 3 波段 RGB、5 波段无人机多光谱、24 波段拼接影像等），自动识别并跳过 Alpha 通道。
- **分田/分路独立去条带**：将田块与道路分离后逐区自适应校正，避免高亮度道路像素拉偏农田增益估计，也避免相邻不同地物地块互相串扰。
- **自动估计条带倾角与周期**：基于用户指定的参考波段，通过列剖面自相关估计条带周期，并在 `-8° ~ +8°` 范围内进行由粗到精（步长 `0.05°` + 抛物线峰值拟合）的航带倾角估计。
- **预览估计 + 全分辨率分块写出**：在最长边 `1400 px` 的预览网格上完成道路推理、地块分割与增益场估计，随后将截断至 `[0.55, 1.8]` 的增益比例场双线性映射回原始分辨率，按 `1024×1024` 分块写出 `float32` Deflate 压缩 GeoTIFF（支持 BigTIFF，保留投影、元数据与波段描述）。
- **ENVI 图形界面 + CLI 双模式**：内置 ENVI 5+ 工具箱界面（实时进度条 + 完成后自动加载结果），同时提供独立 Python CLI 便于服务器或批量自动化处理。

## 处理流程

```mermaid
flowchart LR
    A["输入多波段影像 (>=3 波段)"] --> B["1. 道路提取 (SAM-Road ViT-B)"]
    B --> C["2. 道路成墙与田块切分"]
    A --> D["条带倾角与周期估计"]
    C --> E["3. 分田/分路 2D/1D 自适应去条带"]
    D --> E
    E --> F["全分辨率 repaired_all_bands.tif + 质检对比图 + stats.json"]
```

1. **预处理与边缘填充剔除**：自动检测影像四边重复填充值（Edge Fill）及无效/负值/非有限像元，在推理与增益估计阶段将其排除。
2. **步骤 1 — 道路提取（`01_SAM_ROAD`）**：取用户指定的 3 个波段做 `2%–98%` 拉伸合成预览图，使用微调权重（`farm_best.ckpt` + `sam_vit_b_01ec64.pth`）按 `512×512` 滑窗（步长 `256`）推理道路与交叉口概率图及拓扑路网（有 NVIDIA GPU 自动启用 CUDA，否则自动回退 CPU）。
3. **步骤 2 — 田块切分（`02_SEG`）**：采用双阈值滞后传播（`thr=70`、`thr_low=40`）、小连通域过滤（`min_core=80`）、闭运算（`3` 次）、窄缝填洞（半径 `4`）与膨胀（`2` 次）生成道路墙掩膜；对其余农田区域做 4 连通切块，并对占比超过 `38%` 的超大粘连块采用迭代形态学腐蚀进一步拆分。
4. **步骤 3 — 分区自适应去条带（`03_ERASE_TW`）**：在参考波段上估计条带周期与航带倾角；在临时摆正网格上对每个田块（`>= 80 px`）和路段（`>= 40 px`）独立估计增益——大区域采用迭代二维分块增益场 `g(x, y)`，窄区域自动回退至一维列增益 `g(x)`——并将各区域校正后的中值锁回原始中值；最后旋回原网格并上采样应用到全分辨率所有波段。

## 环境要求

- **操作系统**：Windows（ENVI 插件）；独立 Python CLI 亦可运行于 Linux / macOS。
- **ENVI 版本**：ENVI 5.6 及以上（ENVI 5+ API）。
- **Python 版本**：Python **3.10**（推荐使用 Conda 或虚拟环境）。
- **硬件建议**：推荐配备支持 CUDA 的 NVIDIA 显卡以显著加快 SAM-Road 推理速度；无 GPU 时自动使用 CPU 运行。

## 安装指南（Windows + ENVI）

### 第一步：配置 Python 3.10 环境

创建并激活 Python 3.10 环境，在项目根目录安装依赖：

```bash
conda create -n sam_erasy_tw python=3.10 -y
conda activate sam_erasy_tw
python -m pip install -r requirements.txt
```

> **关于 CUDA 与 `rtree` 的补充说明**：
> - 如需 GPU 加速，请按本机显卡驱动安装对应 CUDA 版本的 PyTorch。
> - 道路拓扑提取模块依赖 `rtree`。若运行报错缺少 `rtree`，请在该环境中执行 `pip install rtree`（或 `conda install -c conda-forge rtree`）。

打印并记下当前环境的 `python.exe` 完整路径（后续需填入 ENVI 插件第一栏）：

```bash
python -c "import sys; print(sys.executable)"
```

### 第二步：查看 ENVI 扩展目录

1. 打开 **ENVI**，依次点击 `File → Preferences → Directories`。
2. 查看 **`Extensions Directory*`** 一行对应的路径（例如 `C:\Users\<用户名>\.idl\envi\extensions5_6`）。
3. 在文件资源管理器中打开该目录。

![查看 ENVI 扩展目录](docs/install-zh.png)

> 请以你本机 ENVI 中实际显示的 `Extensions Directory*` 路径为准。

### 第三步：部署插件文件与模型权重

将 **`envi_sam_erasy_tw.sav`** 与整个 **`SAM-ERASY-TW_Runtime/`** 文件夹**同级**复制到上述 `Extensions Directory*` 目录中：

```text
<ENVI Extensions Directory>/
├── envi_sam_erasy_tw.sav
└── SAM-ERASY-TW_Runtime/
    ├── envi_pipeline.py
    ├── sam_erasy_tw_backend.py
    ├── paths.py
    ├── 01_SAM_ROAD/
    │   ├── infer_sam_road.py
    │   ├── sam_road/
    │   └── weights/
    │       ├── farm_best.ckpt          # 微调后的 SAM-Road 权重
    │       └── sam_vit_b_01ec64.pth    # SAM ViT-B 基础权重
    ├── 02_SEG/
    └── 03_ERASE_TW/
```

> **模型权重说明**：Release 安装包 ZIP 已内置 `farm_best.ckpt` 和 `sam_vit_b_01ec64.pth`。如果通过 Git 克隆源码，需另行获取这两个权重文件并放入 `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/` 目录。

### 第四步：重启 ENVI 并打开插件

重启 ENVI，在右侧 **Toolbox** 搜索栏输入 **`SAM-ERASY-TW`**，双击 **Extensions** 下的同名工具即可启动。

## 使用方法

### 方式一：ENVI 图形界面（推荐）

![SAM-ERASY-TW ENVI 运行界面](docs/run-zh.png)

在 **`SAM-ERASY-TW for ENVI 5+`** 窗口中填写以下参数后点击 **Run**：

| 参数项 | 默认值 | 说明与选波段建议 |
| :--- | :--- | :--- |
| **Python.exe** | 若设置了 `CONDA_PREFIX` 则自动填充 `%CONDA_PREFIX%\python.exe` | 第一步查到的 Python 3.10 可执行文件路径，可点击 **Browse** 选择。 |
| **Input raster** | — | 在 ENVI 中选择任意波段数 `>= 3` 的本地栅格影像。 |
| **Output folder** | — | 结果输出文件夹路径（自动存放校正影像、对比图和统计 JSON）。 |
| **Road RGB bands (1-based)** | `3, 2, 1` | 3 个互不相同的波段序号（从 1 开始，对应 R/G/B），用于道路识别。优先选择**道路与农田对比度最清晰**的真彩色或假彩色波段组合；不要选择 Alpha 波段。 |
| **Stripe reference band (1-based)** | `1` | 单个波段序号（从 1 开始），用于估计条带倾角与周期。优先选择**明暗条纹最明显**的波段；估计出的倾角与周期会共享应用于全部波段；不要选择 Alpha 波段。 |

#### 常见影像选波段参考

- **3 波段 RGB 影像**：按实际波段顺序填 `1, 2, 3`（RGB）或 `3, 2, 1`（BGR）；条带参考波段选条纹最清晰的一个波段。
- **5 波段无人机多光谱（如 B, G, R, RedEdge, NIR）**：道路波段可用 `3, 2, 1`（真彩色）或 `5, 4, 3`（假彩色）；条带参考波段常用 `1`（或条纹最明显的波段）。
- **24 波段拼接影像**：道路波段推荐 `16, 8, 3`；条带参考波段推荐 `16` 或 `1`。

点击 **Run** 后，ENVI 会在输出目录生成临时文件 `envi_pipeline_input.tif` 供后端读取（运行结束自动删除），界面进度条每 `0.5s` 刷新一次。处理完成后，校正结果 **`repaired_all_bands.tif`** 会自动加载到当前 ENVI 视图中。

### 方式二：命令行独立运行（适合批量处理 / 无界面服务器）

无需打开 ENVI，直接通过 Python 调用 `envi_pipeline.py` 即可处理任意多波段栅格：

```bash
python SAM-ERASY-TW_Runtime/envi_pipeline.py \
  --input path/to/input_raster.tif \
  --out path/to/output_dir \
  --checkpoint SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/farm_best.ckpt \
  --road-bands 3 2 1 \
  --stripe-band 1
```

| 命令行参数 | 是否必填 | 说明 |
| :--- | :--- | :--- |
| `--input` | 是 | 输入栅格路径（GeoTIFF 或 `rasterio` 支持的 ENVI 栅格文件）。 |
| `--out` | 是 | 输出目录路径（不存在时自动创建）。 |
| `--checkpoint` | 是 | 微调权重 `farm_best.ckpt` 的路径。 |
| `--road-bands R G B` | 是 | 3 个互不相同的 1-based 波段序号，用于道路识别。 |
| `--stripe-band N` | 是 | 1-based 波段序号，用于估计条带倾角和周期。 |
| `--progress-file` | 否 | 可选进度状态文件路径（格式 `percent\|STATE\|message`）。 |
| `--log-file` | 否 | 将标准输出、错误日志与异常堆栈重定向到指定文件。 |
| `--delete-input-on-exit` | 否 | 处理结束后自动删除输入文件（ENVI 启动器用于清理临时导出文件）。 |

## 输出文件说明

运行完成后，输出目录中会生成以下文件与子目录：

```text
<output_folder>/
├── repaired_all_bands.tif          # 主结果：全分辨率去条带 GeoTIFF（float32，Deflate 压缩）
├── 03_all_bands_before_after.png   # 全部波段校正前后对比总览图（附估计倾角与周期）
├── stats.json                      # 运行元信息、条带倾角/周期、路网与分区统计、耗时
├── 01_road_prediction/
│   ├── rgb.png                     # 用于道路推理的 3 波段拉伸预览图
│   ├── road_prob.png               # 道路概率图
│   ├── itsc_prob.png               # 交叉口概率图
│   ├── overlay.png                 # 道路概率与路网拓扑叠加图
│   └── panel.png                   # 三联预览图（RGB | 道路概率 | 叠加图）
└── 02_parcels/
    ├── core.png / walls.png        # 道路核心掩膜与膨胀后的道路墙掩膜
    ├── overlay_prob.png            # 道路概率叠加预览
    ├── overlay_walls.png           # 农田（绿）与道路墙（紫）分割图
    ├── overlay_parcels.png         # 彩色标注的独立田块切分结果
    ├── blocks.png                  # 三联分区总览图
    ├── parcels.npy / walls.npy     # 预览网格上的地块编号与道路掩膜数组
    └── stats.json                  # 分区阈值参数与地块数量统计
```

## 常见问题排查

- **处理失败如何查看报错？** 请查看 `SAM-ERASY-TW_Runtime/envi_pipeline.log`（完整运行日志与 Python 报错堆栈）以及 `envi_pipeline_progress.txt`。
- **提示找不到权重文件**：确认 `farm_best.ckpt` 和 `sam_vit_b_01ec64.pth` 均已放在 `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/` 下且文件名完全一致。
- **提示 `rtree is required for topology`**：在插件所选的 Python 3.10 环境中执行 `pip install rtree` 或 `conda install -c conda-forge rtree`。
- **提示波段参数无效**：检查输入影像波段数是否 `>= 3`，道路 3 波段是否互不相同且在 `1..总波段数` 范围内，且未选中 Alpha 波段。
- **运行速度较慢**：打开 `envi_pipeline.log` 查看开头是否为 `Device: cuda`。若显示 `Device: cpu`，说明当前环境安装的是 CPU 版 PyTorch，建议更换为匹配本机驱动的 CUDA 版 PyTorch。
- **田块切分不够准确或仍有残余条纹**：建议先查看 `01_road_prediction/panel.png` 和 `02_parcels/blocks.png`。若 `rgb.png` 中道路不清晰，可更换对比度更高的 3 波段组合；若条带方向未对齐，可查看 `stats.json` 中的 `stripe_angle_degrees_from_band`，并改选条纹最清晰的波段作为 `Stripe reference band`。

## 仓库结构

```text
SAM-ERASY-TW/
├── src/
│   └── ENVI_SAM_ERASY_TW.pro       # ENVI/IDL 插件注册与 GUI 启动器源码
├── envi_sam_erasy_tw.sav           # 编译后的 ENVI 5+ 扩展文件
├── SAM-ERASY-TW_Runtime/           # Python 三阶段核心处理代码
├── docs/                           # ENVI 安装与运行界面截图
├── requirements.txt                # Python 依赖清单
├── README.md                       # 英文说明文档
├── README.zh-CN.md                 # 简体中文说明文档
└── LICENSE                         # MIT 许可证
```

## 开源许可与致谢

- 本项目源码（`src/` 与 `SAM-ERASY-TW_Runtime/` 中的封装及去条带模块）基于 [MIT 许可证](LICENSE) 开源。
- 随附的 [SAM-Road](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/LICENSE) 与 **Segment Anything (SAM)** 组件保留各自原始开源许可证。
- 模型权重文件（`farm_best.ckpt`、`sam_vit_b_01ec64.pth`）独立于 Git 源码树分发。