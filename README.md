<div align="center">

# SAM-ERASY-TW for ENVI

**Multispectral Field Destriping Plugin for ENVI 5+**

[![ENVI](https://img.shields.io/badge/ENVI-5.6%2B-0078D4?style=flat-square)](https://www.nv5geospatialsoftware.com/Products/ENVI)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-2EA44F?style=flat-square)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

</div>

**SAM-ERASY-TW** is an **ENVI 5+** extension (with standalone CLI support) for removing brightness stripes from multispectral agricultural imagery. It uses three selected bands to detect roads, separates field parcels, estimates stripe geometry from a reference band, and exports a corrected multiband GeoTIFF.

## Overview

```mermaid
flowchart LR
    A["Input Multiband Raster (>=3 bands)"] --> B["Road Detection"]
    B --> C["Field Segmentation"]
    C --> D["Stripe Removal"]
    D --> E["Corrected GeoTIFF & Previews"]
```

- **Band-Count Independent**: Works with any ENVI-readable or GeoTIFF raster with 3 or more bands (e.g., 3-band RGB, 5-band UAV multispectral, 24-band mosaics). Alpha bands are automatically skipped during correction.
- **Full-Resolution GeoTIFF Output**: Writes `repaired_all_bands.tif` at the original resolution while preserving spatial reference, metadata tags, and band descriptions.
- **ENVI GUI + Standalone CLI**: Includes a native ENVI 5+ Toolbox dialog with live progress tracking and automatic result loading, plus a Python CLI for batch or headless GPU processing.

## Prerequisites

- **OS**: Windows (ENVI plugin); standalone Python CLI also works on Linux/macOS.
- **ENVI**: ENVI 5.6 or later (ENVI 5+ API).
- **Python**: Python **3.10** (Conda or venv recommended).
- **Hardware**: NVIDIA GPU with CUDA is strongly recommended for faster inference; CPU execution is supported automatically if CUDA is unavailable.

## Installation (Windows + ENVI)

### Step 1: Set Up the Python 3.10 Environment

Create and activate a Python 3.10 environment, then install the dependencies from the repository root:

```bash
conda create -n sam_erasy_tw python=3.10 -y
conda activate sam_erasy_tw
python -m pip install -r requirements.txt
```

> **Note on CUDA & `rtree`**:
> - For GPU acceleration, install the CUDA-enabled PyTorch wheel matching your NVIDIA driver.
> - Road topology extraction requires `rtree`. If it is missing in your environment, install it via `pip install rtree` (or `conda install -c conda-forge rtree`).

Print and save the exact path to your Python executable — you will enter this in the first field of the ENVI plugin:

```bash
python -c "import sys; print(sys.executable)"
```

### Step 2: Locate Your ENVI Extensions Directory

1. Open **ENVI** and go to `File → Preferences → Directories`.
2. Check the path shown in **`Extensions Directory*`** (for example, `C:\Users\<username>\.idl\envi\extensions5_6`).
3. Open that folder in Windows File Explorer.

![Locate ENVI Extensions Directory](docs/install-en.png)

> Local paths in the screenshot are masked for privacy. Use the actual path shown in your own ENVI installation.

### Step 3: Copy Plugin Files and Model Weights

Copy **`envi_sam_erasy_tw.sav`** and the entire **`SAM-ERASY-TW_Runtime/`** folder directly into your ENVI `Extensions Directory*` so they sit side by side:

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
    │       ├── farm_best.ckpt          # Fine-tuned SAM-Road weights
    │       └── sam_vit_b_01ec64.pth    # SAM ViT-B backbone weights
    ├── 02_SEG/
    └── 03_ERASE_TW/
```

> **Model Weights**: The Release installation ZIP bundles both `farm_best.ckpt` and `sam_vit_b_01ec64.pth`. If you cloned the Git source tree, download both weight files separately and place them inside `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/`.

### Step 4: Launch in ENVI

Restart ENVI. In the **Toolbox**, search for **`SAM-ERASY-TW`** and double-click the tool under **Extensions**.

## Usage

### Method 1: ENVI Plugin GUI (Recommended)

![SAM-ERASY-TW ENVI GUI](docs/run-en.png)

Fill in the fields in the **`SAM-ERASY-TW for ENVI 5+`** window and click **Run**:

| Field | Default | Description & Selection Tips |
| :--- | :--- | :--- |
| **Python.exe** | `%CONDA_PREFIX%\python.exe` (if set) | Path to the Python 3.10 executable printed in Step 1. Use **Browse...** to select it. |
| **Input raster** | — | Any multiband raster opened/supported in ENVI with `>= 3` bands (must be a local file on disk). |
| **Output folder** | — | Directory where the corrected GeoTIFF, preview images, and statistics will be saved. |
| **Road RGB bands (1-based)** | `3, 2, 1` | Three distinct 1-based band indices `[R, G, B]` used for road detection. Choose a true-color or false-color combination where field roads clearly contrast with crops. Do not select an alpha band. |
| **Stripe reference band (1-based)** | `1` | Single 1-based band index used to estimate stripe direction and spacing. Pick a band where stripes are visually prominent. Do not select an alpha band. |

#### Band Selection Examples

- **Standard 3-band RGB**: `1, 2, 3` (if stored as R, G, B) or `3, 2, 1` (if stored as B, G, R); Stripe band: whichever band shows the strongest stripes.
- **5-band Multispectral (e.g., B, G, R, RedEdge, NIR)**: Road RGB `3, 2, 1` (true color) or `5, 4, 3` (false color); Stripe band: `1` (or the band with clearest striping).
- **24-band Multispectral Mosaic**: Road RGB `16, 8, 3`; Stripe band: `16` (or `1`).

During execution, ENVI exports a temporary `envi_pipeline_input.tif` into the output folder (automatically deleted when finished) and updates the progress bar. When complete, **`repaired_all_bands.tif`** automatically opens in the current ENVI view.

### Method 2: Standalone Command Line (CLI / Batch Processing)

You can run the same pipeline directly from a terminal without opening ENVI:

```bash
python SAM-ERASY-TW_Runtime/envi_pipeline.py \
  --input path/to/input_raster.tif \
  --out path/to/output_dir \
  --checkpoint SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/farm_best.ckpt \
  --road-bands 3 2 1 \
  --stripe-band 1
```

| CLI Argument | Required | Description |
| :--- | :--- | :--- |
| `--input` | Yes | Path to input raster (GeoTIFF or ENVI raster data file supported by `rasterio`). |
| `--out` | Yes | Output directory (created automatically if it does not exist). |
| `--checkpoint` | Yes | Path to `farm_best.ckpt`. |
| `--road-bands R G B` | Yes | Three distinct 1-based band indices for road detection. |
| `--stripe-band N` | Yes | 1-based band index used as the stripe reference band. |
| `--progress-file` | No | Optional status file path (format: `percent\|STATE\|message`). |
| `--log-file` | No | Redirect stdout/stderr and tracebacks to a log file. |
| `--delete-input-on-exit` | No | Delete the input file after processing finishes (used by the ENVI launcher for temp files). |

## Output Files

After a run finishes, the selected output folder contains:

```text
<output_folder>/
├── repaired_all_bands.tif          # Main output: corrected multiband GeoTIFF
├── 03_all_bands_before_after.png   # Side-by-side before/after comparison for all bands
├── stats.json                      # Run metadata and summary statistics
├── 01_road_prediction/             # Road detection previews and probability maps
└── 02_parcels/                     # Field parcel masks and segmentation previews
```

## Troubleshooting

- **Where are the logs?** Check `SAM-ERASY-TW_Runtime/envi_pipeline.log` (full Python output and error tracebacks) and `SAM-ERASY-TW_Runtime/envi_pipeline_progress.txt`.
- **`Missing farm_best.ckpt` or `sam_vit_b_01ec64.pth`**: Verify both weight files are inside `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/` with exact filenames.
- **`rtree is required for topology`**: Install `rtree` inside the Python 3.10 environment selected in `Python.exe` (`pip install rtree` or `conda install -c conda-forge rtree`).
- **Band validation errors**: Ensure the input raster has at least 3 bands, all 3 Road RGB indices are distinct integers within `1..N`, and neither Road RGB nor Stripe reference points to an alpha band.
- **Running slowly on CPU**: Confirm `Device: cuda` appears at the top of `envi_pipeline.log`. If it shows `Device: cpu`, install a CUDA-enabled PyTorch build matching your GPU driver.
- **Suboptimal road detection or stripe removal**: Check `01_road_prediction/panel.png` and `02_parcels/blocks.png`. Try a 3-band combination with stronger road-to-crop contrast, or choose a different `Stripe reference band` where stripes are clearest.

## Repository Structure

```text
SAM-ERASY-TW/
├── src/
│   └── ENVI_SAM_ERASY_TW.pro       # ENVI/IDL extension registration & GUI launcher
├── envi_sam_erasy_tw.sav           # Pre-compiled ENVI 5+ extension binary
├── SAM-ERASY-TW_Runtime/           # Python processing runtime
├── docs/                           # ENVI installation & GUI screenshots
├── requirements.txt                # Python dependencies
├── README.md                       # English documentation
├── README.zh-CN.md                 # Simplified Chinese documentation
└── LICENSE                         # MIT License
```

## License & Acknowledgments

- Project code is released under the [MIT License](LICENSE).
- Bundled [SAM-Road](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/LICENSE) and **Segment Anything (SAM)** components retain their respective original licenses.
- Model weights (`farm_best.ckpt`, `sam_vit_b_01ec64.pth`) are distributed separately from the Git source tree.
