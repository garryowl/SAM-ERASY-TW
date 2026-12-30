# SAM-ERASY-TW for ENVI

**English** · [简体中文](README.zh-CN.md)

Remove stripes from multispectral field imagery in ENVI. The plugin detects roads from three selected bands, uses them to separate field parcels, then estimates stripe direction and spacing from one reference band. The main output is a corrected multiband GeoTIFF.

## Install on Windows

1. Use a Python 3.10 environment. From its activated terminal, run `python -m pip install -r requirements.txt` in the extracted project folder. Keep the location printed by `python -c "import sys; print(sys.executable)"` for the first field in the plugin.
2. Open **File → Preferences → Directories** in ENVI. Read the value on the **Extensions Directory*** row. Open that folder in File Explorer. The screenshot masks all local paths. Use the value shown in your own ENVI installation.
3. Copy **envi_sam_erasy_tw.sav** and the entire **SAM-ERASY-TW_Runtime** folder directly into that directory. Keep them side by side. Put **farm_best.ckpt** and **sam_vit_b_01ec64.pth** in `SAM-ERASY-TW_Runtime/01_SAM_ROAD/weights/`. The installation ZIP includes both weights. A Git source checkout requires adding them separately.
4. Restart ENVI. In the Toolbox, search for **SAM-ERASY-TW** and double-click the tool under **Extensions**.

![Where to find your ENVI extensions directory](docs/install-en.png)

## Process an image

![Numbered guide to the plugin controls](docs/run-en.png)

The corrected image, **repaired_all_bands.tif**, opens in ENVI when processing finishes. The output folder also contains comparison images and **stats.json**. If processing fails, see **envi_pipeline.log** inside the runtime folder.

## Source and licenses

The IDL launcher source is in `src/`. The Python processing code is in `SAM-ERASY-TW_Runtime/`. The project code uses the [MIT license](LICENSE). Bundled [SAM-Road](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/LICENSE) and [Segment Anything](SAM-ERASY-TW_Runtime/01_SAM_ROAD/sam_road/segment_anything/LICENSE) retain their own licenses. Model weights are distributed separately from the Git source tree.
