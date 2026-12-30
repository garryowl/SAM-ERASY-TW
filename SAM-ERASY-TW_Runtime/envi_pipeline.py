"""ENVI launcher backend for the band-count-independent SAM-Road pipeline."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling

import sam_erasy_tw_backend as pipeline


def _write_progress(
    progress_file: Path | None, percent: int, state: str, message: str
) -> None:
    if progress_file is None:
        return
    safe_message = message.replace("|", "/").replace("\r", " ").replace("\n", " ")
    content = f"{percent}|{state}|{safe_message}\n".encode(
        "ascii", errors="backslashreplace"
    )
    temporary_path = progress_file.with_suffix(progress_file.suffix + ".tmp")
    temporary_path.write_bytes(content)
    temporary_path.replace(progress_file)


def _infer_edge_fill_values(src) -> np.ndarray | None:
    columns = np.linspace(0, src.width - 1, num=min(9, src.width), dtype=int)
    rows = np.linspace(0, src.height - 1, num=min(9, src.height), dtype=int)
    edge_pixels = (
        [(0, column) for column in columns]
        + [(src.height - 1, column) for column in columns]
        + [(row, 0) for row in rows]
        + [(row, src.width - 1) for row in rows]
    )
    values = np.stack(
        [
            src.read(window=((row, row + 1), (column, column + 1)))[:, 0, 0]
            for row, column in edge_pixels
        ]
    )
    if not np.isfinite(values).all():
        return None
    matches = np.all(np.isclose(values, values[0], rtol=0, atol=1e-6), axis=1)
    if matches.sum() < max(4, int(np.ceil(len(edge_pixels) * 0.5))):
        return None
    return values[0]


def _preview_background_mask(
    src, fill_values: np.ndarray | None, shape: tuple[int, int]
) -> np.ndarray:
    if fill_values is None:
        return np.zeros(shape, dtype=bool)
    preview = src.read(
        out_shape=(src.count, *shape),
        resampling=Resampling.nearest,
    )
    return np.all(
        np.isclose(preview, fill_values[:, None, None], rtol=0, atol=1e-6),
        axis=0,
    )


def _write_repaired_bands(
    src,
    output_path: Path,
    ratios_preview: np.ndarray,
    fill_values: np.ndarray | None,
    progress_callback=None,
) -> None:
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        count=src.count,
        dtype="float32",
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )
    preview_h, preview_w = ratios_preview.shape[1:]
    block_size = 1024
    windows = [
        rasterio.windows.Window(
            x0,
            y0,
            min(block_size, src.width - x0),
            min(block_size, src.height - y0),
        )
        for y0 in range(0, src.height, block_size)
        for x0 in range(0, src.width, block_size)
    ]
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.update_tags(**src.tags())
        for band_index, description in enumerate(src.descriptions, start=1):
            if description:
                dst.set_band_description(band_index, description)
        if len(src.colorinterp) == src.count:
            dst.colorinterp = src.colorinterp

        for window_index, window in enumerate(windows, start=1):
            data = src.read(window=window).astype(np.float32)
            masks = src.read_masks(window=window)
            background = np.zeros(data.shape[1:], dtype=bool)
            if fill_values is not None:
                background = np.all(
                    np.isclose(
                        data,
                        fill_values[:, None, None],
                        rtol=0,
                        atol=1e-6,
                    ),
                    axis=0,
                )
            valid_dataset = np.all(masks > 0, axis=0) & ~background

            xs = (
                (
                    np.arange(
                        int(window.col_off),
                        int(window.col_off + window.width),
                        dtype=np.float32,
                    )
                    + 0.5
                )
                * preview_w
                / src.width
                - 0.5
            )
            ys = (
                (
                    np.arange(
                        int(window.row_off),
                        int(window.row_off + window.height),
                        dtype=np.float32,
                    )
                    + 0.5
                )
                * preview_h
                / src.height
                - 0.5
            )
            map_x = np.tile(xs, (int(window.height), 1))
            map_y = np.tile(ys[:, None], (1, int(window.width)))
            for band_index in range(src.count):
                valid = (
                    (masks[band_index] > 0)
                    & np.isfinite(data[band_index])
                    & (data[band_index] >= 0)
                    & ~background
                )
                ratio = cv2.remap(
                    ratios_preview[band_index],
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                data[band_index, valid] *= ratio[valid]
            dst.write(data, window=window)
            dst.write_mask(valid_dataset.astype(np.uint8) * 255, window=window)
            if progress_callback is not None:
                progress_callback(
                    85 + int(12 * window_index / len(windows))
                )


def _validate_bands(
    count: int, road_bands: tuple[int, int, int], stripe_band: int
) -> None:
    if len(set(road_bands)) != 3 or any(
        band < 1 or band > count for band in road_bands
    ):
        raise ValueError(
            f"Road bands must be three distinct indexes from 1 to {count}, "
            f"got {road_bands}"
        )
    if stripe_band < 1 or stripe_band > count:
        raise ValueError(
            f"Stripe band must be between 1 and {count}, got {stripe_band}"
        )


def _run_road_inference(
    src,
    checkpoint: Path,
    out_dir: Path,
    device: torch.device,
    road_bands: tuple[int, int, int],
    background: np.ndarray,
) -> dict:
    preview = pipeline._read_preview(src, list(road_bands), pipeline.MAX_SIDE)
    masks = src.read_masks(
        list(road_bands),
        out_shape=(3, *preview.shape[1:]),
        resampling=Resampling.nearest,
    )
    valid = np.logical_and.reduce(
        [
            (masks[index] > 0)
            & np.isfinite(preview[index])
            & (preview[index] >= 0)
            for index in range(3)
        ]
    )
    valid &= ~background
    y0, y1, x0, x1 = pipeline._valid_bbox(valid)
    rgb_values = np.moveaxis(preview, 0, -1)
    rgb = pipeline.stretch(np.where(valid[..., None], rgb_values, 0), "p2-98")
    rgb_u8 = (np.clip(rgb[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
    valid_crop = valid[y0:y1, x0:x1]

    net, config = pipeline._build_model(device, checkpoint)
    itsc, road, nodes, edges = pipeline.infer_one(
        net, rgb_u8, valid_crop, config, device
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline._save_png(out_dir / "rgb.png", rgb_u8)
    pipeline._save_png(out_dir / "road_prob.png", road)
    pipeline._save_png(out_dir / "itsc_prob.png", itsc)
    overlay = pipeline.overlay_rgb(rgb_u8, road, nodes, edges)
    pipeline._save_png(out_dir / "overlay.png", overlay)
    panel = np.concatenate(
        [rgb_u8, np.repeat(road[..., None], 3, axis=2), overlay], axis=1
    )
    pipeline._save_png(out_dir / "panel.png", panel)

    del net
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "preview_shape": list(preview.shape[1:]),
        "crop_bounds": [y0, y1, x0, x1],
        "rgb_shape": list(rgb_u8.shape[:2]),
        "n_nodes": int(nodes.shape[0]),
        "n_edges": int(edges.shape[0]),
    }


def _estimate_stripe_band(
    src, stripe_band: int, background: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    preview = pipeline._read_preview(src, [stripe_band], pipeline.MAX_SIDE)[0]
    mask = src.read_masks(
        stripe_band,
        out_shape=preview.shape,
        resampling=Resampling.nearest,
    )
    valid = (mask > 0) & np.isfinite(preview) & (preview >= 0) & ~background
    count = valid.sum(axis=0)
    profile = np.full(preview.shape[1], np.nan, dtype=np.float64)
    for column in np.flatnonzero(count >= 25):
        profile[column] = np.median(preview[valid[:, column], column])
    good = (count >= 25) & np.isfinite(profile) & (profile > 1e-4)
    if good.any():
        columns = np.arange(preview.shape[1])
        filled = np.interp(columns, columns[good], profile[good])
        detrended = filled - pipeline.gaussian_smooth(
            filled, max(18.0, preview.shape[1] / 10.0)
        )
    else:
        detrended = np.full(preview.shape[1], np.nan)
    period = pipeline.autocorr_period(detrended, good)
    if not np.isfinite(period):
        period = preview.shape[1] / 10.0
    angle, _ = pipeline.estimate_stripe_angle(preview, valid, period)
    return angle, float(period), preview, valid


def run(
    input_path: Path,
    output_dir: Path,
    checkpoint: Path,
    road_bands: tuple[int, int, int],
    stripe_band: int,
    progress_file: Path | None = None,
) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input raster not found: {input_path}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Fine-tuned SAM-Road checkpoint not found: {checkpoint}")

    output_dir.mkdir(parents=True, exist_ok=True)
    road_dir = output_dir / "01_road_prediction"
    segment_dir = output_dir / "02_parcels"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    _write_progress(progress_file, 1, "RUNNING", "Opening input raster")
    print(f"Input: {input_path}", flush=True)
    print(f"Device: {device}", flush=True)

    with rasterio.open(input_path) as src:
        if src.count < 3:
            raise ValueError(
                f"At least three bands are required for road RGB; found {src.count}"
            )
        _validate_bands(src.count, road_bands, stripe_band)
        alpha_bands = {
            index
            for index, colorinterp in enumerate(src.colorinterp, start=1)
            if colorinterp.name == "alpha"
        }
        selected_bands = (*road_bands, stripe_band)
        if any(band in alpha_bands for band in selected_bands):
            raise ValueError(
                "The road RGB and stripe-reference bands cannot be alpha bands"
            )
        print(f"Image shape: {src.height}x{src.width}, bands={src.count}", flush=True)
        fill_values = _infer_edge_fill_values(src)
        first_preview = pipeline._read_preview(
            src, [road_bands[0]], pipeline.MAX_SIDE
        )
        preview_shape = first_preview.shape[1:]
        background = _preview_background_mask(src, fill_values, preview_shape)
        background_fraction = float(background.mean())
        if background_fraction:
            print(
                f"Excluded repeated edge fill pixels: {background_fraction:.1%}",
                flush=True,
            )

        print("Step 1/3: loading SAM-Road model and predicting roads.", flush=True)
        _write_progress(
            progress_file, 5, "RUNNING", "Loading model and detecting roads"
        )
        road_info = _run_road_inference(
            src, checkpoint, road_dir, device, road_bands, background
        )
        _write_progress(progress_file, 38, "RUNNING", "Road detection complete")
        print("Step 1 complete: road probability maps saved.", flush=True)

        print("Step 2/3: segmenting parcels using the road mask.", flush=True)
        _write_progress(progress_file, 40, "RUNNING", "Segmenting parcels")
        pipeline._run_segmentation(road_dir, segment_dir)
        _write_progress(
            progress_file, 51, "RUNNING", "Parcel segmentation complete"
        )
        print("Step 2 complete: parcels and road walls saved.", flush=True)
        preview_h, preview_w = road_info["preview_shape"]
        parcels, walls = pipeline._labels_on_original_grid(
            segment_dir,
            (preview_h, preview_w),
            tuple(road_info["crop_bounds"]),
            (preview_h, preview_w),
        )

        print(f"Estimating stripe geometry from band {stripe_band}.", flush=True)
        _write_progress(progress_file, 53, "RUNNING", "Estimating stripe direction")
        angle, period, stripe_preview, stripe_valid = _estimate_stripe_band(
            src, stripe_band, background
        )
        ratios_preview = np.ones(
            (src.count, preview_h, preview_w), dtype=np.float32
        )
        bands_before = []
        bands_after = []
        bands_valid = []
        region_info = []
        for band_index in range(1, src.count + 1):
            progress = 56 + int(28 * (band_index - 1) / src.count)
            _write_progress(
                progress_file,
                progress,
                "RUNNING",
                f"Estimating correction for band {band_index}/{src.count}",
            )
            print(
                f"Step 3/3: correcting band {band_index}/{src.count}.",
                flush=True,
            )
            if band_index == stripe_band:
                band = stripe_preview
                valid_band = stripe_valid
            else:
                band = pipeline._read_preview(
                    src, [band_index], pipeline.MAX_SIDE
                )[0]
                mask = src.read_masks(
                    band_index,
                    out_shape=band.shape,
                    resampling=Resampling.nearest,
                )
                valid_band = (mask > 0) & np.isfinite(band) & (band >= 0)
                valid_band &= ~background

            if band_index in alpha_bands:
                ratio = np.ones_like(band, dtype=np.float32)
                ratios_preview[band_index - 1] = ratio
                bands_before.append(band)
                bands_after.append(band.copy())
                bands_valid.append(valid_band)
                region_info.append({"band": band_index, "skipped": "alpha band"})
                continue

            print(f"Estimating Band {band_index} gain field.", flush=True)
            region_valid = valid_band & ((parcels > 0) | walls)
            fixed, info = pipeline.correct_band_in_original_grid(
                band, region_valid, parcels, walls, angle, period
            )
            ratio = np.ones_like(band, dtype=np.float32)
            usable = valid_band & np.isfinite(fixed) & (np.abs(band) > 1e-8)
            ratio[usable] = np.clip(fixed[usable] / band[usable], 0.55, 1.8)
            ratio[~np.isfinite(ratio)] = 1.0
            ratios_preview[band_index - 1] = ratio
            bands_before.append(band)
            bands_after.append(fixed)
            bands_valid.append(valid_band)
            region_info.append({"band": band_index, **info})

        repaired_path = output_dir / "repaired_all_bands.tif"
        _write_progress(progress_file, 85, "RUNNING", "Writing corrected raster")
        _write_repaired_bands(
            src,
            repaired_path,
            ratios_preview,
            fill_values=fill_values,
            progress_callback=lambda value: _write_progress(
                progress_file,
                value,
                "RUNNING",
                "Writing corrected raster",
            ),
        )
        _write_progress(
            progress_file, 97, "RUNNING", "Saving comparison and statistics"
        )
        pipeline._save_all_bands_comparison(
            output_dir / "03_all_bands_before_after.png",
            bands_before,
            bands_after,
            bands_valid,
            angle,
            period,
            stripe_band,
        )
        stats = {
            "input": str(input_path),
            "checkpoint": str(checkpoint),
            "image_shape": [src.height, src.width],
            "gain_estimation_shape": [preview_h, preview_w],
            "input_bands_for_road_rgb": list(road_bands),
            "stripe_band": stripe_band,
            "stripe_angle_degrees_from_band": angle,
            "stripe_period_preview_pixels": period,
            "excluded_edge_fill_fraction": background_fraction,
            "road_prediction": road_info,
            "region_correction_per_band": region_info,
            "repaired_image": str(repaired_path),
            "elapsed_seconds": round(time.time() - started, 1),
        }

    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    print(f"All outputs saved to: {output_dir}", flush=True)
    _write_progress(progress_file, 100, "DONE", "Processing completed")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ENVI 5+ road extraction and destriping for multispectral rasters"
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="ENVI raster data file or header"
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Fine-tuned model weights"
    )
    parser.add_argument(
        "--road-bands",
        type=int,
        nargs=3,
        required=True,
        metavar=("RED", "GREEN", "BLUE"),
        help="Three distinct 1-based bands used as road-recognition RGB",
    )
    parser.add_argument(
        "--stripe-band",
        type=int,
        required=True,
        help="1-based band used to estimate stripe direction and period",
    )
    parser.add_argument(
        "--progress-file", type=Path, help="Progress status file for the ENVI UI"
    )
    parser.add_argument(
        "--log-file", type=Path, help="File for Python output and errors"
    )
    parser.add_argument(
        "--delete-input-on-exit",
        action="store_true",
        help="Delete the temporary input raster after processing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_context = (
        args.log_file.open("w", encoding="utf-8")
        if args.log_file is not None
        else None
    )
    try:
        if log_context is None:
            run(
                args.input,
                args.out,
                args.checkpoint,
                tuple(args.road_bands),
                args.stripe_band,
                args.progress_file,
            )
        else:
            try:
                with redirect_stdout(log_context), redirect_stderr(log_context):
                    run(
                        args.input,
                        args.out,
                        args.checkpoint,
                        tuple(args.road_bands),
                        args.stripe_band,
                        args.progress_file,
                    )
            except Exception as exc:
                _write_progress(
                    args.progress_file,
                    0,
                    "ERROR",
                    f"{type(exc).__name__}: {exc}",
                )
                traceback.print_exc(file=log_context)
                raise
    finally:
        if log_context is not None:
            log_context.close()
        if args.delete_input_on_exit:
            args.input.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
