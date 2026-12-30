"""Shared SAM-ERASY-TW processing backend used by the ENVI entry point."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from rasterio.enums import Resampling

ROOT = Path(__file__).resolve().parent

for relative in ("02_SEG", "03_ERASE_TW", "01_SAM_ROAD"):
    sys.path.insert(0, str(ROOT / relative))

from erase_deskew import estimate_stripe_angle  # noqa: E402
from erase_util import (  # noqa: E402
    autocorr_period,
    gaussian_smooth,
    gray_vis,
    stretch,
)
from infer_sam_road import (  # noqa: E402
    BATCH,
    MAX_SIDE,
    infer_one,
    overlay_rgb,
)
from model import SAMRoad  # noqa: E402
from parcel_destripe import (  # noqa: E402
    correct_band_in_original_grid,
)
from parcel_from_samroad import (  # noqa: E402
    load_rgb_road,
    overlay_farm_rgb,
    overlay_parcels_rgb,
    overlay_prob_rgb,
    walls_from_prob,
)
from parcels import cut_parcels  # noqa: E402
from utils import load_config  # noqa: E402


def _read_preview(src, bands: list[int], max_side: int) -> np.ndarray:
    scale = max(src.height, src.width) / max_side
    if scale <= 1:
        shape = (src.height, src.width)
    else:
        shape = (
            max(1, int(round(src.height / scale))),
            max(1, int(round(src.width / scale))),
        )
    return src.read(
        bands,
        out_shape=(len(bands), *shape),
        resampling=Resampling.nearest,
    )


def _valid_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if ys.size == 0:
        raise RuntimeError("The selected bands contain no valid pixels")
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _save_png(path: Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(image).save(path)


def _run_segmentation(road_dir: Path, out_dir: Path) -> dict:
    rgb, road, valid = load_rgb_road(road_dir)
    core, walls = walls_from_prob(
        road,
        valid,
        thr=70,
        thr_low=40,
        close=3,
        dilate=2,
        min_core=80,
    )
    farm = valid & ~walls
    parcels = cut_parcels(farm)
    vis_prob = overlay_prob_rgb(rgb, road, valid)
    vis_walls = overlay_farm_rgb(rgb, farm, walls)
    vis_parcels = overlay_parcels_rgb(rgb, parcels, walls)

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_png(out_dir / "core.png", core.astype(np.uint8) * 255)
    _save_png(out_dir / "walls.png", walls.astype(np.uint8) * 255)
    _save_png(out_dir / "overlay_prob.png", vis_prob)
    _save_png(out_dir / "overlay_walls.png", vis_walls)
    _save_png(out_dir / "overlay_parcels.png", vis_parcels)
    _save_png(
        out_dir / "blocks.png",
        np.concatenate(
            [
                (np.clip(image, 0, 1) * 255).astype(np.uint8)
                for image in (vis_prob, vis_walls, vis_parcels)
            ],
            axis=1,
        ),
    )
    np.save(out_dir / "parcels.npy", parcels.astype(np.int32))
    np.save(out_dir / "walls.npy", walls)
    stats = {
        "shape": list(rgb.shape[:2]),
        "thr": 70,
        "thr_low": 40,
        "close": 3,
        "dilate": 2,
        "min_core": 80,
        "n_parcels": int(parcels.max()),
        "wall_fraction": float(walls.sum() / max(int(valid.sum()), 1)),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def _build_model(device: torch.device, checkpoint: Path):
    sam_road_dir = ROOT / "01_SAM_ROAD" / "sam_road"
    config = load_config(str(sam_road_dir / "config" / "toponet_vitb_512_cityscale.yaml"))
    config.SAM_CKPT_PATH = str(ROOT / "01_SAM_ROAD" / "weights" / "sam_vit_b_01ec64.pth")
    config.INFER_BATCH_SIZE = BATCH
    net = SAMRoad(config)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = (
        checkpoint_data["state_dict"]
        if isinstance(checkpoint_data, dict) and "state_dict" in checkpoint_data
        else checkpoint_data
    )
    missing, unexpected = net.load_state_dict(state, strict=False)
    print(
        f"Loaded fine-tuned checkpoint: {checkpoint} "
        f"(missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )
    net.eval()
    net.to(device)
    return net, config




def _labels_on_original_grid(
    seg_dir: Path,
    preview_shape: tuple[int, int],
    crop_bounds: tuple[int, int, int, int],
    original_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    parcels_crop = np.load(seg_dir / "parcels.npy").astype(np.int32)
    walls_crop = np.load(seg_dir / "walls.npy").astype(np.uint8)
    ph, pw = preview_shape
    oh, ow = original_shape
    y0, y1, x0, x1 = crop_bounds
    fy0 = int(round(y0 * oh / ph))
    fy1 = int(round(y1 * oh / ph))
    fx0 = int(round(x0 * ow / pw))
    fx1 = int(round(x1 * ow / pw))
    fy0, fy1 = max(0, fy0), min(oh, fy1)
    fx0, fx1 = max(0, fx0), min(ow, fx1)
    target_size = (max(1, fx1 - fx0), max(1, fy1 - fy0))
    parcels_resized = cv2.resize(
        parcels_crop, target_size, interpolation=cv2.INTER_NEAREST
    ).astype(np.int32)
    walls_resized = cv2.resize(
        walls_crop, target_size, interpolation=cv2.INTER_NEAREST
    ).astype(np.uint8)
    parcels = np.zeros(original_shape, dtype=np.int32)
    walls = np.zeros(original_shape, dtype=bool)
    parcels[fy0:fy1, fx0:fx1] = parcels_resized
    walls[fy0:fy1, fx0:fx1] = walls_resized > 0
    return parcels, walls




def _save_all_bands_comparison(
    out_path: Path,
    before: list[np.ndarray],
    after: list[np.ndarray],
    valid: list[np.ndarray],
    angle: float,
    period: float,
    stripe_band: int = 1,
) -> None:
    rows = []
    for index, (band_before, band_after, band_valid) in enumerate(
        zip(before, after, valid), start=1
    ):
        before_u8 = (np.clip(gray_vis(band_before, band_valid), 0, 1) * 255).astype(
            np.uint8
        )
        after_u8 = (np.clip(gray_vis(band_after, band_valid), 0, 1) * 255).astype(
            np.uint8
        )
        pair = np.concatenate(
            [
                cv2.cvtColor(before_u8, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(after_u8, cv2.COLOR_GRAY2BGR),
            ],
            axis=1,
        )
        cv2.putText(
            pair,
            f"Band {index} before",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            pair,
            f"Band {index} corrected",
            (before_u8.shape[1] + 12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        rows.append(pair)
    comparison = np.concatenate(rows, axis=0)
    cv2.putText(
        comparison,
        f"Stripe direction and period from Band {stripe_band}: "
        f"{angle:+.2f} deg, {period:.1f}px",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    if not cv2.imwrite(str(out_path), comparison):
        raise OSError(f"Could not write comparison image: {out_path}")
