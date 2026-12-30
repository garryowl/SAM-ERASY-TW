"""切块后：每块田、每段路各自做自适应平均，剔除航带竖条。

先按航带角摆正，再对每个区域独立求二维增益 g(x,y)，I/g 后锁回该区域中值。

    python SAM_ERASY_TW/03_ERASE_TW/run.py --pred SAM_ERASY_TW/RESULT_02/20251102_20m
    python SAM_ERASY_TW/03_ERASE_TW/run.py --pred route_algorithm/finetune_pred/20251102_20m
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
import cv2
from scipy.ndimage import label

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from erase_deskew import estimate_flight_angle, rotate_preserve
from erase_gain import apply_g, field_column_gain, gain_field_2d
from erase_util import (
    DEFAULT_TIF_DIR,
    EIGHT,
    fill_value,
    MAX_SIDE,
    QA_CHANNELS,
    RGB_BANDS,
    gray_vis,
    metrics_of,
    overlay_parcels,
    read_nearest,
    resolve_tif,
    setup_font,
    valid_of,
)

DELIVER = HERE.parent
if str(DELIVER) not in sys.path:
    sys.path.insert(0, str(DELIVER))
from paths import RESULT_02, RESULT_03

DEFAULT_PRED = RESULT_02 / "20251102_20m"
MIN_FIELD_PX = 80
MIN_ROAD_PX = 40


def find_label_dir(pred: Path) -> Path:
    if (pred / "parcels.npy").exists() and (pred / "walls.npy").exists():
        return pred
    nested = pred / "parcels"
    if (nested / "parcels.npy").exists() and (nested / "walls.npy").exists():
        return nested
    alt = RESULT_02 / pred.name
    if alt != pred and (alt / "parcels.npy").exists() and (alt / "walls.npy").exists():
        return alt
    raise SystemExit(
        f"先切块: 缺少 parcels.npy / walls.npy。请用 {RESULT_02 / pred.name}"
    )


def load_crop_stack(tif: Path, max_side: int | None = MAX_SIDE) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(tif) as src:
        bands = list(range(1, src.count + 1))
        raw = src.read(bands) if max_side is None else read_nearest(src, bands, max_side)
    r = raw[RGB_BANDS[0] - 1]
    g = raw[RGB_BANDS[1] - 1]
    b = raw[RGB_BANDS[2] - 1]
    valid = valid_of(r) & valid_of(g) & valid_of(b)
    ys, xs = np.where(valid)
    if ys.size == 0:
        raise RuntimeError(f"无有效像素: {tif}")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return raw[:, y0:y1, x0:x1], valid[y0:y1, x0:x1]


def resize_labels(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(
        labels.astype(np.int32),
        (int(shape[1]), int(shape[0])),
        interpolation=cv2.INTER_NEAREST,
    )


def correct_band_in_original_grid(
    band: np.ndarray,
    valid: np.ndarray,
    parcels: np.ndarray,
    walls: np.ndarray,
    angle: float,
    period: float,
) -> tuple[np.ndarray, dict]:
    """Estimate a correction on a rotated temporary grid, then apply it in-place coordinates."""
    rotated_band = rotate_preserve(band, angle, fill_value(band), order=1)
    rotated_valid = rotate_preserve(valid.astype(np.float32), angle, 0.0, order=0) > 0.5
    rotated_parcels = np.rint(rotate_preserve(parcels, angle, 0.0, order=0)).astype(np.int32)
    rotated_walls = rotate_preserve(walls.astype(np.float32), angle, 0.0, order=0) > 0.5
    rotated_valid &= np.isfinite(rotated_band)
    rotated_parcels[~rotated_valid] = 0
    rotated_walls &= rotated_valid

    fixed_rotated, info = equalize_fields_and_roads(
        rotated_band,
        rotated_valid,
        rotated_parcels,
        rotated_walls,
        period,
    )
    ratio = np.ones_like(rotated_band, dtype=np.float32)
    usable = rotated_valid & np.isfinite(rotated_band) & (np.abs(rotated_band) > 1e-8)
    ratio[usable] = np.clip(fixed_rotated[usable] / rotated_band[usable], 0.55, 1.8)
    ratio[~np.isfinite(ratio)] = 1.0
    ratio_original = rotate_preserve(ratio, -angle, 1.0, order=0)
    fixed = band.astype(np.float32).copy()
    apply = valid & np.isfinite(band) & np.isfinite(ratio_original)
    fixed[apply] = band[apply] * ratio_original[apply]
    return fixed, info


def equalize_region(band: np.ndarray, mask: np.ndarray, period: float) -> np.ndarray:
    out = band.astype(np.float64).copy()
    if int(mask.sum()) < MIN_ROAD_PX:
        return out
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = band[y0:y1, x0:x1].astype(np.float64)
    mc = mask[y0:y1, x0:x1]
    h, w = crop.shape
    n_blocks = max(3, min(10, h // 70))
    used_2d = False
    if h >= 90 and int(mc.sum()) >= 250 and w >= 16:
        try:
            g2 = gain_field_2d(
                crop,
                mc,
                period,
                n_iter=2,
                n_blocks=n_blocks,
                min_px=5,
                min_cols=max(8, w // 8),
            )
            fixed = np.where(mc, crop / np.clip(g2, 0.55, 1.8), crop)
            med0 = float(np.median(crop[mc]))
            med1 = float(np.median(fixed[mc]))
            if med1 > 1e-8:
                fixed[mc] *= med0 / med1
            used_2d = True
        except Exception:
            used_2d = False
    if not used_2d:
        g, _, _ = field_column_gain(crop, mc, period)
        fixed = apply_g(crop, mc, g)
    out[y0:y1, x0:x1] = np.where(mc, fixed, out[y0:y1, x0:x1])
    return out


def equalize_fields_and_roads(
    band: np.ndarray, valid: np.ndarray, parcels: np.ndarray, walls: np.ndarray, period: float
) -> tuple[np.ndarray, dict]:
    out = band.astype(np.float64).copy()
    n_field = 0
    for pid in (int(i) for i in np.unique(parcels) if i > 0):
        m = valid & (parcels == pid) & ~walls
        if int(m.sum()) < MIN_FIELD_PX:
            continue
        out = equalize_region(out, m, period)
        n_field += 1
    road_lab, n_cc = label(walls & valid, structure=EIGHT)
    n_road = 0
    for rid in range(1, n_cc + 1):
        m = road_lab == rid
        if int(m.sum()) < MIN_ROAD_PX:
            continue
        out = equalize_region(out, m, period)
        n_road += 1
    return out, {"n_field": n_field, "n_road": n_road, "n_road_cc": int(n_cc)}


def run(
    pred: Path,
    channels: tuple[int, ...],
    tif: Path | None = None,
    out: Path | None = None,
) -> list[dict]:
    stem = pred.name
    tif_path = resolve_tif(stem + ".tif", tif)
    if not tif_path.exists():
        raise SystemExit(f"找不到 TIF: {tif_path}（默认识别目录 {DEFAULT_TIF_DIR}）")
    label_dir = find_label_dir(pred)
    parcels = np.load(label_dir / "parcels.npy")
    walls = np.load(label_dir / "walls.npy").astype(bool)
    preview_raw, preview_valid = load_crop_stack(tif_path, MAX_SIDE)
    raw, valid = load_crop_stack(tif_path, None)
    if preview_raw.shape[1:] != parcels.shape:
        raise RuntimeError(f"切块 {parcels.shape} 与预览影像 {preview_raw.shape[1:]} 对不上")
    parcels = resize_labels(parcels, raw.shape[1:])
    walls = resize_labels(walls.astype(np.uint8), raw.shape[1:]).astype(bool)
    walls = walls & valid
    parcels = np.where(valid, parcels, 0)

    angle, period = estimate_flight_angle(preview_raw, preview_valid)
    print(f"{stem}  航带 {angle:+.2f}°  周期 {period:.0f}px", flush=True)
    period = float(period)
    n_p = int(parcels.max())
    farm = valid & (parcels > 0) & ~walls
    n_valid = max(int(valid.sum()), 1)
    print(
        f"  原始分辨率 {raw.shape[1]}x{raw.shape[2]}  田 {farm.sum()/n_valid:.0%}  "
        f"路 {walls.sum()/n_valid:.0%}  {n_p} 块",
        flush=True,
    )

    out_dir = Path(out) if out is not None else RESULT_03 / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_font()

    gray = gray_vis(raw[min(15, raw.shape[0] - 1)], valid)
    fig, ax = plt.subplots(figsize=(5.2, 9.2))
    ax.imshow(overlay_parcels(gray, parcels, walls), interpolation="nearest")
    ax.set_title(f"原图分区  估计航带角 {angle:+.2f}°  {n_p} 块田 + 路", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "blocks_deskew.png", dpi=130)
    plt.close(fig)

    rows = []
    fixed_stack = np.empty(raw.shape, dtype=np.float32)
    for ch in range(1, raw.shape[0] + 1):
        band = raw[ch - 1]
        v = valid & np.isfinite(band)
        print(f"  通道{ch:>2}  分田/分路自适应平均 ...", flush=True)
        fixed, info = correct_band_in_original_grid(
            band, v, parcels, walls, angle, period
        )
        fixed_stack[ch - 1] = fixed.astype(np.float32)
        if ch not in channels:
            continue

        farm_m = v & farm
        road_m = v & walls
        a0f, s0f, (p0, d0) = metrics_of(band, farm_m)
        a1f, s1f, (p1, d1) = metrics_of(fixed, farm_m)
        a0r, s0r, _ = metrics_of(band, road_m) if road_m.sum() > 200 else (float("nan"), float("nan"), (None, None))
        a1r, s1r, _ = metrics_of(fixed, road_m) if road_m.sum() > 200 else (float("nan"), float("nan"), (None, None))
        row = dict(
            ch=ch,
            n_field=info["n_field"],
            n_road=info["n_road"],
            farm0=s0f,
            farm1=s1f,
            road0=s0r,
            road1=s1r,
        )
        rows.append(row)
        print(
            f"  通道{ch:>2}  田 {s0f:.1%}->{s1f:.1%}  "
            f"路 {s0r:.1%}->{s1r:.1%}  ({info['n_field']} 田/{info['n_road']} 路段)",
            flush=True,
        )

        vis0 = gray_vis(band, v)
        vis1 = gray_vis(fixed, v)
        vis1c = overlay_parcels(vis1, parcels, walls)

        fig = plt.figure(figsize=(16.8, 9.4), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=[2.6, 1.05])
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        axp = fig.add_subplot(gs[1, :])
        ax0.imshow(vis0, cmap="gray", interpolation="nearest")
        ax0.set_title(f"摆正后原图  通道 {ch}\n田 {s0f:.1%}  路 {s0r:.1%}", fontsize=11)
        ax1.imshow(vis1, cmap="gray", interpolation="nearest")
        ax1.set_title(f"田/路分开自适应平均\n田 {s1f:.1%}  路 {s1r:.1%}", fontsize=11)
        ax2.imshow(vis1c, interpolation="nearest")
        ax2.set_title("校正后 + 切块（紫=路）", fontsize=11)
        for a in (ax0, ax1, ax2):
            a.axis("off")
        med0 = np.nanmedian(p0) + 1e-9
        x = np.arange(len(d0))
        axp.plot(x, d0 / med0, lw=0.8, label=f"田原图  {s0f:.1%}")
        axp.plot(x, d1 / (np.nanmedian(p1) + 1e-9), lw=0.9, label=f"田校正  {s1f:.1%}")
        axp.axhline(0, color="k", lw=0.4)
        axp.set_title("列剖面（仅农田）", fontsize=11)
        axp.set_xlabel("列")
        axp.legend(fontsize=8)
        axp.grid(True, alpha=0.3)
        fig.suptitle(
            f"{stem}  通道 {ch}  航带 {angle:+.2f}°  "
            f"{info['n_field']} 块田 + {info['n_road']} 路段",
            fontsize=13,
        )
        fig.savefig(out_dir / f"ch{ch:02d}.png", dpi=120)
        plt.close(fig)

        fig2, axes = plt.subplots(1, 2, figsize=(11.2, 8.4))
        axes[0].imshow(vis0, cmap="gray", interpolation="nearest")
        axes[0].set_title("前", fontsize=12)
        axes[1].imshow(vis1, cmap="gray", interpolation="nearest")
        axes[1].set_title("后（田/路分开）", fontsize=12)
        for a in axes:
            a.axis("off")
        fig2.suptitle(f"{stem}  通道 {ch}", fontsize=13)
        fig2.tight_layout()
        fig2.savefig(out_dir / f"pair_ch{ch:02d}.png", dpi=140)
        plt.close(fig2)

    output_tif = out_dir / f"{stem}_repaired_24bands.tif"
    with rasterio.open(tif_path) as src:
        profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        height=fixed_stack.shape[1],
        width=fixed_stack.shape[2],
        count=fixed_stack.shape[0],
        dtype="float32",
        compress="deflate",
        BIGTIFF="IF_SAFER",
        transform=rasterio.Affine.identity(),
        crs=None,
    )
    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(fixed_stack)
    print(f"saved 24-band TIFF {output_tif}", flush=True)

    (out_dir / "stats.json").write_text(
        json.dumps(
            {
                "stem": stem,
                "angle": angle,
                "period": period,
                "n_parcels": n_p,
                "qa_channels": list(channels),
                "output_tif": output_tif.name,
                "channels": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("saved", out_dir, flush=True)
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="按田块/路段自适应剔除航带竖条")
    p.add_argument("--pred", default=str(DEFAULT_PRED), help="RESULT_02 下含 parcels.npy 的分区目录")
    p.add_argument("--out", default="", help="去条纹结果目录，只写 RESULT_03/<文件名>")
    p.add_argument("--tif", default="", help="原始 24 波段 TIF；默认按文件名在 去除条带/ 下找")
    p.add_argument("--channels", type=int, nargs="+", default=list(QA_CHANNELS), help="仅生成对比图的波段；24 个波段始终全部修复并导出 TIFF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    pred = Path(args.pred)
    find_label_dir(pred)
    tif = Path(args.tif) if args.tif else None
    out = Path(args.out) if args.out else RESULT_03 / pred.name
    run(pred, tuple(args.channels), tif=tif, out=out)


if __name__ == "__main__":
    main()
