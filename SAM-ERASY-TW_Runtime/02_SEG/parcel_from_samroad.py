"""用 SAM-Road 道路概率图当墙，切开田块。

输入目录需有 rgb.png 与 road_prob.png（由 01_SAM_ROAD 推理写出）。

    python SAM_ERASY_TW/02_SEG/run.py --pred SAM_ERASY_TW/REUSLT_01/20251102_20m
    python SAM_ERASY_TW/02_SEG/run.py --pred route_algorithm/finetune_pred/20251102_20m
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    binary_propagation,
    distance_transform_edt,
    label,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import EIGHT
from overlay import TAB20, overlay_parcels
from parcels import cut_parcels

DELIVER = HERE.parent
if str(DELIVER) not in sys.path:
    sys.path.insert(0, str(DELIVER))
from paths import RESULT_01, RESULT_02

DEFAULT_PRED = RESULT_01 / "20251102_20m"

# 双阈值：高阈值找可靠路段，低阈值只从这些路段往外长，避免一刀切剪断弱段。
ROAD_THR = 70
ROAD_THR_LOW = 40
CLOSE_ITERS = 3
DILATE_ITERS = 2
MIN_CORE_PX = 80
# 只填双线中间的窄缝，不填被路围起来的整块田。
NARROW_HOLE_RADIUS = 4


def _setup_font() -> None:
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


def load_rgb_road(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.array(Image.open(folder / "rgb.png"))
    road = np.array(Image.open(folder / "road_prob.png"))
    if road.ndim == 3:
        road = road[..., 0]
    if rgb.shape[:2] != road.shape[:2]:
        raise RuntimeError(f"shape mismatch rgb={rgb.shape} road={road.shape}")
    valid = rgb.sum(axis=2) > 8
    return rgb, road, valid


def keep_large(mask: np.ndarray, min_size: int) -> np.ndarray:
    lab, n = label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes[1:] >= min_size
    return keep[lab]


def fill_narrow_holes(mask: np.ndarray, radius: int = NARROW_HOLE_RADIUS) -> np.ndarray:
    filled = binary_fill_holes(mask)
    holes = filled & ~mask
    if not holes.any():
        return mask
    dist = distance_transform_edt(~mask)
    lab, n = label(holes)
    max_d = np.zeros(n + 1, dtype=np.float64)
    np.maximum.at(max_d, lab, dist)
    keep = max_d <= radius
    keep[0] = False
    return mask | keep[lab]


def walls_from_prob(
    road_u8: np.ndarray,
    valid: np.ndarray,
    *,
    thr: int = ROAD_THR,
    thr_low: int = ROAD_THR_LOW,
    close: int = CLOSE_ITERS,
    dilate: int = DILATE_ITERS,
    min_core: int = MIN_CORE_PX,
) -> tuple[np.ndarray, np.ndarray]:
    seed = (road_u8 >= thr) & valid
    allow = (road_u8 >= min(thr_low, thr)) & valid
    core = binary_propagation(seed, mask=allow, structure=EIGHT)
    core = keep_large(core, min_core)
    walls = binary_closing(core, structure=EIGHT, iterations=close)
    walls = fill_narrow_holes(walls)
    if dilate > 0:
        walls = binary_dilation(walls, iterations=dilate)
    walls = walls & valid
    return core, walls


def overlay_farm_rgb(rgb: np.ndarray, farm: np.ndarray, walls: np.ndarray) -> np.ndarray:
    show = rgb.astype(np.float32) / 255.0
    show[farm] = 0.55 * show[farm] + 0.45 * np.array([0.15, 0.75, 0.15], dtype=np.float32)
    show[walls] = 0.25 * show[walls] + 0.75 * np.array([0.95, 0.15, 0.85], dtype=np.float32)
    return np.clip(show, 0, 1)


def overlay_parcels_rgb(rgb: np.ndarray, parcels: np.ndarray, walls: np.ndarray) -> np.ndarray:
    show = rgb.astype(np.float32) / 255.0
    ids = [int(i) for i in np.unique(parcels) if i > 0]
    for pid in ids:
        show[parcels == pid] = 0.42 * show[parcels == pid] + 0.58 * TAB20[int(pid - 1) % 20]
    show[walls] = 0.25 * show[walls] + 0.75 * np.array([0.95, 0.15, 0.85], dtype=np.float32)
    return np.clip(show, 0, 1)


def overlay_prob_rgb(rgb: np.ndarray, road_u8: np.ndarray, valid: np.ndarray) -> np.ndarray:
    show = rgb.astype(np.float32) / 255.0
    heat = (road_u8.astype(np.float32) / 255.0)[..., None]
    mag = np.array([0.95, 0.15, 0.85], dtype=np.float32)
    show = show * (1.0 - 0.65 * heat) + mag * (0.65 * heat)
    show[~valid] = 0
    return np.clip(show, 0, 1)


def save_png(path: Path, arr: np.ndarray) -> None:
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def run(
    folder: Path,
    *,
    thr: int,
    thr_low: int,
    close: int,
    dilate: int,
    min_core: int,
    out: Path | None = None,
) -> dict:
    rgb, road, valid = load_rgb_road(folder)
    core, walls = walls_from_prob(
        road,
        valid,
        thr=thr,
        thr_low=thr_low,
        close=close,
        dilate=dilate,
        min_core=min_core,
    )
    farm = valid & ~walls
    parcels = cut_parcels(farm)
    n_valid = max(int(valid.sum()), 1)
    n_p = int(parcels.max())
    out = Path(out) if out is not None else RESULT_02 / folder.name
    out.mkdir(parents=True, exist_ok=True)

    vis_prob = overlay_prob_rgb(rgb, road, valid)
    vis_walls = overlay_farm_rgb(rgb, farm, walls)
    vis_parcels = overlay_parcels_rgb(rgb, parcels, walls)
    gray = rgb.astype(np.float32).mean(axis=2) / 255.0
    vis_parcels_gray = overlay_parcels(gray, parcels, walls)

    save_png(out / "core.png", core.astype(np.uint8) * 255)
    save_png(out / "walls.png", walls.astype(np.uint8) * 255)
    save_png(out / "overlay_prob.png", vis_prob)
    save_png(out / "overlay_walls.png", vis_walls)
    save_png(out / "overlay_parcels.png", vis_parcels)
    np.save(out / "parcels.npy", parcels.astype(np.int32))
    np.save(out / "walls.npy", walls)

    _setup_font()
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 6.6))
    axes[0].imshow(vis_prob, interpolation="nearest")
    axes[0].set_title("假彩色 + 道路概率", fontsize=11)
    axes[1].imshow(vis_walls, interpolation="nearest")
    axes[1].set_title(
        f"绿田 {farm.sum() / n_valid:.0%}  紫墙 {walls.sum() / n_valid:.0%}",
        fontsize=11,
    )
    axes[2].imshow(vis_parcels, interpolation="nearest")
    axes[2].set_title(f"SAM-Road 当墙  切开 {n_p} 块", fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"路 → 块  {folder.name}  微调概率图", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "blocks.png", dpi=130)
    plt.close(fig)
    save_png(out / "overlay_parcels_gray.png", vis_parcels_gray)

    stats = {
        "folder": folder.name,
        "shape": list(rgb.shape[:2]),
        "thr": thr,
        "thr_low": thr_low,
        "close": close,
        "dilate": dilate,
        "min_core": min_core,
        "wall_frac": round(float(walls.sum() / n_valid), 4),
        "farm_frac": round(float(farm.sum() / n_valid), 4),
        "core_frac": round(float(core.sum() / n_valid), 4),
        "n_parcels": n_p,
        "n_valid": int(n_valid),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats, flush=True)
    print("saved", out, flush=True)
    return stats


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAM-Road 概率图当墙，切开田块")
    p.add_argument("--pred", default=str(DEFAULT_PRED), help="REUSLT_01 下含 rgb.png 与 road_prob.png 的抽路目录")
    p.add_argument("--out", default="", help="分区结果目录，只写 RESULT_02/<文件名>")
    p.add_argument("--thr", type=int, default=ROAD_THR)
    p.add_argument("--thr-low", type=int, default=ROAD_THR_LOW)
    p.add_argument("--close", type=int, default=CLOSE_ITERS)
    p.add_argument("--dilate", type=int, default=DILATE_ITERS)
    p.add_argument("--min-core", type=int, default=MIN_CORE_PX)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    folder = Path(args.pred)
    if not (folder / "road_prob.png").exists():
        raise SystemExit(f"missing road_prob.png in {folder}")
    out = Path(args.out) if args.out else RESULT_02 / folder.name
    run(
        folder,
        thr=args.thr,
        thr_low=args.thr_low,
        close=args.close,
        dilate=args.dilate,
        min_core=args.min_core,
        out=out,
    )


if __name__ == "__main__":
    main()
