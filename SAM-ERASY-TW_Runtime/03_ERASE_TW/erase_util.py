"""读写、剖面指标、预览拉伸。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

QA_CHANNELS = (16, 8, 3)
RGB_BANDS = (16, 8, 3)
MAX_SIDE = 1400
MIN_COL_PX = 25

TAB20 = np.array(
    [
        [0.121, 0.467, 0.706],
        [1.000, 0.498, 0.055],
        [0.173, 0.627, 0.173],
        [0.839, 0.153, 0.157],
        [0.580, 0.404, 0.741],
        [0.549, 0.337, 0.294],
        [0.890, 0.467, 0.761],
        [0.498, 0.498, 0.498],
        [0.737, 0.741, 0.133],
        [0.090, 0.745, 0.812],
        [0.682, 0.780, 0.910],
        [1.000, 0.733, 0.471],
        [0.596, 0.875, 0.541],
        [1.000, 0.596, 0.588],
        [0.773, 0.690, 0.835],
        [0.769, 0.612, 0.580],
        [0.969, 0.714, 0.824],
        [0.780, 0.780, 0.780],
        [0.859, 0.859, 0.553],
        [0.620, 0.855, 0.898],
    ],
    dtype=np.float32,
)

EIGHT = np.ones((3, 3), dtype=bool)

HERE = Path(__file__).resolve().parent
DELIVER = HERE.parent
PROJ = DELIVER.parent
DEFAULT_TIF_DIR = PROJ / "去除条带"


def _out_shape(height: int, width: int, max_side: int) -> tuple[int, int]:
    scale = max(height, width) / max_side
    if scale <= 1:
        return height, width
    return max(1, int(round(height / scale))), max(1, int(round(width / scale)))


def read_nearest(src, bands, max_side):
    from rasterio.enums import Resampling

    h, w = _out_shape(src.height, src.width, max_side)
    data = src.read(bands, out_shape=(len(bands), h, w), resampling=Resampling.nearest)
    return np.nan_to_num(data, nan=-1.0, posinf=-1.0, neginf=-1.0)


def fill_value(band: np.ndarray) -> float:
    corners = np.concatenate(
        [band[:8, :8].ravel(), band[:8, -8:].ravel(), band[-8:, :8].ravel(), band[-8:, -8:].ravel()]
    )
    vals, counts = np.unique(np.round(corners, 5), return_counts=True)
    return float(vals[np.argmax(counts)])


def valid_of(band: np.ndarray) -> np.ndarray:
    f = fill_value(band)
    return np.isfinite(band) & (band >= 0) & (np.abs(band - f) > 2e-3)


def gaussian_smooth(v: np.ndarray, sigma: float) -> np.ndarray:
    r = int(max(1, round(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(v, r, mode="reflect")
    return np.convolve(pad, k, mode="valid")


def masked_profile(band: np.ndarray, mask: np.ndarray, deg: int = 3):
    n = mask.sum(axis=0)
    s = np.where(mask, band, 0).sum(axis=0)
    prof = np.divide(s, n, out=np.full(band.shape[1], np.nan), where=n >= MIN_COL_PX)
    good = np.isfinite(prof)
    detr = np.full_like(prof, np.nan)
    if good.sum() > 50:
        x = np.arange(len(prof))
        c = np.polyfit(x[good], prof[good], deg=deg)
        detr[good] = prof[good] - np.polyval(c, x[good])
    return prof, detr, good


def rel_amp(prof: np.ndarray, detr: np.ndarray, good: np.ndarray) -> float:
    if good.sum() < 50:
        return float("nan")
    q1, q3 = np.percentile(detr[good], (25, 75))
    return float(0.7413 * (q3 - q1) / (np.nanmedian(prof[good]) + 1e-9))


def autocorr_period(detr: np.ndarray, good: np.ndarray, min_lag: int = 20):
    if good.sum() < 100:
        return float("nan")
    v = np.where(good, detr, 0.0)
    v = v - v[good].mean()
    n = len(v)
    ac = np.correlate(v, v, mode="full")[n - 1 :]
    ac = ac / (ac[0] + 1e-12)
    for lag in range(min_lag, n // 2 - 1):
        if ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > 0.1:
            return float(lag)
    return float("nan")


def slab_metrics(band: np.ndarray, valid: np.ndarray, n_slabs: int = 6):
    H = band.shape[0]
    edges = np.linspace(0, H, n_slabs + 1).astype(int)
    amps, profs = [], []
    for i in range(n_slabs):
        sl = slice(edges[i], edges[i + 1])
        prof, detr, good = masked_profile(band[sl], valid[sl])
        if good.sum() >= 60:
            amps.append(rel_amp(prof, detr, good))
            profs.append((detr, good))
    cors = []
    for i in range(len(profs)):
        for j in range(i + 1, len(profs)):
            di, gi = profs[i]
            dj, gj = profs[j]
            m = gi & gj
            if m.sum() > 60:
                cors.append(float(np.corrcoef(di[m], dj[m])[0, 1]))
    amp = float(np.nanmedian(amps)) if amps else float("nan")
    sep = float(np.nanmedian(cors)) if cors else float("nan")
    return amp, sep


def metrics_of(img: np.ndarray, valid: np.ndarray):
    p, d, gd = masked_profile(img, valid)
    return rel_amp(p, d, gd), slab_metrics(img, valid)[0], (p, d)


def stretch(arr: np.ndarray, mode: str = "p2-98") -> np.ndarray:
    channels = arr[..., None] if arr.ndim == 2 else arr
    result = []
    for i in range(channels.shape[-1]):
        ch = channels[..., i].astype(np.float32)
        valid = ch[(ch != 0) & np.isfinite(ch)]
        if valid.size == 0:
            result.append(np.zeros_like(ch))
            continue
        if mode == "raw":
            lo, hi = 0.0, 1.0
            if valid.max() > 1.5:
                lo, hi = float(valid.min()), float(valid.max())
        else:
            lo, hi = np.percentile(valid, (2, 98))
        if hi <= lo:
            hi = lo + 1e-6
        result.append(np.clip((ch - lo) / (hi - lo), 0, 1))
    stacked = np.stack(result, axis=-1)
    return stacked[..., 0] if arr.ndim == 2 else stacked


def gray_vis(band: np.ndarray, valid: np.ndarray) -> np.ndarray:
    vis = stretch(np.where(valid, band, 0.0), "p2-98")
    vis[~valid] = 0
    return vis


def field_stretch(img: np.ndarray, mask: np.ndarray, p=(1.5, 98.5)) -> np.ndarray:
    vis = np.zeros(img.shape, dtype=np.float32)
    if int(mask.sum()) < 20:
        return vis
    lo, hi = np.percentile(img[mask], p)
    vis[mask] = np.clip((img[mask] - lo) / (hi - lo + 1e-9), 0, 1)
    return vis


def texture_map(img: np.ndarray, mask: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    mu = float(np.median(img[mask])) if mask.any() else 0.0
    filled = np.where(mask, img, mu).astype(np.float64)
    blur = gaussian_filter(filled, sigma=sigma)
    rel = np.where(mask, img / (blur + 1e-9), 1.0)
    return field_stretch(rel, mask, p=(2.0, 98.0))


def overlay_parcels(gray: np.ndarray, parcels: np.ndarray, walls: np.ndarray) -> np.ndarray:
    rgb = np.repeat(np.clip(gray, 0, 1)[..., None], 3, axis=2).astype(np.float32)
    show = rgb.copy()
    ids = [int(i) for i in np.unique(parcels) if i > 0]
    for pid in ids:
        show[parcels == pid] = 0.42 * show[parcels == pid] + 0.58 * TAB20[int(pid - 1) % 20]
    show[walls] = 0.25 * show[walls] + 0.75 * np.array([0.95, 0.15, 0.85], dtype=np.float32)
    return np.clip(show, 0, 1)


def resolve_tif(name: str, tif: Path | None = None) -> Path:
    if tif is not None:
        p = Path(tif)
        if p.exists():
            return p
    p = Path(name)
    if p.exists():
        return p
    return DEFAULT_TIF_DIR / name


def setup_font() -> None:
    import matplotlib
    from matplotlib import font_manager

    for name in ("Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC"):
        if any(name.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return
