"""区域内乘性增益：优先二维 g(x,y)，太窄退回列增益 g(x)。"""

from __future__ import annotations

import numpy as np

try:
    from .erase_util import gaussian_smooth
except ImportError:
    from erase_util import gaussian_smooth


def column_gain(band: np.ndarray, valid: np.ndarray, period: float) -> np.ndarray:
    w = band.shape[1]
    n = valid.sum(axis=0)
    prof = np.full(w, np.nan)
    for x in range(w):
        if n[x] >= 25:
            prof[x] = np.median(band[valid[:, x], x])
    good = np.isfinite(prof) & (prof > 1e-4)
    if good.sum() < 60:
        return np.ones(w)
    xs = np.arange(w)
    filled = np.interp(xs, xs[good], prof[good])
    logp = np.log(filled)
    sigma_big = max(18.0, float(period))
    g_log = gaussian_smooth(logp, 3.0) - gaussian_smooth(logp, sigma_big)
    gain = np.clip(np.exp(g_log), 0.75, 1.35)
    gain[~good] = 1.0
    return gain


def field_column_gain(crop: np.ndarray, mask: np.ndarray, period: float):
    w = crop.shape[1]
    n = mask.sum(axis=0)
    arr = np.where(mask, crop, np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(arr, axis=0)
    prof[n < 8] = np.nan
    good = np.isfinite(prof) & (prof > 1e-6)
    xs = np.arange(w)
    if good.sum() < 12:
        return np.ones(w), prof, good
    filled = np.interp(xs, xs[good], prof[good])
    logp = np.log(np.clip(filled, 1e-6, None))
    g_log = gaussian_smooth(logp, 2.5) - gaussian_smooth(logp, max(14.0, float(period)))
    g = np.exp(g_log)
    g[~good] = 1.0
    g /= float(np.median(g[good])) + 1e-12
    return np.clip(g, 0.6, 1.7), prof, good


def apply_g(crop: np.ndarray, mask: np.ndarray, g: np.ndarray) -> np.ndarray:
    med0 = float(np.median(crop[mask]))
    out = np.where(mask, crop / g[None, :], crop).astype(np.float64)
    med1 = float(np.median(out[mask]))
    if med1 > 1e-8:
        out[mask] *= med0 / med1
    return out


def _block_gain_log(band: np.ndarray, valid: np.ndarray, period: float, min_px: int = 10, min_cols: int = 40):
    w = band.shape[1]
    n = valid.sum(axis=0)
    arr = np.where(valid, band, np.nan)
    with np.errstate(all="ignore"):
        prof = np.nanmedian(arr, axis=0)
    prof[n < min_px] = np.nan
    good = np.isfinite(prof) & (prof > 1e-4)
    if good.sum() < min_cols:
        return None
    xs = np.arange(w)
    filled = np.interp(xs, xs[good], prof[good])
    logp = np.log(filled)
    g = gaussian_smooth(logp, 3.0) - gaussian_smooth(logp, max(18.0, period))
    g[~good] = np.nan
    return g


def _one_pass_field(
    band: np.ndarray,
    valid: np.ndarray,
    period: float,
    n_blocks: int = 10,
    min_px: int = 10,
    min_cols: int = 40,
) -> np.ndarray:
    H, W = band.shape
    block_h = max(48, int(np.ceil(H / max(n_blocks, 1))))
    step = max(1, block_h // 2)
    starts = list(range(0, max(1, H - block_h + 1), step))
    if starts[-1] != H - block_h and H > block_h:
        starts.append(H - block_h)
    centers, rows = [], []
    for y0 in starts:
        gl = _block_gain_log(
            band[y0 : y0 + block_h],
            valid[y0 : y0 + block_h],
            period,
            min_px=min_px,
            min_cols=min_cols,
        )
        if gl is not None:
            centers.append(y0 + block_h / 2.0)
            rows.append(gl)
    if len(rows) < 2:
        g = column_gain(band, valid, period)
        return np.tile(g, (H, 1))
    G = np.array(rows)
    nb = G.shape[0]
    yy = np.arange(nb, dtype=float)
    for x in range(W):
        col = G[:, x]
        m = np.isfinite(col)
        if not m.any():
            G[:, x] = 0.0
        elif m.sum() < nb:
            G[:, x] = np.interp(yy, yy[m], col[m])
    G = np.apply_along_axis(lambda c: gaussian_smooth(c, 1.0), 0, G)
    centers = np.asarray(centers)
    out = np.empty((H, W))
    rows_y = np.arange(H, dtype=float)
    for x in range(W):
        out[:, x] = np.interp(rows_y, centers, G[:, x])
    return np.clip(np.exp(out), 0.7, 1.45)


def gain_field_2d(
    band: np.ndarray,
    valid: np.ndarray,
    period: float,
    n_iter: int = 2,
    n_blocks: int = 10,
    min_px: int = 10,
    min_cols: int = 40,
) -> np.ndarray:
    total = np.ones_like(band, dtype=np.float64)
    cur = band.astype(np.float64)
    for _ in range(n_iter):
        g = _one_pass_field(cur, valid, period, n_blocks=n_blocks, min_px=min_px, min_cols=min_cols)
        cur = np.where(valid, cur / g, cur)
        total *= g
    return np.clip(total, 0.55, 1.8)
