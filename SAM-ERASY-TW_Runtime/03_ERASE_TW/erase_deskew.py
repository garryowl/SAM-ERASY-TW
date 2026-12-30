"""按航带角摆正，使竖条对齐列。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate

try:
    from .erase_util import autocorr_period, fill_value, gaussian_smooth, masked_profile, valid_of
except ImportError:
    from erase_util import autocorr_period, fill_value, gaussian_smooth, masked_profile, valid_of


def fill_profile(prof: np.ndarray) -> np.ndarray:
    good = np.isfinite(prof)
    if good.sum() < 8:
        return np.where(good, prof, 0.0)
    x = np.arange(len(prof))
    return np.interp(x, x[good], prof[good])


def bandpass_var(prof: np.ndarray, sigma_small: float, sigma_big: float) -> float:
    good = np.isfinite(prof)
    if good.sum() < 30:
        return 0.0
    logp = np.log(np.clip(fill_profile(prof), 1e-6, None))
    bp = gaussian_smooth(logp, sigma_small) - gaussian_smooth(logp, sigma_big)
    return float(np.var(bp))


def rotate_nan(img: np.ndarray, angle: float) -> np.ndarray:
    return rotate(img, angle, reshape=False, order=1, cval=np.nan, prefilter=False)


def scan_rotation(band: np.ndarray, valid: np.ndarray, angles: np.ndarray, stripe_period: float) -> dict:
    img = np.where(valid, band, np.nan).astype(np.float32)
    h, w = img.shape
    y0, y1 = int(0.12 * h), int(0.88 * h)
    x0, x1 = int(0.12 * w), int(0.88 * w)
    sigma_big = max(18.0, float(stripe_period) if stripe_period == stripe_period else w / 10)
    field_var = np.empty(len(angles))
    stripe_var = np.empty(len(angles))
    for i, ang in enumerate(angles):
        rot = img if abs(ang) < 1e-9 else rotate_nan(img, float(ang))
        crop = rot[y0:y1, x0:x1]
        with np.errstate(all="ignore"):
            col = np.nanmedian(crop, axis=0)
            row = np.nanmedian(crop, axis=1)
        n_c = np.isfinite(crop).sum(axis=0)
        n_r = np.isfinite(crop).sum(axis=1)
        col[n_c < 20] = np.nan
        row[n_r < 20] = np.nan
        field_var[i] = float(np.nanvar(row)) if np.isfinite(row).sum() > 30 else 0.0
        stripe_var[i] = bandpass_var(col, 3.0, sigma_big)
    return {"angles": angles, "field_var": field_var, "stripe_var": stripe_var}


def parabola_peak(x: np.ndarray, y: np.ndarray) -> float:
    j = int(np.argmax(y))
    if j <= 0 or j >= len(y) - 1:
        return float(x[j])
    y0, y1, y2 = float(y[j - 1]), float(y[j]), float(y[j + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-18:
        return float(x[j])
    h = float(x[j] - x[j - 1])
    return float(x[j] + 0.5 * h * (y0 - y2) / denom)


def estimate_stripe_angle(band: np.ndarray, valid: np.ndarray, period: float) -> tuple[float, dict]:
    coarse = np.linspace(-8.0, 8.0, 33)
    s1 = scan_rotation(band, valid, coarse, period)
    peak = float(coarse[int(np.argmax(s1["stripe_var"]))])
    fine = np.arange(peak - 1.2, peak + 1.2 + 1e-9, 0.05)
    s2 = scan_rotation(band, valid, fine, period)
    angle = parabola_peak(s2["angles"], s2["stripe_var"])
    return angle, {"coarse": s1, "fine": s2, "coarse_peak": peak}


def estimate_flight_angle(raw: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    ch = min(16, raw.shape[0])
    band = raw[ch - 1]
    v = valid & valid_of(band)
    _, detr, good = masked_profile(band, v)
    period = autocorr_period(detr, good)
    if period != period:
        period = band.shape[1] / 10.0
    angle, _ = estimate_stripe_angle(band, v, period)
    return float(angle), float(period)


def rotate_fill(arr: np.ndarray, angle: float, cval: float, order: int = 1) -> np.ndarray:
    if abs(angle) < 1e-4:
        return np.asarray(arr, dtype=np.float32)
    return rotate(
        np.asarray(arr, dtype=np.float32),
        angle,
        reshape=True,
        order=order,
        cval=float(cval),
        prefilter=False,
    )


def rotate_preserve(arr: np.ndarray, angle: float, cval: float, order: int = 1) -> np.ndarray:
    """Rotate a temporary estimate without changing the output grid shape."""
    if abs(angle) < 1e-4:
        return np.asarray(arr, dtype=np.float32)
    return rotate(
        np.asarray(arr, dtype=np.float32),
        angle,
        reshape=False,
        order=order,
        cval=float(cval),
        prefilter=False,
    )


def valid_bbox(mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int]:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return 0, mask.shape[0], 0, mask.shape[1]
    y0 = max(0, int(rows[0]) - pad)
    y1 = min(mask.shape[0], int(rows[-1]) + 1 + pad)
    x0 = max(0, int(cols[0]) - pad)
    x1 = min(mask.shape[1], int(cols[-1]) + 1 + pad)
    return y0, y1, x0, x1


def deskew_with_labels(raw, valid, parcels, walls, angle: float):
    bands = []
    for b in raw:
        r = rotate_fill(b, angle, fill_value(b), order=1)
        bands.append(r)
    raw_r = np.stack(bands, axis=0)
    valid_r = rotate_fill(valid.astype(np.float32), angle, 0.0, order=0) > 0.5
    pr = rotate_fill(parcels.astype(np.float32), angle, 0.0, order=0)
    wr = rotate_fill(walls.astype(np.float32), angle, 0.0, order=0)
    y0, y1, x0, x1 = valid_bbox(valid_r)
    raw_d = raw_r[:, y0:y1, x0:x1]
    valid_d = valid_r[y0:y1, x0:x1]
    parcels_d = np.rint(pr[y0:y1, x0:x1]).astype(np.int32)
    walls_d = wr[y0:y1, x0:x1] > 0.5
    parcels_d[~valid_d] = 0
    walls_d &= valid_d
    return raw_d, valid_d, parcels_d, walls_d
