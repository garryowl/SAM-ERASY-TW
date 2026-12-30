"""IPA 形态学房间分割：腐蚀出核，再波前长回农田。"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.ndimage import binary_erosion, label

try:
    from .common import EIGHT
except ImportError:
    from common import EIGHT


def field_blocks(farm: np.ndarray, min_frac: float = 0.003) -> np.ndarray:
    lab, n = label(farm, structure=EIGHT)
    if n == 0:
        return lab
    min_pix = max(60, int(min_frac * max(int(farm.sum()), 1)))
    out = np.zeros_like(lab)
    k = 0
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < min_pix:
            continue
        k += 1
        out[m] = k
    return out


def wavefront_grow(seeds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.int32)
    q: deque[tuple[int, int, int]] = deque()
    ys, xs = np.nonzero((seeds > 0) & mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        lab = int(seeds[y, x])
        out[y, x] = lab
        q.append((y, x, lab))
    nbrs = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    while q:
        y, x, lab = q.popleft()
        for dy, dx in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and out[ny, nx] == 0:
                out[ny, nx] = lab
                q.append((ny, nx, lab))
    return out


def morphological_rooms(
    farm: np.ndarray,
    min_frac: float = 0.01,
    max_frac: float = 0.35,
) -> np.ndarray:
    """占用栅格：田=自由，路/无效=墙。反复 3x3 腐蚀，窄口断开后取房间核再长回。"""
    farm = np.asarray(farm, dtype=bool)
    n_farm = int(farm.sum())
    if n_farm < 80:
        return field_blocks(farm)
    min_pix = max(80, int(min_frac * n_farm))
    max_pix = max(min_pix + 1, int(max_frac * n_farm))
    work = farm.copy()
    seeds = np.zeros(farm.shape, dtype=np.int32)
    next_id = 1
    for _ in range(400):
        if int(work.sum()) < min_pix:
            break
        work = binary_erosion(work, structure=EIGHT, iterations=1)
        if not work.any():
            break
        lab, n = label(work, structure=EIGHT)
        for i in range(1, n + 1):
            m = lab == i
            area = int(m.sum())
            if min_pix <= area <= max_pix:
                seeds[m] = next_id
                next_id += 1
                work[m] = False
    if next_id == 1:
        return field_blocks(farm)
    rooms = wavefront_grow(seeds, farm)
    leftover = farm & (rooms == 0)
    if leftover.any():
        extra = field_blocks(leftover, min_frac=min_frac)
        if int(extra.max()) > 0:
            rooms[extra > 0] = extra[extra > 0] + (next_id - 1)
    return rooms
