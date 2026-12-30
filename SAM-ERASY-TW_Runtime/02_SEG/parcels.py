"""路当墙：先 4 连通切开，超大块再 IPA 腐蚀断开。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label

try:
    from .common import FOUR
    from .rooms import field_blocks, morphological_rooms
except ImportError:
    from common import FOUR
    from rooms import field_blocks, morphological_rooms


def cut_parcels(farm: np.ndarray) -> np.ndarray:
    """路当墙: 先 4 连通切开, 漏成超大块的再 IPA 腐蚀断开."""
    lab, n = label(farm, structure=FOUR)
    n_farm = max(int(farm.sum()), 1)
    min_pix = max(40, int(0.0015 * n_farm))
    parcels = np.zeros(farm.shape, dtype=np.int32)
    giant = np.zeros_like(farm)
    next_id = 1
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum())
        if area < min_pix:
            continue
        if area > 0.38 * n_farm:
            giant |= m
            continue
        parcels[m] = next_id
        next_id += 1
    if giant.any():
        rooms = morphological_rooms(giant, min_frac=0.015, max_frac=0.32)
        for i in range(1, int(rooms.max()) + 1):
            m = rooms == i
            if m.sum() < min_pix:
                continue
            parcels[m] = next_id
            next_id += 1
        leftover = giant & (parcels == 0)
        extra = field_blocks(leftover, min_frac=0.004)
        for i in range(1, int(extra.max()) + 1):
            parcels[extra == i] = next_id
            next_id += 1
    return parcels
