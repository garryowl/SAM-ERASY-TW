"""切块叠色预览。"""

from __future__ import annotations

import numpy as np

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


def overlay_parcels(gray: np.ndarray, parcels: np.ndarray, walls: np.ndarray) -> np.ndarray:
    rgb = np.repeat(np.clip(gray, 0, 1)[..., None], 3, axis=2).astype(np.float32)
    show = rgb.copy()
    ids = [int(i) for i in np.unique(parcels) if i > 0]
    for pid in ids:
        show[parcels == pid] = 0.42 * show[parcels == pid] + 0.58 * TAB20[int(pid - 1) % 20]
    show[walls] = 0.25 * show[walls] + 0.75 * np.array([0.95, 0.15, 0.85], dtype=np.float32)
    return np.clip(show, 0, 1)
