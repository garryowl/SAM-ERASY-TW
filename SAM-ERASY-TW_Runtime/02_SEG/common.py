"""分区用连通核：8 连通成墙，4 连通切田。"""

from __future__ import annotations

import numpy as np

EIGHT = np.ones((3, 3), dtype=bool)
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
