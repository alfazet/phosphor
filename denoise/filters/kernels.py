from __future__ import annotations

import numpy as np


def gaussian_kernel_2d(
    k: int,
    sd: float,
    dtype: np.dtype | type[np.floating] = np.float64,
) -> np.ndarray:
    if k < 0:
        raise ValueError(f"Radius k must be non-negative, got {k}")
    if sd <= 0:
        raise ValueError(f"Standard deviation sd must be positive, got {sd}")

    coords = np.arange(-k, k + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sd**2))
    kernel /= kernel.sum()
    return kernel.astype(dtype, copy=False)
