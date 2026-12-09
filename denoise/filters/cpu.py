from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .kernels import gaussian_kernel_2d
from .registry import FloatParam, radius_param, register_filter

MAX_RADIUS = 10


def _validate_rgb_array(arr: np.ndarray) -> None:
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an (H, W, 3) array, got shape {arr.shape}")


def _apply_weighted_filter_cpu(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    _validate_rgb_array(arr)
    kh, kw = kernel.shape
    if kh != kw or kh % 2 == 0:
        raise ValueError(f"Kernel must be square with odd size, got {kernel.shape}")

    k = kh // 2
    if k == 0:
        return arr.astype(np.float64, copy=True) * float(kernel[0, 0])

    h, w, _ = arr.shape
    padded = np.pad(arr, ((k, k), (k, k), (0, 0)), mode="edge").astype(np.float64)
    result = np.zeros((h, w, 3), dtype=np.float64)

    for dy in range(-k, k + 1):
        y0 = k + dy
        for dx in range(-k, k + 1):
            x0 = k + dx
            weight = float(kernel[dy + k, dx + k])
            result += padded[y0 : y0 + h, x0 : x0 + w, :] * weight

    return result


@register_filter(
    name="Mean",
    backend="cpu",
    params=(radius_param(max_radius=MAX_RADIUS, default=1),),
    description="Box mean filter on CPU",
)
def mean_filter(arr: np.ndarray, k: int = 1) -> np.ndarray:
    _validate_rgb_array(arr)
    if k < 0:
        raise ValueError(f"Radius k must be non-negative, got {k}")
    if k == 0:
        return arr.astype(np.float64, copy=True)

    kernel_size = 2 * k + 1
    kernel = np.full(
        (kernel_size, kernel_size),
        1.0 / (kernel_size * kernel_size),
        dtype=np.float64,
    )
    return _apply_weighted_filter_cpu(arr, kernel)


@register_filter(
    name="Median",
    backend="cpu",
    params=(radius_param(max_radius=MAX_RADIUS, default=1),),
    description="Vectorized median filter on CPU",
)
def median_filter(arr: np.ndarray, k: int = 1) -> np.ndarray:
    _validate_rgb_array(arr)
    if k < 0:
        raise ValueError(f"Radius k must be non-negative, got {k}")
    if k == 0:
        return arr.astype(np.float64, copy=True)

    kernel_size = 2 * k + 1
    padded = np.pad(arr, ((k, k), (k, k), (0, 0)), mode="edge")
    h, w, _ = arr.shape
    result = np.empty((h, w, 3), dtype=np.float64)

    chunk_rows = 64
    for row_start in range(0, h, chunk_rows):
        row_end = min(row_start + chunk_rows, h)
        slab = padded[row_start : row_end + 2 * k]
        windows = sliding_window_view(slab, (kernel_size, kernel_size), axis=(0, 1))
        result[row_start:row_end] = np.median(windows, axis=(-2, -1))

    return result


@register_filter(
    name="Gaussian",
    backend="cpu",
    params=(
        radius_param(max_radius=MAX_RADIUS, default=1),
        FloatParam(
            name="sd",
            label="Sigma",
            min=0.2,
            max=5.0,
            default=1.0,
            step=0.1,
            decimals=2,
        ),
    ),
    description="Gaussian blur filter on CPU",
)
def gaussian_filter(arr: np.ndarray, k: int = 1, sd: float = 1.0) -> np.ndarray:
    _validate_rgb_array(arr)
    if k == 0:
        return arr.astype(np.float64, copy=True)
    kernel = gaussian_kernel_2d(k, sd, dtype=np.float64)
    return _apply_weighted_filter_cpu(arr, kernel)
