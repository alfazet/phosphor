from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.image import imread, imsave
from PyQt6.QtGui import QImage


def qimage_to_array(image: QImage) -> np.ndarray:
    rgb_image = image.convertToFormat(QImage.Format.Format_RGB32)
    width = rgb_image.width()
    height = rgb_image.height()
    ptr = rgb_image.bits()
    ptr.setsize(height * width * 4)
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, width, 4))
    return arr[:, :, [2, 1, 0]].astype(np.int32)


def array_to_qimage(arr: np.ndarray) -> QImage:
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    height, width, _ = clipped.shape
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, 0] = clipped[:, :, 2]
    bgra[:, :, 1] = clipped[:, :, 1]
    bgra[:, :, 2] = clipped[:, :, 0]
    bgra[:, :, 3] = 255
    image = QImage(bgra.data, width, height, width * 4, QImage.Format.Format_RGB32)
    return image.copy()


def load_image_array(path: str | Path) -> np.ndarray:
    arr = imread(str(path))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]

    if np.issubdtype(arr.dtype, np.floating):
        arr = (arr * 255.0).round()
    return np.clip(arr, 0, 255).astype(np.int32)


def save_image_array(path: str | Path, arr: np.ndarray) -> None:
    clipped = np.clip(arr, 0, 255).astype(np.uint8)
    imsave(str(path), clipped)
