from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class FilterWorker(QThread):
    succeeded = pyqtSignal(int, object, float)
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        request_id: int,
        func: Callable[..., np.ndarray],
        arr: np.ndarray,
        kwargs: dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.request_id = request_id
        self._func = func
        self._arr = arr
        self._kwargs = dict(kwargs)

    def run(self) -> None:
        start = time.perf_counter()
        try:
            result = self._func(self._arr, **self._kwargs)
        except Exception as exc:
            self.failed.emit(self.request_id, str(exc))
            return
        elapsed = time.perf_counter() - start
        self.succeeded.emit(self.request_id, result, elapsed)
