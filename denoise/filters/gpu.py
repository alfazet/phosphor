from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .kernels import gaussian_kernel_2d
from .registry import FloatParam, radius_param, register_filter

try:
    import pyopencl as cl
except ImportError as exc:
    cl = None
    _PYOPENCL_IMPORT_ERROR: str | None = str(exc)
else:
    _PYOPENCL_IMPORT_ERROR = None

MAX_RADIUS = 10
MAX_WINDOW = (2 * MAX_RADIUS + 1) ** 2
_CL_DIR = Path(__file__).resolve().parent / "cl"
_KERNEL_FILES = ("mean_filter.cl", "median_filter.cl", "weighted_filter.cl")


def _load_kernel_sources() -> str:
    sources = []
    for filename in _KERNEL_FILES:
        path = _CL_DIR / filename
        sources.append(path.read_text(encoding="utf-8"))
    return "\n\n".join(sources)


class OpenCLContext:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._ctx = None
        self._queue = None
        self._kernels: dict[str, object] = {}
        self._device_name: str | None = None
        self._error: str | None = None

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            if cl is None:
                self._error = f"PyOpenCL not installed: {_PYOPENCL_IMPORT_ERROR}"
                return

            try:
                device = self._select_device()
                if device is None:
                    self._error = "No OpenCL platforms or devices found"
                    return
                self._device_name = device.name.strip()
                self._ctx = cl.Context([device])
                self._queue = cl.CommandQueue(self._ctx)
                source = _load_kernel_sources()
                program = cl.Program(self._ctx, source).build(
                    options=[f"-DMAX_WINDOW={MAX_WINDOW}"]
                )
                self._kernels = {
                    "mean_filter": cl.Kernel(program, "mean_filter"),
                    "median_filter": cl.Kernel(program, "median_filter"),
                    "weighted_filter": cl.Kernel(program, "weighted_filter"),
                }
            except Exception as exc:
                self._ctx = None
                self._queue = None
                self._kernels = {}
                self._error = str(exc)

    @staticmethod
    def _select_device():
        platforms = cl.get_platforms()
        for platform in platforms:
            gpu_devices = platform.get_devices(device_type=cl.device_type.GPU)
            if gpu_devices:
                return gpu_devices[0]
        for platform in platforms:
            devices = platform.get_devices()
            if devices:
                return devices[0]
        return None

    def is_available(self) -> bool:
        self._ensure_initialized()
        return self._ctx is not None

    def device_name(self) -> str | None:
        self._ensure_initialized()
        return self._device_name

    def unavailable_reason(self) -> str | None:
        self._ensure_initialized()
        return self._error

    def run_kernel(
        self,
        kernel_name: str,
        arr: np.ndarray,
        k: int,
        extra_buffers: tuple[np.ndarray, ...] = (),
    ) -> np.ndarray:
        self._ensure_initialized()
        if self._ctx is None or self._queue is None:
            raise RuntimeError(f"OpenCL is unavailable: {self._error}")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected an (H, W, 3) array, got shape {arr.shape}")

        h, w, _ = arr.shape
        input_arr = np.ascontiguousarray(arr.astype(np.int32))
        output_arr = np.empty((h, w, 3), dtype=np.float32)

        mf = cl.mem_flags
        with self._lock:
            input_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=input_arr)
            output_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, output_arr.nbytes)
            extra_cl_bufs = [
                cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(buf))
                for buf in extra_buffers
            ]
            try:
                args = [input_buf, output_buf, *extra_cl_bufs, np.int32(w), np.int32(h), np.int32(k)]
                kernel = self._kernels[kernel_name]
                kernel(self._queue, (w, h), None, *args)
                cl.enqueue_copy(self._queue, output_arr, output_buf)
                self._queue.finish()
            finally:
                input_buf.release()
                output_buf.release()
                for buf in extra_cl_bufs:
                    buf.release()

        return output_arr.astype(np.float64)


_OPENCL = OpenCLContext()


def is_gpu_available() -> bool:
    return _OPENCL.is_available()


def gpu_status_message() -> str:
    if _OPENCL.is_available():
        return f"OpenCL device : {_OPENCL.device_name()}"
    return f"No OpenCL device available: {_OPENCL.unavailable_reason()}"


@register_filter(
    name="Mean",
    backend="gpu",
    params=(radius_param(max_radius=MAX_RADIUS, default=1),),
    description="Box mean filter on GPU (OpenCL)",
)
def mean_filter_gpu(arr: np.ndarray, k: int = 1) -> np.ndarray:
    if k < 0:
        raise ValueError(f"Radius k must be non-negative, got {k}")
    if k == 0:
        return arr.astype(np.float64, copy=True)
    return _OPENCL.run_kernel("mean_filter", arr, k)


@register_filter(
    name="Median",
    backend="gpu",
    params=(radius_param(max_radius=MAX_RADIUS, default=1),),
    description="Median filter on GPU (OpenCL)",
)
def median_filter_gpu(arr: np.ndarray, k: int = 1) -> np.ndarray:
    if k < 0 or k > MAX_RADIUS:
        raise ValueError(f"Median filter radius k must be in [0, {MAX_RADIUS}], got {k}")
    if k == 0:
        return arr.astype(np.float64, copy=True)
    return _OPENCL.run_kernel("median_filter", arr, k)


@register_filter(
    name="Gaussian",
    backend="gpu",
    params=(
        radius_param(max_radius=MAX_RADIUS, default=1),
        FloatParam(name="sd", label="Sigma", min=0.2, max=5.0, default=1.0, step=0.1, decimals=2),
    ),
    description="Gaussian blur filter on GPU (OpenCL)",
)
def gaussian_filter_gpu(arr: np.ndarray, k: int = 1, sd: float = 1.0) -> np.ndarray:
    if k == 0:
        return arr.astype(np.float64, copy=True)
    weights = gaussian_kernel_2d(k, sd, dtype=np.float32)
    return _OPENCL.run_kernel("weighted_filter", arr, k, extra_buffers=(weights.ravel(),))

