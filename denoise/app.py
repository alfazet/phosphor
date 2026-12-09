from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from .filters import get_filters
from .filters.gpu import is_gpu_available
from .image_io import load_image_array, save_image_array
from .ui import DenoiseMainWindow


def run_cli(
    image_path: Path,
    *,
    backend: str = "gpu",
    output_dir: Path | None = None,
) -> int:
    arr = load_image_array(image_path)
    target_dir = output_dir or Path.cwd()
    target_dir.mkdir(parents=True, exist_ok=True)

    if backend == "gpu" and not is_gpu_available():
        raise RuntimeError(
            "GPU OpenCL backend is unavailable; re-run with --backend cpu"
        )

    specs = get_filters(None if backend == "all" else backend)  # type: ignore[arg-type]
    for spec in specs:
        if spec.backend == "gpu" and not is_gpu_available():
            continue
        result = spec.func(arr, **spec.default_kwargs())
        out_path = target_dir / f"{spec.name}_{spec.backend}.png"
        save_image_array(out_path, result)
    return 0


def run_gui(argv: Sequence[str]) -> int:
    """Start the PyQt6 denoising GUI."""
    app = QApplication(list(argv))
    controller = DenoiseMainWindow()
    controller.show()
    return app.exec()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments; run batch mode if an image path is given, else start GUI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Phosphor image denoiser")
    parser.add_argument(
        "image", nargs="?", type=Path, help="Optional image path for batch CLI mode"
    )
    parser.add_argument(
        "--backend",
        choices=("gpu", "cpu", "all"),
        default="gpu",
        help="Backend to run in CLI batch mode (default: gpu)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for CLI batch results",
    )
    parsed, qt_args = parser.parse_known_args(args_list)

    if parsed.image is not None:
        return run_cli(
            parsed.image, backend=parsed.backend, output_dir=parsed.output_dir
        )

    return run_gui([sys.argv[0], *qt_args])
