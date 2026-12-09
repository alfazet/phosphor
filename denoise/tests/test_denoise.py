from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QEventLoop, QPoint, QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QSlider, QSpinBox

from denoise.filters import (
    IntParam,
    get_filter,
    get_filters,
    register_filter,
)
from denoise.filters.cpu import gaussian_filter, mean_filter, median_filter
from denoise.filters.gpu import (
    MAX_RADIUS,
    gaussian_filter_gpu,
    is_gpu_available,
    mean_filter_gpu,
    median_filter_gpu,
)
from denoise.image_io import array_to_qimage, load_image_array, qimage_to_array, save_image_array
from denoise.ui.comparison_view import ComparisonView
from denoise.ui.main_window import DenoiseMainWindow, save_pixmap
from denoise.ui.param_dialog import FilterParamDialog


_QAPP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _QAPP
    app = QApplication.instance()
    if app is None:
        _QAPP = QApplication([])
        return _QAPP
    assert isinstance(app, QApplication)
    return app


class RegistryTests(unittest.TestCase):
    def test_cpu_and_gpu_filters_are_separated(self) -> None:
        cpu_names = [f.name for f in get_filters("cpu")]
        gpu_names = [f.name for f in get_filters("gpu")]
        self.assertEqual(cpu_names, ["Mean", "Median", "Gaussian"])
        self.assertEqual(gpu_names, ["Mean", "Median", "Gaussian"])

    def test_register_custom_filter_is_discovered(self) -> None:
        @register_filter(
            name="Identity Test",
            backend="cpu",
            params=(IntParam("k", "Radius", min=1, max=5, default=1),),
            filter_id="cpu._test_identity",
        )
        def _identity(arr: np.ndarray, k: int = 1) -> np.ndarray:
            return arr.astype(np.float64)

        try:
            spec = get_filter("cpu._test_identity")
            self.assertEqual(spec.name, "Identity Test")
            self.assertEqual(spec.default_kwargs(), {"k": 1})
            self.assertIn(spec, get_filters("cpu"))
        finally:
            from denoise.filters import registry

            registry._REGISTRY.pop("cpu._test_identity", None)


class CpuFilterTests(unittest.TestCase):
    def test_constant_image_preserved(self) -> None:
        img = np.full((24, 30, 3), 123, dtype=np.int32)
        for fn in (mean_filter, median_filter, gaussian_filter):
            for k in (0, 1, 2):
                out = fn(img, k=k)
                self.assertEqual(out.shape, img.shape)
                np.testing.assert_allclose(out, 123.0, atol=1e-6)

    def test_median_removes_single_impulse_and_handles_large_radius(self) -> None:
        img = np.full((25, 25, 3), 40, dtype=np.int32)
        img[12, 12] = [255, 255, 255]
        out = median_filter(img, k=1)
        np.testing.assert_allclose(out[12, 12], [40.0, 40.0, 40.0])
        out_large = median_filter(img, k=10)
        self.assertEqual(out_large.shape, img.shape)
        np.testing.assert_allclose(out_large, 40.0, atol=1e-6)


class GpuFilterTests(unittest.TestCase):
    def test_cl_files_exist_on_disk(self) -> None:
        cl_dir = Path(__file__).resolve().parent.parent / "filters" / "cl"
        for name in ("mean_filter.cl", "median_filter.cl", "weighted_filter.cl"):
            self.assertTrue((cl_dir / name).is_file(), f"Missing {name}")

    def test_median_radius_validation(self) -> None:
        img = np.zeros((8, 8, 3), dtype=np.int32)
        with self.assertRaises(ValueError):
            median_filter_gpu(img, k=MAX_RADIUS + 1)

    @unittest.skipUnless(is_gpu_available(), "No OpenCL device available")
    def test_gpu_filters_match_cpu_on_constant_and_interior(self) -> None:
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=(36, 40, 3), dtype=np.int32)

        const_img = np.full((20, 24, 3), 180, dtype=np.int32)
        for fn in (mean_filter_gpu, median_filter_gpu, gaussian_filter_gpu):
            out = fn(const_img, k=2)
            np.testing.assert_allclose(out, 180.0, atol=1e-3)

        # Interior region (away from border) should match CPU closely
        for k in (1, 2):
            np.testing.assert_allclose(
                mean_filter_gpu(img, k=k)[k:-k, k:-k],
                mean_filter(img, k=k)[k:-k, k:-k],
                atol=1e-3,
            )
            np.testing.assert_allclose(
                median_filter_gpu(img, k=k)[k:-k, k:-k],
                median_filter(img, k=k)[k:-k, k:-k],
                atol=1e-3,
            )
            np.testing.assert_allclose(
                gaussian_filter_gpu(img, k=k, sd=1.2)[k:-k, k:-k],
                gaussian_filter(img, k=k, sd=1.2)[k:-k, k:-k],
                atol=1e-3,
            )

        # Verify max radius k=10 works on GPU median without overflowing MAX_WINDOW
        out_k10 = median_filter_gpu(img, k=MAX_RADIUS)
        self.assertEqual(out_k10.shape, img.shape)
        np.testing.assert_allclose(
            out_k10[MAX_RADIUS:-MAX_RADIUS, MAX_RADIUS:-MAX_RADIUS],
            median_filter(img, k=MAX_RADIUS)[MAX_RADIUS:-MAX_RADIUS, MAX_RADIUS:-MAX_RADIUS],
            atol=1e-3,
        )


class ImageIoTests(unittest.TestCase):
    def test_qimage_round_trip(self) -> None:
        _ensure_qapp()
        rng = np.random.default_rng(7)
        arr = rng.integers(0, 256, size=(16, 20, 3), dtype=np.int32)
        qimg = array_to_qimage(arr)
        self.assertEqual(qimg.width(), 20)
        self.assertEqual(qimg.height(), 16)
        restored = qimage_to_array(qimg)
        np.testing.assert_array_equal(restored, arr)


class UiAndCliTests(unittest.TestCase):
    def test_param_dialog_sliders_and_values(self) -> None:
        _ensure_qapp()
        spec = get_filter("cpu.gaussian")
        dialog = FilterParamDialog(spec)
        self.assertFalse(dialog.isModal())
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.NonModal)
        sliders = dialog.findChildren(QSlider)
        spins = dialog.findChildren(QSpinBox)
        self.assertEqual(len(sliders), 2)
        self.assertEqual(len(spins), 1)

        sliders[0].setValue(4)
        self.assertEqual(spins[0].value(), 4)
        sliders[1].setValue(25)  # 2.5 with step 0.1
        vals = dialog.values()
        self.assertEqual(vals["k"], 4)
        self.assertAlmostEqual(vals["sd"], 2.5, places=2)

    def test_non_modal_filter_dialog_live_preview_and_cancel_restore(self) -> None:
        _ensure_qapp()
        ctrl = DenoiseMainWindow()
        img = np.full((24, 24, 3), 100, dtype=np.int32)
        ctrl.load_pixmap(QPixmap.fromImage(array_to_qimage(img)), "sample.png")

        ctrl._trigger_filter(get_filter("cpu.mean"))
        dialog = ctrl._active_param_dialog
        self.assertIsNotNone(dialog)
        assert dialog is not None
        self.assertFalse(dialog.isModal())
        self.assertEqual(dialog.windowModality(), Qt.WindowModality.NonModal)

        # Trigger live preview and wait for worker completion
        dialog.preview_requested.emit({"k": 2})
        loop = QEventLoop()
        QTimer.singleShot(50, loop.quit)
        while ctrl._active_workers:
            loop.exec()
            QTimer.singleShot(50, loop.quit)
        self.assertIsNotNone(ctrl.comparison.after_pixmap())

        # Rejecting restores the prior (unprocessed) state
        dialog.reject()
        self.assertIsNone(ctrl._active_param_dialog)
        self.assertIsNone(ctrl.comparison.after_pixmap())

    def test_two_state_menu_locking_empty_prompt_and_unload(self) -> None:
        _ensure_qapp()
        ctrl = DenoiseMainWindow()

        # State 1: no image loaded
        self.assertEqual(ctrl.window.actionOpen.shortcut().toString(), "Ctrl+O")
        self.assertEqual(ctrl.window.actionSave.shortcut().toString(), "Ctrl+S")
        self.assertFalse(ctrl.window.actionSave.isEnabled())
        self.assertFalse(ctrl._unload_action.isVisible())
        self.assertFalse(ctrl._cpu_menu.isEnabled())
        self.assertFalse(ctrl._gpu_menu.isEnabled())
        self.assertFalse(ctrl._view_menu.isEnabled())
        self.assertIs(ctrl.comparison._stack.currentWidget(), ctrl.comparison.empty_label)

        # Clicking the empty prompt label emits openRequested (disconnect modal dialog for headless test)
        ctrl.comparison.openRequested.disconnect(ctrl.open_file)
        clicks: list[bool] = []
        ctrl.comparison.openRequested.connect(lambda: clicks.append(True))
        ctrl.comparison.empty_label.clicked.emit()
        self.assertEqual(clicks, [True])

        # State 2: image loaded
        img = np.full((32, 48, 3), 90, dtype=np.int32)
        ctrl.load_pixmap(QPixmap.fromImage(array_to_qimage(img)), "test.png")
        self.assertTrue(ctrl.window.actionSave.isEnabled())
        self.assertTrue(ctrl._unload_action.isVisible())
        self.assertTrue(ctrl._unload_action.isEnabled())
        self.assertTrue(ctrl._cpu_menu.isEnabled())
        self.assertEqual(ctrl._gpu_menu.isEnabled(), is_gpu_available())
        self.assertTrue(ctrl._view_menu.isEnabled())
        self.assertIsNot(ctrl.comparison._stack.currentWidget(), ctrl.comparison.empty_label)

        # Unload returns to clean initial state
        ctrl.unload_file()
        self.assertIsNone(ctrl.comparison.before_pixmap())
        self.assertIsNone(ctrl.comparison.after_pixmap())
        self.assertFalse(ctrl.window.actionSave.isEnabled())
        self.assertFalse(ctrl._unload_action.isVisible())
        self.assertFalse(ctrl._cpu_menu.isEnabled())
        self.assertFalse(ctrl._gpu_menu.isEnabled())
        self.assertFalse(ctrl._view_menu.isEnabled())
        self.assertIs(ctrl.comparison._stack.currentWidget(), ctrl.comparison.empty_label)

    def test_main_window_menus_view_switch_and_worker(self) -> None:
        _ensure_qapp()
        ctrl = DenoiseMainWindow()
        menu_titles = [act.text() for act in ctrl.window.menubar.actions()]
        self.assertIn("CPU Algorithms", menu_titles)
        self.assertIn("GPU Algorithms", menu_titles)
        self.assertIn("View", menu_titles)

        img = np.full((32, 48, 3), 90, dtype=np.int32)
        ctrl.load_pixmap(QPixmap.fromImage(array_to_qimage(img)), "test.png")

        # Side-by-side view shows original in both halves with unprocessed right label
        self.assertEqual(ctrl.comparison.left_title_label.text(), "Before")
        self.assertEqual(ctrl.comparison.right_title_label.text(), "After")
        self.assertFalse(ctrl.window.right_image.pixmap().isNull())
        self.assertIsNone(ctrl.comparison.after_pixmap())

        # Switch to split slider mode and verify split ratio updates
        ctrl.comparison.set_mode(ComparisonView.MODE_SPLIT_SLIDER)
        self.assertEqual(ctrl.comparison.mode(), ComparisonView.MODE_SPLIT_SLIDER)
        ctrl.comparison._split_pane.slider.setValue(250)
        self.assertAlmostEqual(ctrl.comparison._split_pane.canvas.split_ratio(), 0.25, places=2)

        # Paint event smoke check
        ctrl.comparison.resize(400, 300)
        ctrl.comparison.grab()

        # Run a CPU filter via background worker and wait for event loop completion
        loop = QEventLoop()
        ctrl._run_filter_async(get_filter("cpu.mean"), {"k": 1})
        QTimer.singleShot(50, loop.quit)
        while ctrl._active_workers:
            loop.exec()
            QTimer.singleShot(50, loop.quit)

        self.assertIsNotNone(ctrl.comparison.after_pixmap())
        self.assertFalse(ctrl.comparison.after_pixmap().isNull())
        self.assertEqual(ctrl.comparison.right_title_label.text(), "After")

    def test_save_pixmap_appends_missing_extension_and_reports_errors(self) -> None:
        _ensure_qapp()
        arr = np.full((12, 16, 3), 140, dtype=np.int32)
        pixmap = QPixmap.fromImage(array_to_qimage(arr))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            saved_png, err_png = save_pixmap(pixmap, tmp_path / "no_ext", "PNG (*.png)")
            self.assertIsNone(err_png)
            self.assertEqual(saved_png, tmp_path / "no_ext.png")
            self.assertTrue(saved_png.is_file())

            saved_jpg, err_jpg = save_pixmap(pixmap, tmp_path / "photo", "JPEG (*.jpg *.jpeg)")
            self.assertIsNone(err_jpg)
            self.assertEqual(saved_jpg, tmp_path / "photo.jpg")
            self.assertTrue(saved_jpg.is_file())

            saved_bmp, err_bmp = save_pixmap(pixmap, tmp_path / "explicit.bmp", "PNG (*.png)")
            self.assertIsNone(err_bmp)
            self.assertEqual(saved_bmp, tmp_path / "explicit.bmp")
            self.assertTrue(saved_bmp.is_file())

            _, err_bad = save_pixmap(pixmap, tmp_path / "missing_dir" / "bad.png", "PNG (*.png)")
            self.assertIsNotNone(err_bad)

    def test_save_file_saves_unprocessed_image_when_no_filter_applied(self) -> None:
        _ensure_qapp()
        ctrl = DenoiseMainWindow()
        arr = np.full((12, 16, 3), 75, dtype=np.int32)
        ctrl.load_pixmap(QPixmap.fromImage(array_to_qimage(arr)), "raw.png")
        self.assertIsNone(ctrl.comparison.after_pixmap())

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "unprocessed_copy"
            with patch(
                "denoise.ui.main_window.QFileDialog.getSaveFileName",
                return_value=(str(out_path), "PNG (*.png)"),
            ):
                ctrl.save_file()

            saved_file = out_path.with_suffix(".png")
            self.assertTrue(saved_file.is_file())
            loaded = load_image_array(saved_file)
            np.testing.assert_array_equal(loaded, arr)

    def test_cli_batch_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_path = tmp_path / "input.png"
            out_dir = tmp_path / "out"
            arr = np.full((12, 16, 3), 110, dtype=np.uint8)
            save_image_array(in_path, arr)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "denoise",
                    str(in_path),
                    "--backend",
                    "cpu",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(Path(__file__).resolve().parent.parent.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            for name in ("Mean_cpu.png", "Median_cpu.png", "Gaussian_cpu.png"):
                out_file = out_dir / name
                self.assertTrue(out_file.is_file(), f"Missing {out_file}")
                loaded = load_image_array(out_file)
                self.assertEqual(loaded.shape, (12, 16, 3))


if __name__ == "__main__":
    unittest.main()
