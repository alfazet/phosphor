from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PyQt6 import uic
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QActionGroup, QImageWriter, QKeySequence, QPixmap
from PyQt6.QtWidgets import QFileDialog, QMainWindow, QMessageBox

from ..filters import FilterSpec, get_filters
from ..filters.gpu import gpu_status_message, is_gpu_available
from ..image_io import array_to_qimage, qimage_to_array
from .comparison_view import ComparisonView
from .param_dialog import FilterParamDialog
from .worker import FilterWorker

_UI_PATH = Path(__file__).resolve().parent.parent / "window.ui"
_SAVE_FILTERS = "PNG (*.png);;JPEG (*.jpg *.jpeg);;Bitmap (*.bmp)"
_FILTER_EXT_MAP = (
    ("JPEG", ".jpg"),
    ("Bitmap", ".bmp"),
    ("PNG", ".png"),
)


def save_pixmap(
    pixmap: QPixmap,
    filename: str | Path,
    selected_filter: str = "",
) -> tuple[Path, str | None]:
    target = Path(filename)
    if not target.suffix:
        ext = ".png"
        for keyword, candidate_ext in _FILTER_EXT_MAP:
            if keyword.lower() in selected_filter.lower():
                ext = candidate_ext
                break
        target = target.with_suffix(ext)

    writer = QImageWriter(str(target))
    if writer.write(pixmap.toImage()):
        return target, None
    return target, writer.errorString() or "Unknown error"


class DenoiseMainWindow:
    def __init__(self) -> None:
        self.window: QMainWindow = uic.loadUi(str(_UI_PATH))
        self.window.setWindowTitle("Phosphor denoiser")

        self._before_array: np.ndarray | None = None
        self._source_path: Path | None = None
        self._last_params: dict[str, dict[str, Any]] = {}
        self._latest_request_id: int = 0
        self._active_workers: set[FilterWorker] = set()
        self._active_param_dialog: FilterParamDialog | None = None
        self._gpu_ready: bool = is_gpu_available()

        self.comparison = ComparisonView(
            self.window.left_image,
            self.window.right_image,
            parent=self.window.centralwidget,
        )
        self._mount_comparison_view()
        self._build_menus()

        self.comparison.openRequested.connect(self.open_file)
        self.window.actionOpen.setShortcut(QKeySequence("Ctrl+O"))
        self.window.actionOpen.triggered.connect(self.open_file)
        self.window.actionSave.setShortcut(QKeySequence("Ctrl+S"))
        self.window.actionSave.triggered.connect(self.save_file)

        self._set_image_loaded(False)
        self.window.statusbar.showMessage(gpu_status_message(), 5000)

    def _mount_comparison_view(self) -> None:
        layout = self.window.centralwidget.layout()
        while layout.count():
            item = layout.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(None)
            elif item.layout() is not None:
                item.layout().setParent(None)
        layout.addWidget(self.comparison)

    def _build_menus(self) -> None:
        menubar = self.window.menubar

        self._unload_action = QAction("Unload Image", self.window)
        self._unload_action.setShortcut(QKeySequence("Ctrl+W"))
        self._unload_action.triggered.connect(self.unload_file)
        self.window.menuFile.addAction(self._unload_action)

        self._cpu_menu = menubar.addMenu("CPU Algorithms")
        for spec in get_filters("cpu"):
            self._add_filter_action(self._cpu_menu, spec)

        self._gpu_menu = menubar.addMenu("GPU Algorithms")
        if not self._gpu_ready:
            self._gpu_menu.setToolTip(gpu_status_message())
        for spec in get_filters("gpu"):
            action = self._add_filter_action(self._gpu_menu, spec)
            action.setEnabled(self._gpu_ready)

        self._view_menu = menubar.addMenu("View")
        view_group = QActionGroup(self.window)
        view_group.setExclusive(True)

        side_action = QAction("Side-by-Side (Before | After)", self.window, checkable=True)
        side_action.setChecked(True)
        side_action.setShortcut(QKeySequence("Ctrl+1"))
        side_action.triggered.connect(
            lambda: self.comparison.set_mode(ComparisonView.MODE_SIDE_BY_SIDE)
        )

        split_action = QAction("Split Slider (Left / Right)", self.window, checkable=True)
        split_action.setShortcut(QKeySequence("Ctrl+2"))
        split_action.triggered.connect(
            lambda: self.comparison.set_mode(ComparisonView.MODE_SPLIT_SLIDER)
        )

        view_group.addAction(side_action)
        view_group.addAction(split_action)
        self._view_menu.addAction(side_action)
        self._view_menu.addAction(split_action)

    def _set_image_loaded(self, loaded: bool) -> None:
        self.window.actionSave.setEnabled(loaded)
        self._unload_action.setVisible(loaded)
        self._unload_action.setEnabled(loaded)
        self._cpu_menu.setEnabled(loaded)
        self._gpu_menu.setEnabled(loaded and self._gpu_ready)
        self._view_menu.setEnabled(loaded)

    def _add_filter_action(self, menu, spec: FilterSpec) -> QAction:
        action = QAction(spec.name, self.window)
        if spec.description:
            action.setStatusTip(spec.description)
        action.triggered.connect(lambda _checked=False, s=spec: self._trigger_filter(s))
        menu.addAction(action)
        return action

    def load_pixmap(self, pixmap: QPixmap, label: str = "image") -> None:
        self._dismiss_active_dialog(restore_previous=False)
        self._latest_request_id += 1
        self._before_array = qimage_to_array(pixmap.toImage())
        self.comparison.set_before(pixmap)
        self.comparison.set_after(None)
        self._set_image_loaded(True)
        self.window.statusbar.showMessage(
            f"Loaded {label} ({pixmap.width()}×{pixmap.height()})",
            4000,
        )

    def open_file(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self.window,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not filename:
            return

        pixmap = QPixmap(filename)
        if pixmap.isNull():
            QMessageBox.warning(self.window, "Open Failed", f"Could not load image:\n{filename}")
            return

        self._source_path = Path(filename)
        self.load_pixmap(pixmap, self._source_path.name)

    def unload_file(self) -> None:
        self._dismiss_active_dialog(restore_previous=False)
        self._latest_request_id += 1
        self.window.unsetCursor()
        self._before_array = None
        self._source_path = None
        self.comparison.clear()
        self._set_image_loaded(False)
        self.window.statusbar.showMessage("Image unloaded.", 3000)

    def _pixmap_to_save(self) -> tuple[QPixmap | None, bool]:
        after = self.comparison.after_pixmap()
        if after is not None and not after.isNull():
            return after, True
        before = self.comparison.before_pixmap()
        if before is not None and not before.isNull():
            return before, False
        return None, False

    def save_file(self) -> None:
        pixmap, is_processed = self._pixmap_to_save()
        if pixmap is None:
            self.window.statusbar.showMessage("No image to save.", 3000)
            return

        suggested_path = ""
        if self._source_path is not None:
            suffix_name = (
                f"{self._source_path.stem}_denoised.png"
                if is_processed
                else f"{self._source_path.stem}.png"
            )
            suggested_path = str(self._source_path.with_name(suffix_name))

        filename, selected_filter = QFileDialog.getSaveFileName(
            self.window,
            "Save Image",
            suggested_path,
            _SAVE_FILTERS,
        )
        if not filename:
            return

        saved_path, error = save_pixmap(pixmap, filename, selected_filter)
        if error is None:
            self.window.statusbar.showMessage(f"Saved {saved_path.name}", 4000)
        else:
            QMessageBox.warning(
                self.window,
                "Save Failed",
                f"Could not save image:\n{saved_path}\n\n{error}",
            )

    def _dismiss_active_dialog(self, *, restore_previous: bool) -> None:
        dialog = self._active_param_dialog
        if dialog is None:
            return
        self._active_param_dialog = None
        if restore_previous:
            dialog.reject()
        else:
            dialog.blockSignals(True)
            dialog.close()
            dialog.deleteLater()

    def _trigger_filter(self, spec: FilterSpec) -> None:
        if self._before_array is None:
            self.window.statusbar.showMessage("Open an image first (File → Open).", 3000)
            return

        self._dismiss_active_dialog(restore_previous=True)

        if not spec.params:
            self._run_filter_async(spec, {})
            return

        previous_after = self.comparison.after_pixmap()
        last_previewed: dict[str, Any] | None = None

        dialog = FilterParamDialog(
            spec,
            initial_values=self._last_params.get(spec.id),
            parent=self.window,
        )
        self._active_param_dialog = dialog

        def on_preview(params: dict[str, Any]) -> None:
            nonlocal last_previewed
            last_previewed = dict(params)
            self._run_filter_async(spec, params)

        def on_accepted() -> None:
            if self._active_param_dialog is dialog:
                self._active_param_dialog = None
            chosen = dialog.values()
            self._last_params[spec.id] = dict(chosen)
            if not (dialog.live_preview_enabled() and last_previewed == chosen):
                self._run_filter_async(spec, chosen)
            dialog.deleteLater()

        def on_rejected() -> None:
            if self._active_param_dialog is dialog:
                self._active_param_dialog = None
            self._latest_request_id += 1
            self.comparison.set_after(previous_after)
            self.window.unsetCursor()
            self.window.statusbar.showMessage("Filter cancelled.", 2000)
            dialog.deleteLater()

        dialog.preview_requested.connect(on_preview)
        dialog.accepted.connect(on_accepted)
        dialog.rejected.connect(on_rejected)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _run_filter_async(self, spec: FilterSpec, kwargs: dict[str, Any]) -> None:
        if self._before_array is None:
            return

        self._latest_request_id += 1
        req_id = self._latest_request_id
        self.window.setCursor(Qt.CursorShape.WaitCursor)
        self.window.statusbar.showMessage(f"Running {spec.name} ({spec.backend.upper()})...")

        worker = FilterWorker(
            req_id,
            spec.func,
            self._before_array,
            kwargs,
            parent=self.window,
        )
        self._active_workers.add(worker)
        worker.succeeded.connect(
            lambda rid, result, elapsed, s=spec: self._on_worker_succeeded(rid, result, elapsed, s)
        )
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def _on_worker_succeeded(
        self,
        request_id: int,
        result: np.ndarray,
        elapsed: float,
        spec: FilterSpec,
    ) -> None:
        if request_id != self._latest_request_id:
            return
        self.window.unsetCursor()
        pixmap = QPixmap.fromImage(array_to_qimage(result))
        self.comparison.set_after(pixmap)
        self.window.statusbar.showMessage(
            f"{spec.name} ({spec.backend.upper()}) finished in {elapsed * 1000:.1f} ms",
            5000,
        )

    def _on_worker_failed(self, request_id: int, error: str) -> None:
        if request_id != self._latest_request_id:
            return
        self.window.unsetCursor()
        self.window.statusbar.showMessage(f"Filter failed: {error}", 5000)
        QMessageBox.warning(self.window, "Filter Error", error)

    def _cleanup_worker(self, worker: FilterWorker) -> None:
        self._active_workers.discard(worker)
        worker.deleteLater()

    def show(self) -> None:
        self.window.show()
