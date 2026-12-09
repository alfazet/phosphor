from __future__ import annotations

from typing import Any

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..filters.registry import FilterSpec, FloatParam, IntParam, ParamSpec


class FilterParamDialog(QDialog):
    """Non-modal parameter dialog with synced sliders, spinboxes, and optional live preview."""

    preview_requested = pyqtSignal(dict)

    def __init__(
        self,
        spec: FilterSpec,
        initial_values: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self._spec = spec
        self._getters: dict[str, Any] = {}

        backend_label = spec.backend.upper()
        self.setWindowTitle(f"{spec.name} ({backend_label})")
        self.setMinimumWidth(380)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._emit_preview)

        root = QVBoxLayout(self)
        if spec.description:
            desc_label = QLabel(spec.description, self)
            desc_label.setWordWrap(True)
            root.addWidget(desc_label)

        form = QFormLayout()
        root.addLayout(form)

        defaults = spec.default_kwargs()
        if initial_values:
            defaults.update(initial_values)

        for param in spec.params:
            row_widget, getter = self._build_param_row(param, defaults[param.name])
            self._getters[param.name] = getter
            form.addRow(f"{param.label}:", row_widget)

        self._live_checkbox = QCheckBox("Live preview", self)
        self._live_checkbox.toggled.connect(self._on_live_toggled)
        root.addWidget(self._live_checkbox)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setText("Apply")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _build_param_row(
        self, param: ParamSpec, initial: int | float
    ) -> tuple[QWidget, Any]:
        container = QWidget(self)
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)

        slider = QSlider(Qt.Orientation.Horizontal, container)
        layout.addWidget(slider, stretch=1)

        if isinstance(param, IntParam):
            slider.setRange(param.min, param.max)
            slider.setSingleStep(param.step)
            slider.setValue(int(initial))

            spin = QSpinBox(container)
            spin.setRange(param.min, param.max)
            spin.setSingleStep(param.step)
            spin.setValue(int(initial))
            layout.addWidget(spin)

            readout = (
                QLabel(param.format_value(int(initial)), container)
                if param.format_fn
                else None
            )
            if readout is not None:
                readout.setMinimumWidth(72)
                layout.addWidget(readout)

            def on_slider_changed(val: int) -> None:
                with QSignalBlocker(spin):
                    spin.setValue(val)
                if readout is not None:
                    readout.setText(param.format_value(val))
                self._schedule_preview()

            def on_spin_changed(val: int) -> None:
                with QSignalBlocker(slider):
                    slider.setValue(val)
                if readout is not None:
                    readout.setText(param.format_value(val))
                self._schedule_preview()

            slider.valueChanged.connect(on_slider_changed)
            spin.valueChanged.connect(on_spin_changed)
            return container, spin.value

        if isinstance(param, FloatParam):
            scale = max(1, round(1.0 / param.step))
            min_ticks = round(param.min * scale)
            max_ticks = round(param.max * scale)
            init_ticks = round(float(initial) * scale)

            slider.setRange(min_ticks, max_ticks)
            slider.setSingleStep(1)
            slider.setValue(init_ticks)

            spin = QDoubleSpinBox(container)
            spin.setRange(param.min, param.max)
            spin.setSingleStep(param.step)
            spin.setDecimals(param.decimals)
            spin.setValue(float(initial))
            layout.addWidget(spin)

            def on_slider_changed(ticks: int) -> None:
                val = round(ticks / scale, param.decimals)
                with QSignalBlocker(spin):
                    spin.setValue(val)
                self._schedule_preview()

            def on_spin_changed(val: float) -> None:
                ticks = round(val * scale)
                with QSignalBlocker(slider):
                    slider.setValue(ticks)
                self._schedule_preview()

            slider.valueChanged.connect(on_slider_changed)
            spin.valueChanged.connect(on_spin_changed)
            return container, spin.value

        raise TypeError(f"Unsupported parameter spec: {type(param)!r}")

    def _on_live_toggled(self, checked: bool) -> None:
        if checked:
            self._emit_preview()
        else:
            self._preview_timer.stop()

    def _schedule_preview(self) -> None:
        if self._live_checkbox.isChecked():
            self._preview_timer.start()

    def _emit_preview(self) -> None:
        if self._live_checkbox.isChecked():
            self.preview_requested.emit(self.values())

    def live_preview_enabled(self) -> bool:
        return self._live_checkbox.isChecked()

    def values(self) -> dict[str, Any]:
        return {name: getter() for name, getter in self._getters.items()}

    def accept(self) -> None:
        self._preview_timer.stop()
        super().accept()

    def reject(self) -> None:
        self._preview_timer.stop()
        super().reject()
