from __future__ import annotations

from typing import Literal

from PyQt6.QtCore import QPoint, QRect, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent, QPen, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

ViewMode = Literal["side_by_side", "split_slider"]


class _SplitWipeCanvas(QWidget):
    splitRatioChanged = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before: QPixmap | None = None
        self._after: QPixmap | None = None
        self._split_ratio: float = 0.5
        self._dragging: bool = False
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(1, 1)

    def set_before(self, pixmap: QPixmap | None) -> None:
        self._before = pixmap
        self.update()

    def set_after(self, pixmap: QPixmap | None) -> None:
        self._after = pixmap
        self.update()

    def split_ratio(self) -> float:
        return self._split_ratio

    def set_split_ratio(self, ratio: float) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        if abs(clamped - self._split_ratio) > 1e-6:
            self._split_ratio = clamped
            self.splitRatioChanged.emit(clamped)
            self.update()

    def _target_rect(self) -> QRect:
        ref = self._before if (self._before and not self._before.isNull()) else self._after
        avail = self.rect().adjusted(4, 4, -4, -4)
        if ref is None or ref.isNull() or avail.width() <= 0 or avail.height() <= 0:
            return avail
        scaled = ref.size().scaled(avail.size(), Qt.AspectRatioMode.KeepAspectRatio)
        x = avail.x() + (avail.width() - scaled.width()) // 2
        y = avail.y() + (avail.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def _split_x(self, target: QRect) -> int:
        return target.left() + int(round(self._split_ratio * target.width()))

    def _update_ratio_from_x(self, x: float) -> None:
        target = self._target_rect()
        if target.width() <= 0:
            return
        self.set_split_ratio((x - target.left()) / target.width())

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._update_ratio_from_x(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._update_ratio_from_x(event.position().x())
            event.accept()
            return

        target = self._target_rect()
        if target.contains(event.position().toPoint()):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), QColor(28, 28, 32))

        has_before = self._before is not None and not self._before.isNull()
        has_after = self._after is not None and not self._after.isNull()
        if not has_before and not has_after:
            painter.setPen(QColor(180, 180, 190))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Open an image (File -> Open) and select a filter to compare.",
            )
            return

        target = self._target_rect()
        split_x = self._split_x(target)

        if has_before and self._before is not None:
            left_clip = QRect(
                target.left(),
                target.top(),
                max(0, split_x - target.left()),
                target.height(),
            )
            if left_clip.width() > 0:
                painter.save()
                painter.setClipRect(left_clip)
                painter.drawPixmap(target, self._before)
                painter.restore()

        right_width = max(0, target.right() - split_x + 1)
        if right_width > 0:
            right_clip = QRect(split_x, target.top(), right_width, target.height())
            painter.save()
            painter.setClipRect(right_clip)
            if has_after and self._after is not None:
                painter.drawPixmap(target, self._after)
            elif has_before and self._before is not None:
                painter.drawPixmap(target, self._before)
            painter.restore()

        painter.setPen(QPen(QColor(0, 0, 0, 180), 4))
        painter.drawLine(split_x, target.top(), split_x, target.bottom())
        painter.setPen(QPen(QColor(255, 255, 255, 240), 2))
        painter.drawLine(split_x, target.top(), split_x, target.bottom())

        center = QPoint(split_x, target.center().y())
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.setPen(QPen(QColor(30, 30, 35, 220), 1.5))
        painter.drawEllipse(center, 12, 12)
        painter.setPen(QPen(QColor(30, 30, 35), 1.5))
        painter.drawText(
            QRect(center.x() - 12, center.y() - 10, 24, 20),
            Qt.AlignmentFlag.AlignCenter,
            "<>",
        )

        self._draw_badge(painter, target.topLeft() + QPoint(10, 10), "Before", align_right=False)
        after_text = "After" if has_after else "After (unprocessed)"
        self._draw_badge(painter, target.topRight() + QPoint(-10, 10), after_text, align_right=True)

    @staticmethod
    def _draw_badge(painter: QPainter, anchor: QPoint, text: str, *, align_right: bool) -> None:
        font = QFont(painter.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        rect = metrics.boundingRect(text).adjusted(-8, -4, 8, 4)
        if align_right:
            rect.moveTopRight(anchor)
        else:
            rect.moveTopLeft(anchor)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor(245, 245, 245))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


class _SplitSliderPane(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.canvas = _SplitWipeCanvas(self)
        layout.addWidget(self.canvas, stretch=1)

        controls = QHBoxLayout()
        controls.setContentsMargins(8, 0, 8, 4)
        controls.addWidget(QLabel("Before", self))

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, 1000)
        self.slider.setValue(500)
        controls.addWidget(self.slider, stretch=1)
        controls.addWidget(QLabel("After", self))
        layout.addLayout(controls)

        self.slider.valueChanged.connect(
            lambda v: self.canvas.set_split_ratio(v / 1000.0)
        )
        self.canvas.splitRatioChanged.connect(self._sync_slider)

    def _sync_slider(self, ratio: float) -> None:
        with QSignalBlocker(self.slider):
            self.slider.setValue(int(round(ratio * 1000)))


class _EmptyPromptLabel(QLabel):
    clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            "No image loaded.\nClick here to load an image (File → Open)",
            parent,
        )
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setWordWrap(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setObjectName("empty_prompt_label")
        self.setStyleSheet(
            """
            QLabel#empty_prompt_label {
                color: #b8bcc8;
                font-size: 15px;
                border: 2px dashed #4a4f5e;
                border-radius: 10px;
                margin: 24px;
                padding: 32px;
                background-color: rgba(255, 255, 255, 0.03);
            }
            QLabel#empty_prompt_label:hover {
                color: #ffffff;
                border-color: #7a9cff;
                background-color: rgba(122, 156, 255, 0.08);
            }
            """
        )

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class ComparisonView(QWidget):
    openRequested = pyqtSignal()

    MODE_SIDE_BY_SIDE: ViewMode = "side_by_side"
    MODE_SPLIT_SLIDER: ViewMode = "split_slider"

    _PAGE_EMPTY = 0
    _PAGE_SIDE_BY_SIDE = 1
    _PAGE_SPLIT_SLIDER = 2

    def __init__(
        self,
        left_label: QLabel,
        right_label: QLabel,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._before_pixmap: QPixmap | None = None
        self._after_pixmap: QPixmap | None = None
        self._mode: ViewMode = self.MODE_SIDE_BY_SIDE

        self._left_label = left_label
        self._right_label = right_label

        self._stack = QStackedWidget(self)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self._stack)

        # Page 0: Clickable empty-state prompt
        self.empty_label = _EmptyPromptLabel(self._stack)
        self.empty_label.clicked.connect(self.openRequested.emit)
        self._stack.addWidget(self.empty_label)

        # Page 1: Side-by-side view preserving left_image / right_image QLabels
        side_page = QWidget(self._stack)
        side_layout = QHBoxLayout(side_page)
        side_layout.setContentsMargins(0, 0, 0, 0)
        left_box, self.left_title_label = self._wrap_labeled_box("Before", self._left_label, side_page)
        right_box, self.right_title_label = self._wrap_labeled_box(
            "After (unprocessed)", self._right_label, side_page
        )
        side_layout.addWidget(left_box, stretch=1)
        side_layout.addWidget(right_box, stretch=1)
        self._stack.addWidget(side_page)

        # Page 2: Interactive left-right split slider view
        self._split_pane = _SplitSliderPane(self._stack)
        self._stack.addWidget(self._split_pane)

        self._sync_visible_page()

    @staticmethod
    def _wrap_labeled_box(title: str, image_label: QLabel, parent: QWidget) -> tuple[QWidget, QLabel]:
        box = QWidget(parent)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        caption = QLabel(title, box)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QFont(caption.font())
        font.setBold(True)
        caption.setFont(font)

        layout.addWidget(caption)
        layout.addWidget(image_label, stretch=1)
        return box, caption

    def _has_image(self) -> bool:
        return self._before_pixmap is not None and not self._before_pixmap.isNull()

    def _sync_visible_page(self) -> None:
        if not self._has_image():
            self._stack.setCurrentIndex(self._PAGE_EMPTY)
        elif self._mode == self.MODE_SIDE_BY_SIDE:
            self._stack.setCurrentIndex(self._PAGE_SIDE_BY_SIDE)
        else:
            self._stack.setCurrentIndex(self._PAGE_SPLIT_SLIDER)

    def _sync_right_box(self) -> None:
        has_after = self._after_pixmap is not None and not self._after_pixmap.isNull()
        has_before = self._before_pixmap is not None and not self._before_pixmap.isNull()
        if has_after and self._after_pixmap is not None:
            self._right_label.setPixmap(self._after_pixmap)
            self.right_title_label.setText("After")
        elif has_before and self._before_pixmap is not None:
            self._right_label.setPixmap(self._before_pixmap)
            self.right_title_label.setText("After (unprocessed)")
        else:
            self._right_label.clear()
            self.right_title_label.setText("After (unprocessed)")

    def set_before(self, pixmap: QPixmap | None) -> None:
        self._before_pixmap = pixmap
        if pixmap is not None and not pixmap.isNull():
            self._left_label.setPixmap(pixmap)
        else:
            self._left_label.clear()
        self._sync_right_box()
        self._split_pane.canvas.set_before(pixmap)
        self._sync_visible_page()

    def set_after(self, pixmap: QPixmap | None) -> None:
        self._after_pixmap = pixmap
        self._sync_right_box()
        self._split_pane.canvas.set_after(pixmap)

    def clear(self) -> None:
        self.set_after(None)
        self.set_before(None)

    def before_pixmap(self) -> QPixmap | None:
        return self._before_pixmap

    def after_pixmap(self) -> QPixmap | None:
        return self._after_pixmap

    def mode(self) -> ViewMode:
        return self._mode

    def set_mode(self, mode: ViewMode) -> None:
        if mode not in (self.MODE_SIDE_BY_SIDE, self.MODE_SPLIT_SLIDER):
            raise ValueError(f"Unknown comparison view mode: {mode!r}")
        self._mode = mode
        self._sync_visible_page()

