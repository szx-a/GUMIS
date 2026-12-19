"""图像与 ROI 选择画布（QGraphicsView）。"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

Roi = tuple[int, int, int, int]


class RoiImageCanvas(QGraphicsView):
    """显示图像并支持手动矩形 ROI 选择。

    - 手动模式：左键拖拽框选 ROI；
    - 任意模式：滚轮缩放、右键拖动平移、双击适应窗口；
    - 自动模式：不允许手动框选，可显示自动 ROI 的外接框。
    """

    roiChanged = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setBackgroundBrush(QColor(43, 43, 43))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._image_size = (0, 0)
        self._manual_roi: Roi | None = None
        self._auto_roi: Roi | None = None
        self._mode = "manual"
        self._roi_item: QGraphicsRectItem | None = None
        self._rubber_item: QGraphicsRectItem | None = None
        self._drag_origin: QPointF | None = None
        self._drawing = False
        self._panning = False
        self._pan_start = None
        self._fit_mode = True
        self._set_cursor_for_mode()

    @property
    def manual_roi(self) -> Roi | None:
        return self._manual_roi

    @property
    def auto_roi(self) -> Roi | None:
        return self._auto_roi

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def has_image(self) -> bool:
        return self._pixmap_item is not None

    def set_image(self, image: QImage) -> None:
        """设置要显示的图像；清除已有 ROI 与场景内容。"""
        self._cancel_drawing()
        self._roi_item = None
        self._pixmap_item = None
        self._scene.clear()
        self._image_size = (0, 0)
        self._manual_roi = None
        self._auto_roi = None

        if image is None or image.isNull():
            self._scene.setSceneRect(QRectF())
        else:
            pixmap = QPixmap.fromImage(image)
            self._pixmap_item = self._scene.addPixmap(pixmap)
            self._image_size = (image.width(), image.height())
            self._scene.setSceneRect(QRectF(0, 0, image.width(), image.height()))
            self.fit_to_window()
        self._update_overlay()
        self._set_cursor_for_mode()
        self.viewport().update()

    def set_mode(self, mode: str) -> None:
        if mode not in ("manual", "auto"):
            raise ValueError("mode 只能是 'manual' 或 'auto'")
        self._mode = mode
        self._cancel_drawing()
        self._update_overlay()
        self._set_cursor_for_mode()

    def set_manual_roi(self, rect: Roi | None) -> None:
        self._manual_roi = rect
        if self._mode == "manual":
            self._update_overlay()

    def set_auto_roi(self, rect: Roi | None) -> None:
        self._auto_roi = rect
        if self._mode == "auto":
            self._update_overlay()

    def fit_to_window(self) -> None:
        self._fit_mode = True
        if self._pixmap_item is not None:
            self.resetTransform()
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_mode and self._pixmap_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._pixmap_item is None:
            painter = QPainter(self.viewport())
            painter.setPen(QColor(185, 185, 185))
            painter.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "请打开图像文件（PNG / JPG / TIFF）",
            )
            painter.end()

    def wheelEvent(self, event) -> None:
        if self._pixmap_item is None:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        current_scale = abs(self.transform().m11())
        if 0.01 <= current_scale * factor <= 100.0:
            self._fit_mode = False
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if self._pixmap_item is not None:
            if event.button() == Qt.MouseButton.LeftButton and self._mode == "manual":
                self._cancel_drawing()
                point = self._clamp_scene_point(self.mapToScene(event.position().toPoint()))
                self._drawing = True
                self._drag_origin = point
                self._rubber_item = self._make_rubber_item(point)
                event.accept()
                return
            if event.button() == Qt.MouseButton.RightButton:
                self._panning = True
                self._pan_start = event.position().toPoint()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drawing and self._drag_origin is not None and self._rubber_item is not None:
            point = self._clamp_scene_point(self.mapToScene(event.position().toPoint()))
            self._rubber_item.setRect(QRectF(self._drag_origin, point).normalized())
            event.accept()
            return
        if self._panning and self._pan_start is not None:
            current = event.position().toPoint()
            delta = current - self._pan_start
            self._pan_start = current
            horizontal = self.horizontalScrollBar()
            vertical = self.verticalScrollBar()
            horizontal.setValue(horizontal.value() - delta.x())
            vertical.setValue(vertical.value() - delta.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drawing and event.button() == Qt.MouseButton.LeftButton:
            final_point = self._clamp_scene_point(self.mapToScene(event.position().toPoint()))
            origin = self._drag_origin
            self._cancel_drawing()
            if origin is not None:
                rect = QRectF(origin, final_point).normalized()
                width, height = self._image_size
                x0 = max(0, min(width, int(math.floor(rect.left()))))
                y0 = max(0, min(height, int(math.floor(rect.top()))))
                x1 = max(0, min(width, int(math.ceil(rect.right()))))
                y1 = max(0, min(height, int(math.ceil(rect.bottom()))))
                if x1 > x0 and y1 > y0:
                    self._manual_roi = (x0, y0, x1, y1)
                    self._update_overlay()
                    self.roiChanged.emit(self._manual_roi)
            event.accept()
            return
        if self._panning and event.button() == Qt.MouseButton.RightButton:
            self._panning = False
            self._set_cursor_for_mode()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._cancel_drawing()
            self.fit_to_window()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _set_cursor_for_mode(self) -> None:
        if self._panning:
            return
        if self._mode == "manual" and self._pixmap_item is not None:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _clamp_scene_point(self, point: QPointF) -> QPointF:
        width, height = self._image_size
        return QPointF(
            min(max(point.x(), 0.0), float(width)),
            min(max(point.y(), 0.0), float(height)),
        )

    def _cancel_drawing(self) -> None:
        self._drawing = False
        self._drag_origin = None
        if self._rubber_item is not None:
            self._scene.removeItem(self._rubber_item)
            self._rubber_item = None

    def _make_rubber_item(self, origin: QPointF) -> QGraphicsRectItem:
        pen = QPen(QColor(255, 200, 80), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        item = QGraphicsRectItem(QRectF(origin, origin))
        item.setPen(pen)
        item.setBrush(QBrush(QColor(255, 200, 80, 25)))
        item.setZValue(30)
        self._scene.addItem(item)
        return item

    def _update_overlay(self) -> None:
        if self._roi_item is not None:
            self._scene.removeItem(self._roi_item)
            self._roi_item = None
        if self._pixmap_item is None:
            return
        if self._mode == "manual":
            rect = self._manual_roi
            if rect is None:
                return
            pen = QPen(QColor(0, 200, 83), 2.2)
            brush = QBrush(QColor(0, 200, 83, 35))
        else:
            rect = self._auto_roi
            if rect is None:
                return
            pen = QPen(QColor(41, 182, 246), 2.2, Qt.PenStyle.DashLine)
            brush = QBrush(QColor(41, 182, 246, 30))
        pen.setCosmetic(True)
        x0, y0, x1, y1 = rect
        item = QGraphicsRectItem(QRectF(x0, y0, x1 - x0, y1 - y0))
        item.setPen(pen)
        item.setBrush(brush)
        item.setZValue(10)
        self._scene.addItem(item)
        self._roi_item = item
