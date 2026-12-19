"""通用界面控件。"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel


class ImagePreviewLabel(QLabel):
    """按可用空间等比缩放显示预览图，并在无内容时显示占位文字。"""

    def __init__(self, placeholder: str, parent=None) -> None:
        super().__init__(parent)
        self._placeholder = placeholder
        self._source_pixmap: QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(420, 300)
        self.setStyleSheet("background-color: #2b2b2b; color: #bdbdbd;")
        self.setPixmap(QPixmap())
        self.setText(placeholder)

    def sizeHint(self) -> QSize:
        return QSize(640, 480)

    def clear_content(self) -> None:
        self._source_pixmap = None
        self.setPixmap(QPixmap())
        self.setText(self._placeholder)

    def show_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = pixmap
        self._rescale()

    def _rescale(self) -> None:
        if self._source_pixmap is None or self._source_pixmap.isNull():
            return
        scaled = self._source_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.setPixmap(scaled)
        self.setText("")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale()
