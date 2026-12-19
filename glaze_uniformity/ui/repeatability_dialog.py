"""重复测量统计对话框。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from ..config import PROJECT_ROOT
from ..core.repeatability import RepeatabilityMetric, RepeatabilitySummary
from ..formatting import format_percent
from ..report.exporters import export_repeatability_bundle
from .utils import unique_export_directory


def _format_metric_value(value: float | None, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "ratio":
        return format_percent(value)
    if kind == "number":
        return f"{float(value):.6f}"
    return f"{float(value):.4f}"


class RepeatabilityDialog(QDialog):
    """显示一组重复测量的均值、标准差与参与测量列表。"""

    def __init__(self, summary: RepeatabilitySummary, parent=None) -> None:
        super().__init__(parent)
        self._summary = summary
        self.setWindowTitle("重复测量统计")
        self.resize(920, 680)

        layout = QVBoxLayout(self)
        counts = summary.grade_counts
        header = QLabel(
            f"参考类别：{summary.reference_kind}；共 {summary.n_measurements} 次测量；"
            f"判定分布：优秀 {counts.get('优秀', 0)}，合格 {counts.get('合格', 0)}，"
            f"不合格 {counts.get('不合格', 0)}。"
        )
        header.setWordWrap(True)
        layout.addWidget(header)

        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["指标", "均值", "标准差", "最小值", "最大值", "有效次数"]
        )
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setRowCount(len(summary.metrics))
        for row, metric in enumerate(summary.metrics):
            self._fill_row(row, metric)
        header_view = self._table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 6):
            header_view.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._table, 1)

        detail = QTextBrowser()
        detail.setOpenExternalLinks(False)
        lines: list[str] = ["参与测量的图像："]
        for index, member in enumerate(summary.members, start=1):
            lines.append(
                f"{index}. {member.image_path}（{member.grade_kind}：{member.grade_label}）"
            )
        if summary.warnings:
            lines.append("")
            lines.append("提示与警示：")
            lines.extend(f"• {warning}" for warning in summary.warnings)
        lines.append("")
        lines.append("说明：")
        lines.extend(f"• {note}" for note in summary.notes)
        detail.setPlainText("\n".join(lines))
        detail.setMaximumHeight(190)
        layout.addWidget(detail)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        save_button = QPushButton("保存重复性统计（JSON + CSV）…")
        close_button = QPushButton("关闭")
        save_button.clicked.connect(self._save)
        close_button.clicked.connect(self.accept)
        buttons.addWidget(save_button)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    def _fill_row(self, row: int, metric: RepeatabilityMetric) -> None:
        values = (
            metric.label,
            _format_metric_value(metric.mean, metric.kind),
            _format_metric_value(metric.std, metric.kind),
            _format_metric_value(metric.minimum, metric.kind),
            _format_metric_value(metric.maximum, metric.kind),
            str(metric.n),
        )
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._table.setItem(row, column, item)

    def _save(self) -> None:
        start = PROJECT_ROOT / "outputs"
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择重复性统计导出目录",
            str(start if start.exists() else PROJECT_ROOT),
        )
        if not directory:
            return
        target = unique_export_directory(directory, prefix="重复测量")
        try:
            export_repeatability_bundle(self._summary, target)
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        QMessageBox.information(
            self, "导出完成", f"重复性统计已导出到：\n{target}"
        )
