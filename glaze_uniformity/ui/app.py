"""桌面界面。

首版数据源为本地图片；大恒相机采集接口已预留但尚未接入。
"""

from __future__ import annotations

import html
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, MeasurementConfig, load_config, save_config
from ..core.hsv import HSV_LEVEL_LABELS
from ..core.models import ImageMetadata, MeasurementResult
from ..core.pipeline import analyze_group, analyze_image, create_standard_reference
from ..core.reference import (
    StandardReference,
    assert_reference_compatible,
    load_standard_reference,
    save_standard_reference,
)
from ..errors import GlazeUniformityError, MeasurementError, ReferenceCompatibilityError
from ..formatting import format_percent
from ..io.image_loader import load_rgb_image
from ..report.exporters import export_bundle
from ..report.heatmap import render_heatmap
from ..report.hsv_histogram import render_hsv_histogram
from .image_canvas import RoiImageCanvas
from .repeatability_dialog import RepeatabilityDialog
from .utils import safe_filename, unique_export_directory
from .widgets import ImagePreviewLabel

APP_TITLE = "釉面匀度图像测量系统"
IMAGE_FILTER = "图像文件 (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;所有文件 (*)"
REFERENCE_FILTER = "标准样参考 (*.json);;所有文件 (*)"
CONFIG_FILTER = "配置文件 (*.json);;所有文件 (*)"
BLOCK_TABLE_HEADERS = (
    "行",
    "列",
    "ΔE00",
    "有效率",
    "有效像素",
    "L*",
    "a*",
    "b*",
    "HSV 综合 r",
    "状态",
)
GRADE_STYLES = {
    "优秀": "color: #1E7A3C; font-size: 17px; font-weight: bold;",
    "合格": "color: #B46A00; font-size: 17px; font-weight: bold;",
    "不合格": "color: #C00000; font-size: 17px; font-weight: bold;",
}
_UNSET_STYLE = "color: #777777; font-size: 16px; font-weight: bold;"
_HSV_BANNER_PENDING_TEXT = "HSV 辅助筛查：尚未测量\n辅助指标，不参与最终等级判定"
_HSV_BANNER_STYLES: dict[str | None, tuple[str, str, str]] = {
    "good": ("#1E7A3C", "#E8F5E9", "#7CB88C"),
    "acceptable": ("#0B4F7A", "#E3F2FD", "#64A8D1"),
    "warning": ("#8A4B00", "#FFF4E0", "#E0A030"),
    "alarm": ("#9B1C1C", "#FDE8E8", "#D46A6A"),
    None: ("#555555", "#F2F2F2", "#BDBDBD"),
}
_RESULT_PLACEHOLDER_HTML = (
    "<p style='color:#777777;'>打开图像、设置 ROI 与参数后点击“运行测量”。<br>"
    "热力图、HSV 直方图、逐块数据与结果摘要会显示在这里。</p>"
)


def _qimage_from_rgb(rgb: np.ndarray) -> QImage:
    array = np.clip(np.rint(np.asarray(rgb, dtype=np.float64) * 255.0), 0, 255).astype(
        np.uint8
    )
    height, width, _ = array.shape
    data = np.ascontiguousarray(array).tobytes()
    image = QImage(data, width, height, width * 3, QImage.Format.Format_RGB888)
    return image.copy()


def _fmt_optional(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _hsv_level_label(level: str | None) -> str:
    if level is None:
        return "不可用"
    return HSV_LEVEL_LABELS.get(level, level)


def _hsv_banner_style(level: str | None) -> str:
    text_color, background, border = _HSV_BANNER_STYLES.get(
        level, _HSV_BANNER_STYLES[None]
    )
    return (
        "QLabel {"
        f"color: {text_color}; background-color: {background}; "
        f"border: 2px solid {border}; border-radius: 6px; padding: 8px; "
        "font-size: 12px; font-weight: bold;"
        "}"
    )


def _hsv_banner_text(result: MeasurementResult) -> str:
    hsv = result.hsv
    if hsv.block_r_min is None:
        detail = "综合相关不可用；请结合 ΔE00 与图像复核。"
    else:
        detail = (
            f"综合相关最低值 {_fmt_optional(hsv.block_r_min, 3)}；"
            f"综合均值 {_fmt_optional(hsv.block_r_mean, 3)}；"
            f"低于 {result.config.thresholds.hsv_warning:g} 面积占比 "
            f"{format_percent(hsv.area_share_below_warning)}"
        )
    return (
        f"HSV 辅助筛查：{_hsv_level_label(hsv.level)}　｜　"
        "辅助指标，不参与最终等级判定\n"
        f"{detail}"
    )


def _ensure_json_suffix(path: str) -> str:
    return path if Path(path).suffix else path + ".json"


class MainWindow(QMainWindow):
    def __init__(
        self, config: MeasurementConfig | None = None, parent=None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_TITLE)
        self.resize(1440, 900)
        self.setMinimumSize(1100, 720)

        if config is None:
            try:
                config = (
                    load_config()
                    if DEFAULT_CONFIG_PATH.is_file()
                    else MeasurementConfig()
                )
            except Exception:
                config = MeasurementConfig()
        config.validate()
        self._config = config

        self._image_path: Path | None = None
        self._image_metadata: ImageMetadata | None = None
        self._manual_roi: tuple[int, int, int, int] | None = config.roi.rect
        self._auto_roi: tuple[int, int, int, int] | None = None
        self._background_path: Path | None = None
        self._standard_reference: StandardReference | None = None
        self._result: MeasurementResult | None = None
        self._syncing = False

        self._build_ui()
        self._build_actions()
        self._build_menus()
        self._sync_view_from_config()

    # ------------------------------------------------------------------ UI 构建

    def _build_ui(self) -> None:
        self._tabs = QTabWidget()

        image_tab = QWidget()
        image_layout = QVBoxLayout(image_tab)
        image_layout.setContentsMargins(8, 8, 8, 8)
        self._image_info_label = QLabel("尚未载入图像")
        self._image_info_label.setWordWrap(True)
        self._image_info_label.setStyleSheet("color: #555555;")
        image_layout.addWidget(self._image_info_label)
        self._canvas = RoiImageCanvas(self)
        image_layout.addWidget(self._canvas, 1)
        hint = QLabel(
            "手动模式：左键拖拽框选 ROI；滚轮缩放，右键拖动平移，双击适应窗口。"
        )
        hint.setStyleSheet("color: #777777;")
        hint.setWordWrap(True)
        image_layout.addWidget(hint)
        self._canvas.roiChanged.connect(self._on_canvas_roi_changed)
        self._tabs.addTab(image_tab, "图像 / ROI")

        self._heatmap_label = ImagePreviewLabel("运行测量后在此显示 ΔE00 热力图")
        heatmap_tab = QWidget()
        heatmap_layout = QVBoxLayout(heatmap_tab)
        heatmap_layout.setContentsMargins(8, 8, 8, 8)
        heatmap_layout.addWidget(self._heatmap_label, 1)
        self._tabs.addTab(heatmap_tab, "热力图")

        blocks_tab = QWidget()
        blocks_layout = QVBoxLayout(blocks_tab)
        blocks_layout.setContentsMargins(8, 8, 8, 8)
        block_note = QLabel("按 ΔE00 从高到低排列；有效分块在前，无效分块列于末尾。")
        block_note.setStyleSheet("color: #666666;")
        block_note.setWordWrap(True)
        blocks_layout.addWidget(block_note)
        self._block_stack = QStackedWidget()
        self._block_placeholder = QLabel("运行测量后在此显示逐块数据")
        self._block_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._block_placeholder.setStyleSheet("color: #777777;")
        self._block_table = QTableWidget(0, len(BLOCK_TABLE_HEADERS))
        self._block_table.setHorizontalHeaderLabels(list(BLOCK_TABLE_HEADERS))
        self._block_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._block_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._block_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._block_table.setAlternatingRowColors(True)
        self._block_table.verticalHeader().setVisible(False)
        self._block_table.horizontalHeader().setStretchLastSection(True)
        self._block_stack.addWidget(self._block_placeholder)
        self._block_stack.addWidget(self._block_table)
        blocks_layout.addWidget(self._block_stack, 1)
        self._tabs.addTab(blocks_tab, "分区数据")

        self._hsv_histogram_label = ImagePreviewLabel(
            "运行测量后在此显示 HSV 直方图（辅助筛查）"
        )
        hsv_tab = QWidget()
        hsv_layout = QVBoxLayout(hsv_tab)
        hsv_layout.setContentsMargins(8, 8, 8, 8)
        hsv_note = QLabel(
            "辅助指标：仅作预警，不参与最终等级判定。"
            "曲线为参考分布与分块面积加权分布带（P5–P95）。"
        )
        hsv_note.setStyleSheet("color: #666666;")
        hsv_note.setWordWrap(True)
        hsv_layout.addWidget(hsv_note)
        hsv_layout.addWidget(self._hsv_histogram_label, 1)
        self._tabs.addTab(hsv_tab, "HSV 直方图（辅助）")
        self._hsv_tab_index = self._tabs.count() - 1
        self._tabs.setTabToolTip(
            self._hsv_tab_index, "HSV 直方图仅作辅助预警，不参与最终等级判定"
        )

        # 右侧设置与结果区域：设置与结果分页，运行/导出按钮固定可见
        right_panel = QWidget()
        right_panel_layout = QVBoxLayout(right_panel)
        right_panel_layout.setContentsMargins(10, 10, 10, 10)
        right_panel_layout.setSpacing(8)
        self._right_tabs = QTabWidget()
        settings_content = QWidget()
        settings_layout = QVBoxLayout(settings_content)
        settings_layout.setContentsMargins(6, 6, 6, 6)
        settings_layout.setSpacing(8)

        basic_group = QGroupBox("基础设置")
        basic_form = QFormLayout(basic_group)
        basic_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._roi_mode_combo = QComboBox()
        self._roi_mode_combo.addItem("手动矩形 ROI", "manual")
        self._roi_mode_combo.addItem("自动 ROI", "auto")
        basic_form.addRow("ROI 模式", self._roi_mode_combo)

        self._reference_mode_combo = QComboBox()
        self._reference_mode_combo.addItem("整图均值（均匀性等级）", "image_mean")
        self._reference_mode_combo.addItem("标准样（符合性等级）", "standard")
        basic_form.addRow("参考模式", self._reference_mode_combo)

        self._grid_mode_combo = QComboBox()
        self._grid_mode_combo.addItem("固定 N×N", "fixed")
        self._grid_mode_combo.addItem("自适应块尺寸", "adaptive")
        basic_form.addRow("网格模式", self._grid_mode_combo)

        grid_widget = QWidget()
        grid_layout = QHBoxLayout(grid_widget)
        grid_layout.setContentsMargins(0, 0, 0, 0)
        grid_layout.setSpacing(4)
        self._rows_spin = QSpinBox()
        self._rows_spin.setRange(1, 10000)
        self._cols_spin = QSpinBox()
        self._cols_spin.setRange(1, 10000)
        grid_layout.addWidget(self._rows_spin)
        grid_layout.addWidget(QLabel("×"))
        grid_layout.addWidget(self._cols_spin)
        grid_layout.addStretch(1)
        basic_form.addRow("固定网格", grid_widget)

        self._block_size_spin = QSpinBox()
        self._block_size_spin.setRange(1, 1000000)
        self._block_size_spin.setSuffix(" px")
        basic_form.addRow("自适应块尺寸", self._block_size_spin)
        settings_layout.addWidget(basic_group)

        threshold_group = QGroupBox("判定阈值")
        threshold_form = QFormLayout(threshold_group)
        threshold_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._excellent_spin = self._make_double_spin(0.001, 10000.0, 0.05, 4)
        self._acceptable_spin = self._make_double_spin(0.001, 10000.0, 0.05, 4)
        self._tolerance_spin = self._make_double_spin(0.0, 99.99, 0.5, 2)
        self._tolerance_spin.setSuffix(" %")
        self._hsv_good_spin = self._make_double_spin(0.0, 1.0, 0.01, 3)
        self._hsv_acceptable_spin = self._make_double_spin(0.0, 1.0, 0.01, 3)
        self._hsv_warning_spin = self._make_double_spin(0.0, 1.0, 0.01, 3)
        threshold_form.addRow("ΔE00 ≤ 优秀", self._excellent_spin)
        threshold_form.addRow("ΔE00 ≤ 合格", self._acceptable_spin)
        threshold_form.addRow("允许超限面积", self._tolerance_spin)
        threshold_form.addRow("HSV 好 ≥", self._hsv_good_spin)
        threshold_form.addRow("HSV 可接受 ≥", self._hsv_acceptable_spin)
        threshold_form.addRow("HSV 预警 ≥", self._hsv_warning_spin)
        settings_layout.addWidget(threshold_group)

        standard_group = QGroupBox("标准样参考（符合性模式）")
        standard_layout = QVBoxLayout(standard_group)
        self._standard_label = QLabel("标准样：未载入")
        self._standard_label.setWordWrap(True)
        standard_layout.addWidget(self._standard_label)
        standard_buttons = QHBoxLayout()
        self._load_reference_button = QPushButton("载入标准样…")
        self._save_reference_button = QPushButton("将当前图像设为标准样…")
        standard_buttons.addWidget(self._load_reference_button)
        standard_buttons.addWidget(self._save_reference_button)
        standard_buttons.addStretch(1)
        standard_layout.addLayout(standard_buttons)
        settings_layout.addWidget(standard_group)

        background_group = QGroupBox("自动 ROI 背景图（可选）")
        background_layout = QVBoxLayout(background_group)
        self._background_label = QLabel("未选择背景图：自动 ROI 将使用图像边缘背景统计。")
        self._background_label.setWordWrap(True)
        background_layout.addWidget(self._background_label)
        background_buttons = QHBoxLayout()
        self._background_button = QPushButton("选择背景图…")
        self._clear_background_button = QPushButton("清除")
        background_buttons.addWidget(self._background_button)
        background_buttons.addWidget(self._clear_background_button)
        background_buttons.addStretch(1)
        background_layout.addLayout(background_buttons)
        settings_layout.addWidget(background_group)

        config_note = QLabel(
            "界面提供常用参数；完整预处理/HSV 参数可在“载入/保存参数配置”中编辑 JSON。"
        )
        config_note.setWordWrap(True)
        config_note.setStyleSheet("color: #666666;")
        settings_layout.addWidget(config_note)
        config_buttons = QHBoxLayout()
        self._load_config_button = QPushButton("载入参数配置…")
        self._save_config_button = QPushButton("保存参数配置…")
        config_buttons.addWidget(self._load_config_button)
        config_buttons.addWidget(self._save_config_button)
        config_buttons.addStretch(1)
        settings_layout.addLayout(config_buttons)
        settings_layout.addStretch(1)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(settings_content)
        settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._right_tabs.addTab(settings_scroll, "测量设置")

        self._run_button = QPushButton("运行测量")
        self._run_button.setMinimumHeight(38)
        self._run_button.setStyleSheet("font-weight: bold;")
        action_buttons = QHBoxLayout()
        self._repeat_button = QPushButton("重复测量（多图）…")
        self._export_button = QPushButton("导出全部…")
        action_buttons.addWidget(self._repeat_button)
        action_buttons.addWidget(self._export_button)

        result_group = QGroupBox("测量结果")
        result_layout = QVBoxLayout(result_group)
        self._grade_label = QLabel("尚未测量")
        self._grade_label.setWordWrap(True)
        self._grade_label.setStyleSheet(_UNSET_STYLE)
        result_layout.addWidget(self._grade_label)
        self._hsv_banner = QLabel(_HSV_BANNER_PENDING_TEXT)
        self._hsv_banner.setWordWrap(True)
        self._hsv_banner.setTextFormat(Qt.TextFormat.PlainText)
        self._hsv_banner.setStyleSheet(_hsv_banner_style(None))
        result_layout.addWidget(self._hsv_banner)
        self._result_browser = QTextBrowser()
        self._result_browser.setOpenExternalLinks(False)
        self._result_browser.setMinimumHeight(280)
        self._result_browser.setHtml(_RESULT_PLACEHOLDER_HTML)
        result_layout.addWidget(self._result_browser, 1)
        results_tab = QWidget()
        results_layout = QVBoxLayout(results_tab)
        results_layout.setContentsMargins(6, 6, 6, 6)
        results_layout.addWidget(result_group, 1)
        self._right_tabs.addTab(results_tab, "测量结果")

        calibration_note = QLabel(
            "ΔE00 0.8 / 1.5 与 HSV 档位为内控默认值，尚未用实物样件标定；"
            "相机采集接口已预留，首版仅支持本地图片。"
        )
        calibration_note.setWordWrap(True)
        calibration_note.setStyleSheet("color: #777777;")
        right_panel_layout.addWidget(self._right_tabs, 1)
        right_panel_layout.addWidget(self._run_button)
        right_panel_layout.addLayout(action_buttons)
        right_panel_layout.addWidget(calibration_note)

        right_panel.setMinimumWidth(430)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._tabs)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([860, 470])
        self.setCentralWidget(splitter)

        # 信号连接
        self._roi_mode_combo.currentIndexChanged.connect(self._on_roi_mode_changed)
        self._grid_mode_combo.currentIndexChanged.connect(self._on_grid_mode_changed)
        self._reference_mode_combo.currentIndexChanged.connect(
            self._on_reference_mode_changed
        )
        for spin in (
            self._rows_spin,
            self._cols_spin,
            self._block_size_spin,
            self._excellent_spin,
            self._acceptable_spin,
            self._tolerance_spin,
            self._hsv_good_spin,
            self._hsv_acceptable_spin,
            self._hsv_warning_spin,
        ):
            spin.valueChanged.connect(self._invalidate_result)
        self._run_button.clicked.connect(self._on_run_clicked)
        self._repeat_button.clicked.connect(self._on_repeat_clicked)
        self._export_button.clicked.connect(self._on_export_clicked)
        self._load_reference_button.clicked.connect(self._choose_load_reference)
        self._save_reference_button.clicked.connect(self._choose_save_reference)
        self._background_button.clicked.connect(self._choose_background)
        self._clear_background_button.clicked.connect(self._clear_background)
        self._load_config_button.clicked.connect(self._choose_load_config)
        self._save_config_button.clicked.connect(self._choose_save_config)

        self._status_standard = QLabel("标准样：未载入")
        self._status_camera = QLabel("相机：未接入（接口预留）")
        self.statusBar().addPermanentWidget(self._status_standard)
        self.statusBar().addPermanentWidget(self._status_camera)
        self.statusBar().showMessage("就绪")

    @staticmethod
    def _make_double_spin(
        minimum: float, maximum: float, step: float, decimals: int
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        return spin

    def _build_actions(self) -> None:
        self._open_action = QAction("打开图像…", self)
        self._open_action.setShortcut(QKeySequence.StandardKey.Open)
        self._open_action.triggered.connect(self._choose_image)

        self._camera_action = QAction("大恒相机采集（未接入）", self)
        self._camera_action.setEnabled(False)
        self._camera_action.setToolTip(
            "相机采集接口已预留，后续通过 Galaxy SDK / gxipy 接入；首版仅支持本地图片。"
        )

        self._background_action = QAction("选择背景图…", self)
        self._background_action.triggered.connect(self._choose_background)
        self._clear_background_action = QAction("清除背景图", self)
        self._clear_background_action.triggered.connect(self._clear_background)
        self._load_reference_action = QAction("载入标准样参考…", self)
        self._load_reference_action.triggered.connect(self._choose_load_reference)
        self._save_reference_action = QAction("将当前图像设为标准样…", self)
        self._save_reference_action.triggered.connect(self._choose_save_reference)
        self._load_config_action = QAction("载入测量配置…", self)
        self._load_config_action.triggered.connect(self._choose_load_config)
        self._save_config_action = QAction("保存测量配置…", self)
        self._save_config_action.triggered.connect(self._choose_save_config)
        self._export_action = QAction("导出全部…", self)
        self._export_action.setShortcut(QKeySequence("Ctrl+E"))
        self._export_action.triggered.connect(self._on_export_clicked)
        self._repeat_action = QAction("重复测量（多张图片）…", self)
        self._repeat_action.triggered.connect(self._on_repeat_clicked)
        self._fit_action = QAction("适应窗口", self)
        self._fit_action.setShortcut(QKeySequence("Ctrl+0"))
        self._fit_action.triggered.connect(self._canvas.fit_to_window)
        self._help_action = QAction("操作说明", self)
        self._help_action.triggered.connect(self._show_help)
        self._about_action = QAction("关于", self)
        self._about_action.triggered.connect(self._show_about)
        self._exit_action = QAction("退出", self)
        self._exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self._exit_action.triggered.connect(self.close)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("文件(&F)")
        file_menu.addAction(self._open_action)
        file_menu.addAction(self._background_action)
        file_menu.addAction(self._clear_background_action)
        file_menu.addSeparator()
        file_menu.addAction(self._load_reference_action)
        file_menu.addAction(self._save_reference_action)
        file_menu.addSeparator()
        file_menu.addAction(self._load_config_action)
        file_menu.addAction(self._save_config_action)
        file_menu.addSeparator()
        file_menu.addAction(self._repeat_action)
        file_menu.addAction(self._export_action)
        file_menu.addSeparator()
        file_menu.addAction(self._exit_action)

        view_menu = self.menuBar().addMenu("视图(&V)")
        view_menu.addAction(self._fit_action)

        help_menu = self.menuBar().addMenu("帮助(&H)")
        help_menu.addAction(self._help_action)
        help_menu.addAction(self._about_action)

        toolbar = self.addToolBar("主工具栏")
        toolbar.setObjectName("main_toolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        toolbar.addAction(self._open_action)
        toolbar.addAction(self._camera_action)
        toolbar.addSeparator()
        toolbar.addAction(self._repeat_action)
        toolbar.addAction(self._export_action)

    # ------------------------------------------------------------------ 配置与状态同步

    def _sync_view_from_config(self) -> None:
        self._syncing = True
        try:
            self._sync_widgets_from_config()
        finally:
            self._syncing = False
        self._update_roi_controls()
        self._update_grid_controls()
        self._update_standard_label()
        self._invalidate_result()
        self._update_action_states()

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index < 0:
            raise ValueError(f"下拉框缺少选项：{value}")
        combo.setCurrentIndex(index)

    def _sync_widgets_from_config(self) -> None:
        config = self._config
        self._set_combo_data(self._roi_mode_combo, config.roi.mode)
        self._set_combo_data(self._reference_mode_combo, config.reference_mode)
        self._set_combo_data(self._grid_mode_combo, config.grid.mode)
        self._rows_spin.setValue(int(config.grid.rows))
        self._cols_spin.setValue(int(config.grid.cols))
        self._block_size_spin.setValue(int(config.grid.adaptive_block_size_px))
        thresholds = config.thresholds
        self._excellent_spin.setValue(float(thresholds.excellent_de))
        self._acceptable_spin.setValue(float(thresholds.acceptable_de))
        self._tolerance_spin.setValue(float(thresholds.tolerance_ratio) * 100.0)
        self._hsv_good_spin.setValue(float(thresholds.hsv_good))
        self._hsv_acceptable_spin.setValue(float(thresholds.hsv_acceptable))
        self._hsv_warning_spin.setValue(float(thresholds.hsv_warning))
        self._manual_roi = config.roi.rect

    def _config_from_ui(self) -> MeasurementConfig:
        base = self._config
        grid = replace(
            base.grid,
            mode=self._grid_mode_combo.currentData(),
            rows=int(self._rows_spin.value()),
            cols=int(self._cols_spin.value()),
            adaptive_block_size_px=int(self._block_size_spin.value()),
        )
        thresholds = replace(
            base.thresholds,
            excellent_de=float(self._excellent_spin.value()),
            acceptable_de=float(self._acceptable_spin.value()),
            tolerance_ratio=float(self._tolerance_spin.value()) / 100.0,
            hsv_good=float(self._hsv_good_spin.value()),
            hsv_acceptable=float(self._hsv_acceptable_spin.value()),
            hsv_warning=float(self._hsv_warning_spin.value()),
        )
        roi_mode = self._roi_mode_combo.currentData()
        roi = replace(
            base.roi,
            mode=roi_mode,
            rect=self._manual_roi if roi_mode == "manual" else None,
        )
        config = replace(
            base,
            reference_mode=self._reference_mode_combo.currentData(),
            grid=grid,
            thresholds=thresholds,
            roi=roi,
        )
        config.validate()
        return config

    def _update_roi_controls(self) -> None:
        mode = self._roi_mode_combo.currentData()
        self._canvas.set_mode(mode)
        self._canvas.set_manual_roi(self._manual_roi)
        if mode != "auto":
            self._background_label.setText("当前为手动 ROI，背景图不参与。")
            self._background_label.setToolTip("")
        elif self._background_path is None:
            self._background_label.setText(
                "未选择背景图：自动 ROI 将使用图像边缘背景统计。"
            )
            self._background_label.setToolTip("")
        else:
            self._background_label.setText(
                f"已选择背景图：{self._background_path.name}"
            )
            self._background_label.setToolTip(str(self._background_path))
        self._update_action_states()

    def _update_grid_controls(self) -> None:
        mode = self._grid_mode_combo.currentData()
        fixed = mode == "fixed"
        self._rows_spin.setEnabled(fixed)
        self._cols_spin.setEnabled(fixed)
        self._block_size_spin.setEnabled(not fixed)

    def _update_standard_label(self) -> None:
        reference = self._standard_reference
        if reference is None:
            self._standard_label.setText("标准样：未载入（符合性模式需要先载入或创建）")
            self._status_standard.setText("标准样：未载入")
            self._standard_label.setToolTip("")
            return
        lab = reference.reference.lab
        self._standard_label.setText(
            f"标准样：{reference.name}\n"
            f"L*={lab[0]:.4f}, a*={lab[1]:.4f}, b*={lab[2]:.4f}"
        )
        self._standard_label.setToolTip(
            reference.reference.source.get("source_image_path", "")
        )
        self._status_standard.setText(f"标准样：{reference.name}")

    def _update_action_states(self) -> None:
        has_image = self._image_path is not None
        mode = self._roi_mode_combo.currentData()
        has_result = self._result is not None
        save_reference_enabled = has_image and (
            mode == "auto" or self._manual_roi is not None
        )
        self._run_button.setEnabled(has_image)
        self._repeat_button.setEnabled(has_image)
        self._repeat_action.setEnabled(has_image)
        self._save_reference_button.setEnabled(save_reference_enabled)
        self._save_reference_action.setEnabled(save_reference_enabled)
        self._export_button.setEnabled(has_result)
        self._export_action.setEnabled(has_result)
        self._fit_action.setEnabled(has_image)
        background_enabled = mode == "auto"
        self._background_button.setEnabled(background_enabled)
        self._background_action.setEnabled(background_enabled)
        clear_enabled = background_enabled and self._background_path is not None
        self._clear_background_button.setEnabled(clear_enabled)
        self._clear_background_action.setEnabled(clear_enabled)

    def _invalidate_result(self, *args) -> None:
        if getattr(self, "_syncing", False):
            return
        self._result = None
        self._auto_roi = None
        self._canvas.set_auto_roi(None)
        self._grade_label.setText("尚未测量")
        self._grade_label.setStyleSheet(_UNSET_STYLE)
        self._hsv_banner.setText(_HSV_BANNER_PENDING_TEXT)
        self._hsv_banner.setStyleSheet(_hsv_banner_style(None))
        self._result_browser.setHtml(_RESULT_PLACEHOLDER_HTML)
        self._heatmap_label.clear_content()
        self._hsv_histogram_label.clear_content()
        self._tabs.setTabText(self._hsv_tab_index, "HSV 直方图（辅助）")
        self._block_table.setRowCount(0)
        self._block_stack.setCurrentIndex(0)
        self._update_action_states()

    # ------------------------------------------------------------------ 信号处理

    def _on_roi_mode_changed(self, *args) -> None:
        if self._syncing:
            return
        self._update_roi_controls()
        self._invalidate_result()

    def _on_grid_mode_changed(self, *args) -> None:
        if self._syncing:
            return
        self._update_grid_controls()
        self._invalidate_result()

    def _on_reference_mode_changed(self, *args) -> None:
        if self._syncing:
            return
        self._invalidate_result()

    def _on_canvas_roi_changed(self, rect) -> None:
        if rect is None:
            self._manual_roi = None
        else:
            self._manual_roi = tuple(int(value) for value in rect)
            x0, y0, x1, y1 = self._manual_roi
            self.statusBar().showMessage(
                f"ROI：x0={x0}, y0={y0}, x1={x1}, y1={y1}", 4000
            )
        self._invalidate_result()

    # ------------------------------------------------------------------ 图像与参考

    @staticmethod
    def _roi_fits(rect: tuple[int, int, int, int], width: int, height: int) -> bool:
        x0, y0, x1, y1 = rect
        return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height

    def load_image(self, path: str | Path) -> None:
        """读取并显示图像；失败时抛出异常。"""
        loaded = load_rgb_image(path)
        image = _qimage_from_rgb(loaded.rgb)
        self._image_path = Path(path)
        self._image_metadata = loaded.metadata
        self._canvas.set_image(image)
        self._auto_roi = None
        cleared_roi = False
        if self._manual_roi is not None and not self._roi_fits(
            self._manual_roi, loaded.metadata.width, loaded.metadata.height
        ):
            self._manual_roi = None
            cleared_roi = True
        self._canvas.set_manual_roi(self._manual_roi)
        self._update_roi_controls()
        self._image_info_label.setText(
            f"图像：{Path(path).name}（{loaded.metadata.width} × "
            f"{loaded.metadata.height} px）"
        )
        warning_text = "\n".join(loaded.metadata.warnings)
        self._image_info_label.setToolTip(warning_text or str(loaded.metadata.source_path))
        self._tabs.setCurrentIndex(0)
        self._invalidate_result()
        self.statusBar().showMessage(f"已载入图像：{loaded.metadata.source_path}", 5000)
        if cleared_roi:
            self.statusBar().showMessage(
                "原手动 ROI 超出新图像范围，已清除；请重新框选。", 6000
            )

    def set_manual_roi(self, rect: tuple[int, int, int, int] | None) -> None:
        if rect is not None:
            x0, y0, x1, y1 = (int(value) for value in rect)
            if x1 <= x0 or y1 <= y0:
                raise ValueError("ROI 必须满足 x1 > x0 且 y1 > y0")
            if self._image_metadata is not None and not self._roi_fits(
                (x0, y0, x1, y1), self._image_metadata.width, self._image_metadata.height
            ):
                raise ValueError("ROI 超出当前图像范围")
            rect = (x0, y0, x1, y1)
        self._manual_roi = rect
        self._canvas.set_manual_roi(rect)
        if rect is not None:
            self.statusBar().showMessage(
                f"ROI：x0={rect[0]}, y0={rect[1]}, x1={rect[2]}, y1={rect[3]}", 4000
            )
        self._invalidate_result()

    def set_standard_reference(self, profile: StandardReference | None) -> None:
        self._standard_reference = profile
        if profile is not None:
            self._set_combo_data(self._reference_mode_combo, "standard")
        self._update_standard_label()
        self._invalidate_result()

    def measure(self) -> MeasurementResult:
        """执行一次测量并更新界面；失败时抛出异常。"""
        if self._image_path is None:
            raise MeasurementError("请先打开待测图像")
        config = self._config_from_ui()
        if config.roi.mode == "manual":
            if config.roi.rect is None:
                raise MeasurementError("手动 ROI 模式需要先在图像上框选 ROI")
            if self._image_metadata is not None and not self._roi_fits(
                config.roi.rect,
                self._image_metadata.width,
                self._image_metadata.height,
            ):
                raise MeasurementError("ROI 超出当前图像范围，请重新框选")
        if config.reference_mode == "standard" and self._standard_reference is None:
            raise ReferenceCompatibilityError(
                "标准样模式需要先载入标准样参考，或将当前图像设为标准样"
            )
        background_path = (
            self._background_path if config.roi.mode == "auto" else None
        )
        self._invalidate_result()
        result = analyze_image(
            self._image_path,
            config,
            background_path=background_path,
            standard_reference=(
                self._standard_reference
                if config.reference_mode == "standard"
                else None
            ),
        )
        self._config = config
        self._set_result_display(result)
        return result

    def _set_result_display(self, result: MeasurementResult) -> None:
        self._result = result
        self._grade_label.setText(f"{result.grade.kind}：{result.grade.label}")
        self._grade_label.setStyleSheet(
            GRADE_STYLES.get(result.grade.label, _UNSET_STYLE)
        )
        self._hsv_banner.setText(_hsv_banner_text(result))
        self._hsv_banner.setStyleSheet(_hsv_banner_style(result.hsv.level))
        self._result_browser.setHtml(self._result_html(result))

        pixmap = QPixmap()
        try:
            with tempfile.TemporaryDirectory(prefix="glaze_ui_") as temp_dir:
                heatmap_path = render_heatmap(
                    result, Path(temp_dir) / "heatmap.png", dpi=160
                )
                pixmap = QPixmap(str(heatmap_path))
        except Exception as exc:  # noqa: BLE001 - 界面不应因预览失败而丢失结果
            self._heatmap_label.clear_content()
            self.statusBar().showMessage(f"热力图预览生成失败：{exc}", 8000)
        else:
            if pixmap.isNull():
                self._heatmap_label.clear_content()
            else:
                self._heatmap_label.show_pixmap(pixmap)

        hsv_pixmap = QPixmap()
        try:
            with tempfile.TemporaryDirectory(prefix="glaze_ui_hsv_") as temp_dir:
                hsv_path = render_hsv_histogram(
                    result, Path(temp_dir) / "hsv_histogram.png", dpi=160
                )
                hsv_pixmap = QPixmap(str(hsv_path))
        except Exception as exc:  # noqa: BLE001 - 界面不应因预览失败而丢失结果
            self._hsv_histogram_label.clear_content()
            self.statusBar().showMessage(f"HSV 直方图预览生成失败：{exc}", 8000)
        else:
            if hsv_pixmap.isNull():
                self._hsv_histogram_label.clear_content()
            else:
                self._hsv_histogram_label.show_pixmap(hsv_pixmap)

        self._populate_block_table(result)
        if result.roi.mode == "auto":
            self._auto_roi = result.roi.bbox
            self._canvas.set_auto_roi(self._auto_roi)
        else:
            self._auto_roi = None
            self._canvas.set_auto_roi(None)
        self._tabs.setCurrentIndex(1)
        self._right_tabs.setCurrentIndex(1)
        self._tabs.setTabText(
            self._hsv_tab_index,
            f"HSV 直方图（{_hsv_level_label(result.hsv.level)}）",
        )
        self._update_action_states()
        self.statusBar().showMessage(
            f"测量完成：{result.grade.kind} {result.grade.label}；"
            f"HSV 辅助筛查：{_hsv_level_label(result.hsv.level)}",
            5000,
        )

    def _result_html(self, result: MeasurementResult) -> str:
        reasons = "".join(
            f"<li>{html.escape(reason)}</li>" for reason in result.grade.reasons
        )
        de = result.summary.delta_e00
        thresholds = result.config.thresholds
        hsv = result.hsv
        mode_text = "整图均值" if result.reference.mode == "image_mean" else "标准样"
        source_name = (result.reference.source or {}).get("name")
        if result.reference.mode == "standard" and source_name:
            mode_text = f"{mode_text}（{source_name}）"
        lab = result.reference.lab
        warnings_html = ""
        if result.warnings:
            items = "".join(
                f"<li>{html.escape(warning)}</li>" for warning in result.warnings
            )
            warnings_html = f"<h4>提示与警示</h4><ul>{items}</ul>"
        parts = [
            "<h4>判定依据</h4>",
            f"<ul>{reasons}</ul>",
            "<h4>ΔE00 定量结果</h4>",
            "<ul>",
            (
                f"<li>均值 {de.mean:.4f}；中位数 {de.median:.4f}；"
                f"标准差 {de.std:.4f}；极差 {de.range:.4f}</li>"
            ),
            (
                f"<li>最小 {de.minimum:.4f}；最大 {de.maximum:.4f}；"
                f"P95 {de.p95:.4f}</li>"
            ),
            (
                f"<li>ΔE00≤{thresholds.excellent_de:g} 面积 "
                f"{format_percent(de.share_le_excellent)}；"
                f"≤{thresholds.acceptable_de:g} 面积 "
                f"{format_percent(de.share_le_acceptable)}；"
                f">{thresholds.acceptable_de:g} 面积 "
                f"{format_percent(de.share_gt_acceptable)}</li>"
            ),
            (
                f"<li>有效分块 {result.summary.n_blocks_valid}/"
                f"{result.summary.n_blocks_total}；"
                f"有效分析面积占 ROI "
                f"{format_percent(result.summary.analyzed_ratio_of_roi)}；"
                f"剔除伪影 {result.summary.artifact_px} px</li>"
            ),
            "</ul>",
            "<h4>HSV 辅助筛查（辅助指标，不参与最终等级判定）</h4>",
            "<ul>",
            (
                f"<li>预警等级 {_hsv_level_label(hsv.level)}；"
                f"综合均值 {_fmt_optional(hsv.block_r_mean)}；"
                f"最低 {_fmt_optional(hsv.block_r_min)}</li>"
            ),
            (
                f"<li>H / S / V 均值 {_fmt_optional(hsv.mean_r_h)} / "
                f"{_fmt_optional(hsv.mean_r_s)} / {_fmt_optional(hsv.mean_r_v)}</li>"
            ),
            (
                f"<li>分块间相关最低值 {_fmt_optional(hsv.pairwise_r_min)}"
                f"（{hsv.pairwise_pairs} 对）</li>"
            ),
            "</ul>",
            "<h4>参考</h4>",
            (
                f"<p>{html.escape(mode_text)}；参考色 L*={lab[0]:.4f}, "
                f"a*={lab[1]:.4f}, b*={lab[2]:.4f}</p>"
            ),
            warnings_html,
        ]
        return "".join(parts)

    def _populate_block_table(self, result: MeasurementResult) -> None:
        valid_blocks = [
            block
            for block in result.blocks
            if block.is_valid and block.delta_e00 is not None
        ]
        valid_blocks.sort(key=lambda block: float(block.delta_e00), reverse=True)
        invalid_blocks = [block for block in result.blocks if not block.is_valid]
        ordered = valid_blocks + invalid_blocks
        if not ordered:
            self._block_table.setRowCount(0)
            self._block_stack.setCurrentIndex(0)
            return
        self._block_table.setRowCount(len(ordered))
        for row, block in enumerate(ordered):
            if block.is_valid:
                mean_l, mean_a, mean_b = (
                    block.mean_lab if block.mean_lab is not None else (None, None, None)
                )
                values = (
                    block.row + 1,
                    block.col + 1,
                    f"{block.delta_e00:.4f}",
                    format_percent(block.valid_ratio, digits=1),
                    f"{block.valid_px}",
                    _fmt_optional(mean_l, 3),
                    _fmt_optional(mean_a, 3),
                    _fmt_optional(mean_b, 3),
                    _fmt_optional(block.hsv_r_mean, 3),
                    "有效",
                )
            else:
                values = (
                    block.row + 1,
                    block.col + 1,
                    "—",
                    format_percent(block.valid_ratio, digits=1),
                    f"{block.valid_px}",
                    "—",
                    "—",
                    "—",
                    "—",
                    "无效",
                )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._block_table.setItem(row, column, item)
        self._block_table.resizeColumnsToContents()
        self._block_stack.setCurrentIndex(1)

    # ------------------------------------------------------------------ 交互动作

    def _start_dir(self) -> str:
        if self._image_path is not None and self._image_path.parent.exists():
            return str(self._image_path.parent)
        return str(PROJECT_ROOT)

    def _choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "打开图像", self._start_dir(), IMAGE_FILTER
        )
        if not path:
            return
        try:
            self.load_image(path)
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.critical(self, "打开图像失败", str(exc))

    def _on_run_clicked(self) -> None:
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.measure()
        except (GlazeUniformityError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "测量失败", str(exc))
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.critical(self, "测量失败", f"发生未预期错误：{exc}")
        finally:
            QApplication.restoreOverrideCursor()

    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择空白背景图", self._start_dir(), IMAGE_FILTER
        )
        if not path:
            return
        try:
            loaded = load_rgb_image(path)
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.warning(self, "背景图读取失败", str(exc))
            return
        if self._image_metadata is not None and (
            loaded.metadata.width,
            loaded.metadata.height,
        ) != (self._image_metadata.width, self._image_metadata.height):
            QMessageBox.warning(
                self,
                "背景图尺寸不一致",
                "空白背景图与当前待测图尺寸不一致；自动 ROI 要求二者尺寸相同。",
            )
            return
        self._background_path = Path(path)
        self._update_roi_controls()
        self._invalidate_result()
        self.statusBar().showMessage(
            f"已选择背景图：{loaded.metadata.source_path}", 5000
        )

    def _clear_background(self) -> None:
        self._background_path = None
        self._update_roi_controls()
        self._invalidate_result()

    def _choose_load_reference(self) -> None:
        reference_dir = PROJECT_ROOT / "references"
        path, _ = QFileDialog.getOpenFileName(
            self,
            "载入标准样参考",
            str(reference_dir if reference_dir.exists() else PROJECT_ROOT),
            REFERENCE_FILTER,
        )
        if not path:
            return
        try:
            profile = load_standard_reference(path)
        except (GlazeUniformityError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "载入标准样失败", str(exc))
            return
        self.set_standard_reference(profile)
        try:
            config = self._config_from_ui()
            assert_reference_compatible(profile, config)
        except (ValueError, ReferenceCompatibilityError) as exc:
            QMessageBox.warning(self, "标准样与当前设置不兼容", str(exc))
        else:
            self.statusBar().showMessage(f"已载入标准样参考：{profile.name}", 5000)

    def _choose_save_reference(self) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "提示", "请先打开作为标准样的图像。")
            return
        try:
            config = self._config_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "当前参数无效", str(exc))
            return
        if config.roi.mode == "manual" and config.roi.rect is None:
            QMessageBox.information(self, "提示", "请先在图像上框选标准样 ROI。")
            return
        default_name = self._image_path.stem if self._image_path is not None else "标准样"
        name, accepted = QInputDialog.getText(
            self, "标准样名称", "标准样名称：", text=default_name
        )
        if not accepted:
            return
        name = name.strip()
        if not name:
            QMessageBox.warning(self, "名称为空", "标准样名称不能为空。")
            return

        reference_dir = PROJECT_ROOT / "references"
        reference_dir.mkdir(parents=True, exist_ok=True)
        default_path = reference_dir / f"{safe_filename(name)}.json"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "保存标准样参考", str(default_path), REFERENCE_FILTER
        )
        if not save_path:
            return
        save_path = _ensure_json_suffix(save_path)
        background_path = (
            self._background_path if config.roi.mode == "auto" else None
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            profile = create_standard_reference(
                self._image_path,
                config,
                background_path=background_path,
                name=name,
            )
            save_standard_reference(profile, save_path)
        except (GlazeUniformityError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "保存标准样失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.set_standard_reference(profile)
        self.statusBar().showMessage(f"标准样参考已保存：{save_path}", 5000)
        QMessageBox.information(
            self, "标准样已保存", f"标准样参考已保存并设为当前参考：\n{save_path}"
        )

    def _choose_load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "载入测量配置", str(PROJECT_ROOT / "configs"), CONFIG_FILTER
        )
        if not path:
            return
        try:
            self.load_configuration(path)
        except (GlazeUniformityError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "载入配置失败", str(exc))
        else:
            self.statusBar().showMessage(f"已载入配置：{path}", 5000)

    def load_configuration(self, path: str | Path) -> None:
        config = load_config(path)
        config.validate()
        self._config = config
        self._syncing = True
        try:
            self._sync_widgets_from_config()
        finally:
            self._syncing = False
        if (
            self._manual_roi is not None
            and self._image_metadata is not None
            and not self._roi_fits(
                self._manual_roi, self._image_metadata.width, self._image_metadata.height
            )
        ):
            self._manual_roi = None
        self._update_roi_controls()
        self._update_grid_controls()
        self._update_standard_label()
        self._invalidate_result()
        self._update_action_states()

    def _choose_save_config(self) -> None:
        try:
            config = self._config_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "当前参数无效", str(exc))
            return
        config_dir = PROJECT_ROOT / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "保存测量配置", str(config_dir / "my_config.json"), CONFIG_FILTER
        )
        if not path:
            return
        path = _ensure_json_suffix(path)
        try:
            save_config(config, path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "保存配置失败", str(exc))
            return
        self._config = config
        self.statusBar().showMessage(f"配置已保存：{path}", 5000)

    def _on_repeat_clicked(self) -> None:
        if self._image_path is None:
            QMessageBox.information(self, "提示", "请先打开一张代表性图像并设置 ROI。")
            return
        try:
            config = self._config_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "当前参数无效", str(exc))
            return
        if config.roi.mode == "manual" and config.roi.rect is None:
            QMessageBox.information(self, "提示", "手动 ROI 模式需要先框选 ROI。")
            return
        if config.reference_mode == "standard" and self._standard_reference is None:
            QMessageBox.information(
                self, "提示", "标准样模式需要先载入或创建标准样参考。"
            )
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择重复测量的图像", self._start_dir(), IMAGE_FILTER
        )
        if not paths:
            return
        background_path = (
            self._background_path if config.roi.mode == "auto" else None
        )
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            _, summary = analyze_group(
                paths,
                config,
                background_path=background_path,
                standard_reference=(
                    self._standard_reference
                    if config.reference_mode == "standard"
                    else None
                ),
            )
        except (GlazeUniformityError, OSError, ValueError) as exc:
            QMessageBox.warning(self, "重复测量失败", str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.critical(self, "重复测量失败", f"发生未预期错误：{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        dialog = RepeatabilityDialog(summary, self)
        dialog.exec()

    def _on_export_clicked(self) -> None:
        if self._result is None:
            QMessageBox.information(self, "提示", "请先运行测量。")
            return
        base = PROJECT_ROOT / "outputs"
        base.mkdir(parents=True, exist_ok=True)
        directory = QFileDialog.getExistingDirectory(
            self, "选择导出目录", str(base)
        )
        if not directory:
            return
        target = unique_export_directory(directory, prefix="测量")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            export_bundle(self._result, target)
        except Exception as exc:  # noqa: BLE001 - 界面统一提示
            QMessageBox.critical(self, "导出失败", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()
        QMessageBox.information(
            self, "导出完成", f"已导出热力图、HSV 直方图、CSV、JSON 与 Word 报告到：\n{target}"
        )

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "操作说明",
            "1. 通过“文件 → 打开图像”载入 PNG/JPG/TIFF 图片。\n"
            "2. 在“图像 / ROI”页左键拖拽框选样品 ROI；或选择自动 ROI"
            "（可选空白背景图）。\n"
            "3. 选择参考模式：整图均值用于图内均匀性；标准样模式需先载入或创建标准样参考。\n"
            "4. 设置网格与阈值，点击“运行测量”。\n"
            "5. 查看热力图、HSV 直方图（辅助）、逐块数据与结果摘要，点击“导出全部”输出"
            "热力图与 HSV 直方图 PNG、CSV、JSON、Word 报告。\n"
            "6. 选择多张同尺寸、同位置图像点击“重复测量（多图）”"
            "可计算各项指标的均值与样本标准差。\n\n"
            "视图操作：滚轮缩放，右键拖动平移，双击适应窗口。\n\n"
            "限制：相机采集接口已预留但未接入；ΔE00 0.8/1.5 与 HSV 档位"
            "为内控默认值，未完成实物计量标定；未嵌入 ICC 的图像按 sRGB 解释；"
            "16 位图像暂不支持。",
        )

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            f"关于 {APP_TITLE}",
            f"{APP_TITLE}  v{__version__}\n\n"
            "核心定量：CIELAB + CIEDE2000（float64）；\n"
            "辅助筛查：HSV 直方图相关；\n"
            "输出：热力图/HSV 直方图 PNG、分区/直方图 CSV、指标 JSON、Word 报告；\n"
            "相机采集接口：已预留，尚未接入。\n\n"
            "阈值与 HSV 档位为可配置内控默认值，待实物样件标定。",
        )


def main() -> int:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)
    app.setApplicationDisplayName(APP_TITLE)
    try:
        app.setStyle("Fusion")
    except Exception:
        pass
    window = MainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
