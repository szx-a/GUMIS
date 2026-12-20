"""Word 测量报告输出。"""

from __future__ import annotations

from pathlib import Path
import tempfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt, RGBColor
from PIL import Image

from ..core.hsv import HSV_LEVEL_LABELS
from ..core.models import MeasurementResult
from ..formatting import format_percent
from .heatmap import render_heatmap
from .hsv_histogram import render_hsv_histogram

_GRAY = RGBColor(0x59, 0x59, 0x59)
_GRADE_COLORS = {
    "优秀": RGBColor(0x1E, 0x7A, 0x3C),
    "合格": RGBColor(0xB4, 0x6A, 0x00),
    "不合格": RGBColor(0xC0, 0x00, 0x00),
}
_HSV_LEVEL_COLORS: dict[str | None, tuple[RGBColor, str]] = {
    "good": (RGBColor(0x1E, 0x7A, 0x3C), "E8F5E9"),
    "acceptable": (RGBColor(0x0B, 0x4F, 0x7A), "E3F2FD"),
    "warning": (RGBColor(0x8A, 0x4B, 0x00), "FFF4E0"),
    "alarm": (RGBColor(0x9B, 0x1C, 0x1C), "FDE8E8"),
    None: (RGBColor(0x55, 0x55, 0x55), "F2F2F2"),
}
_REFERENCE_MODE_LABELS = {
    "image_mean": "整图均值（均匀性等级）",
    "standard": "标准样（符合性等级）",
}
_ROI_METHOD_LABELS = {
    "manual_rect": "手动矩形 ROI",
    "auto_border": "自动 ROI（图像边缘背景统计）",
    "auto_background": "自动 ROI（空白背景图）",
}


def _ensure_rfonts(rpr):
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    return rfonts


def _set_style_font(style, latin: str, east_asia: str) -> None:
    style.font.name = latin
    rpr = style.element.get_or_add_rPr()
    _ensure_rfonts(rpr).set(qn("w:eastAsia"), east_asia)


def _set_run_font(
    run,
    size: float,
    *,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor | None = None,
    east_asia: str = "宋体",
) -> None:
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    _ensure_rfonts(rpr).set(qn("w:eastAsia"), east_asia)


def _new_document() -> Document:
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    normal = document.styles["Normal"]
    _set_style_font(normal, "Calibri", "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        try:
            style = document.styles[name]
        except KeyError:
            continue
        _set_style_font(style, "Calibri", "微软雅黑")
    return document


def _add_text(
    document: Document,
    text: str,
    *,
    size: float = 10.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor | None = None,
    align=None,
):
    paragraph = document.add_paragraph()
    if align is not None:
        paragraph.alignment = align
    run = paragraph.add_run(text)
    _set_run_font(run, size, bold=bold, italic=italic, color=color)
    return paragraph


def _shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), fill)
    tc_pr.append(shading)


def _set_cell(cell, value, *, bold: bool = False, align=None, size: float = 9.0) -> None:
    paragraph = cell.paragraphs[0]
    for existing in list(paragraph.runs):
        existing._element.getparent().remove(existing._element)
    if align is not None:
        paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(str(value))
    _set_run_font(run, size, bold=bold)


def _add_table(document: Document, headers: tuple[str, ...], rows: list[tuple[object, ...]]):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        _set_cell(cell, header, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        _shade_cell(cell, "D9E2F3")
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            _set_cell(cells[index], value)
    return table


def _add_kv_table(document: Document, rows: list[tuple[str, object]]):
    table = document.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for label, value in rows:
        cells = table.add_row().cells
        _set_cell(cells[0], label, bold=True)
        _shade_cell(cells[0], "F2F2F2")
        _set_cell(cells[1], value)
    return table


def _fmt(value: float | None, digits: int = 4, empty: str = "—") -> str:
    if value is None:
        return empty
    return f"{float(value):.{digits}f}"


def _fmt_g(value: float | int | None, empty: str = "—") -> str:
    if value is None:
        return empty
    return f"{value:g}"


def _pct(value: float | None, digits: int = 2, empty: str = "—") -> str:
    return format_percent(value, digits=digits, empty=empty)


def _hsv_level_label(level: str | None) -> str:
    if level is None:
        return "不可用"
    return HSV_LEVEL_LABELS.get(level, level)


def _add_hsv_callout(document, result: MeasurementResult):
    """在判定结果区插入醒目的 HSV 辅助指标提示卡片。"""
    hsv = result.hsv
    thresholds = result.config.thresholds
    accent, fill = _HSV_LEVEL_COLORS.get(hsv.level, _HSV_LEVEL_COLORS[None])
    table = document.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    _shade_cell(cell, fill)
    headline = cell.paragraphs[0]
    headline.paragraph_format.space_before = Pt(2)
    headline.paragraph_format.space_after = Pt(2)
    run = headline.add_run(f"【辅助指标】HSV 辅助筛查：{_hsv_level_label(hsv.level)}")
    _set_run_font(run, 11, bold=True, color=accent, east_asia="微软雅黑")
    run = headline.add_run("　仅作预警，不参与最终等级判定")
    _set_run_font(run, 9.5, bold=True, color=accent)
    detail = cell.add_paragraph()
    detail.paragraph_format.space_before = Pt(0)
    detail.paragraph_format.space_after = Pt(3)
    if hsv.block_r_min is None:
        detail_text = "直方图相关系数不可用，未作预警；请结合 ΔE00 与图像复核。"
    else:
        detail_text = (
            f"综合相关最低值 {_fmt(hsv.block_r_min)}；"
            f"综合相关均值 {_fmt(hsv.block_r_mean)}；"
            f"低于 {thresholds.hsv_warning:g} 的面积占比 "
            f"{_pct(hsv.area_share_below_warning)}。完整数值与直方图见第四节。"
        )
    run = detail.add_run(detail_text)
    _set_run_font(run, 9.5, color=RGBColor(0x33, 0x33, 0x33))
    return table


def _roi_text(result: MeasurementResult) -> str:
    labels = {
        "manual": "手动",
        "auto": "自动",
    }
    method = _ROI_METHOD_LABELS.get(result.roi.method, result.roi.method)
    parts = [f"{labels.get(result.roi.mode, result.roi.mode)}（{method}）"]
    parts.append(f"面积占全图 {_pct(result.roi.foreground_ratio)}")
    if result.roi.threshold_de is not None:
        parts.append(f"自动阈值 ΔE00={_fmt(result.roi.threshold_de)}")
    return "；".join(parts)


def _color_processing_text(result: MeasurementResult) -> str:
    parts: list[str] = []
    if result.image.icc_profile:
        parts.append(f"ICC → sRGB（{result.image.icc_profile}）")
    else:
        parts.append("未嵌入 ICC，按 sRGB 解释")
    if result.image.alpha_composited:
        parts.append("透明通道在线性光空间按白色背景合成")
    if result.image.exif_transposed:
        parts.append("已应用 EXIF 方向")
    return "；".join(parts)


def _add_picture(document: Document, image_file: Path) -> None:
    section = document.sections[0]
    max_width = int(section.page_width - section.left_margin - section.right_margin)
    max_height = int(section.page_height * 0.62)
    with Image.open(image_file) as image:
        pixel_width, pixel_height = image.size
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError("图像尺寸无效")
    scale = min(max_width / pixel_width, max_height / pixel_height)
    width = Emu(int(pixel_width * scale))
    document.add_picture(str(image_file), width=width)
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def write_docx_report(
    result: MeasurementResult,
    output_path: str | Path,
    *,
    heatmap_path: str | Path | None = None,
    hsv_histogram_path: str | Path | None = None,
) -> Path:
    """生成 Word 测量报告。

    heatmap_path / hsv_histogram_path 为空时会在临时目录生成对应图像，
    不留下额外文件。报告包含判定、测量信息、ΔE00 定量结果、HSV 辅助筛查、
    HSV 直方图与热力图、
    最差分块、判定与测量参数以及数据说明。
    """
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    output = Path(output_path)
    temp_context = None
    try:
        temp_directory = None
        if heatmap_path is None or hsv_histogram_path is None:
            temp_context = tempfile.TemporaryDirectory(prefix="glaze_report_")
            temp_directory = Path(temp_context.name)
        if heatmap_path is None:
            assert temp_directory is not None
            heatmap_file = render_heatmap(result, temp_directory / "heatmap.png")
        else:
            heatmap_file = Path(heatmap_path)
            if not heatmap_file.is_file():
                raise FileNotFoundError(f"热力图文件不存在：{heatmap_file}")
        if hsv_histogram_path is None:
            assert temp_directory is not None
            hsv_histogram_file = render_hsv_histogram(
                result, temp_directory / "hsv_histogram.png"
            )
        else:
            hsv_histogram_file = Path(hsv_histogram_path)
            if not hsv_histogram_file.is_file():
                raise FileNotFoundError(f"HSV 直方图文件不存在：{hsv_histogram_file}")

        document = _new_document()
        document.core_properties.title = "釉面匀度图像测量报告"
        document.core_properties.subject = "釉面颜色均匀性测量"
        document.core_properties.author = "釉面匀度图像测量系统"

        title = document.add_heading("釉面匀度图像测量报告", level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        subtitle = _add_text(
            document,
            f"测量时间：{result.created_at}    软件版本：{result.software_version}",
            size=9,
            color=_GRAY,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        subtitle.paragraph_format.space_after = Pt(8)

        document.add_heading("一、判定结果", level=1)
        verdict = document.add_paragraph()
        verdict_run = verdict.add_run(f"{result.grade.kind}：{result.grade.label}")
        _set_run_font(
            verdict_run,
            16,
            bold=True,
            color=_GRADE_COLORS.get(result.grade.label),
            east_asia="微软雅黑",
        )
        for reason in result.grade.reasons:
            document.add_paragraph(reason)
        _add_hsv_callout(document, result)
        if result.warnings:
            document.add_heading("提示与警示", level=2)
            for warning in result.warnings:
                _add_text(document, f"• {warning}", size=9.5)

        document.add_heading("二、测量信息", level=1)
        lab = result.reference.lab
        info_rows: list[tuple[str, object]] = [
            ("测量时间", result.created_at),
            ("软件版本", result.software_version),
            ("图像文件", result.image.source_path),
            ("图像 SHA-256", result.image.file_sha256 or "—"),
            ("图像尺寸", f"{result.image.width} × {result.image.height} px"),
            (
                "参考模式",
                _REFERENCE_MODE_LABELS.get(result.reference.mode, result.reference.mode),
            ),
            ("参考色 (L*, a*, b*)", f"{lab[0]:.4f}, {lab[1]:.4f}, {lab[2]:.4f}"),
        ]
        if result.reference.mode == "standard":
            source_name = (result.reference.source or {}).get("name")
            if source_name:
                info_rows.append(("标准样名称", str(source_name)))
        if result.background_image is not None:
            info_rows.append(("背景图像", result.background_image.source_path))
        info_rows.extend(
            [
                ("颜色处理", _color_processing_text(result)),
                ("ROI 方式", _roi_text(result)),
                (
                    "ROI 外接框",
                    "x0={}, y0={}, x1={}, y1={}（右下开区间）".format(*result.roi.bbox),
                ),
            ]
        )
        _add_kv_table(document, info_rows)

        document.add_heading("三、ΔE00 定量结果", level=1)
        thresholds = result.config.thresholds
        de_summary = result.summary.delta_e00
        de_rows: list[tuple[str, object]] = [
            (
                "有效分块 / 总块数",
                f"{result.summary.n_blocks_valid} / {result.summary.n_blocks_total}",
            ),
            ("有效分析面积", f"{result.summary.analyzed_area_px:,} px"),
            ("ROI 面积", f"{result.summary.roi_area_px:,} px"),
            ("有效分析面积占 ROI", _pct(result.summary.analyzed_ratio_of_roi)),
            (
                "剔除伪影像素",
                f"{result.summary.artifact_px:,} px（{result.summary.artifact_components} 个连通域）",
            ),
            ("ΔE00 均值", _fmt(de_summary.mean)),
            ("ΔE00 中位数", _fmt(de_summary.median)),
            ("ΔE00 方差", _fmt(de_summary.variance, 6)),
            ("ΔE00 标准差", _fmt(de_summary.std)),
            ("ΔE00 最小值", _fmt(de_summary.minimum)),
            ("ΔE00 最大值", _fmt(de_summary.maximum)),
            ("ΔE00 极差", _fmt(de_summary.range)),
            ("ΔE00 P95", _fmt(de_summary.p95)),
            (
                f"ΔE00 ≤ {thresholds.excellent_de:g} 面积占比",
                _pct(de_summary.share_le_excellent),
            ),
            (
                f"ΔE00 ≤ {thresholds.acceptable_de:g} 面积占比",
                _pct(de_summary.share_le_acceptable),
            ),
            (
                f"ΔE00 > {thresholds.acceptable_de:g} 面积占比",
                _pct(de_summary.share_gt_acceptable),
            ),
        ]
        _add_kv_table(document, de_rows)
        _add_text(
            document,
            "面积占比按有效分块的有效像素面积加权；有效像素不足的分块不参与统计。",
            size=9,
            color=_GRAY,
        )

        document.add_heading("四、HSV 直方图辅助筛查（不参与最终等级判定）", level=1)
        _add_text(
            document,
            "【辅助指标】HSV 直方图及相关性仅用于辅助预警，不参与最终等级判定；"
            "最终等级只由 CIELAB ΔE00 面积占比规则决定。",
            size=10,
            bold=True,
        )
        _add_picture(document, hsv_histogram_file)
        caption = _add_text(
            document,
            "图 1  HSV 直方图（辅助筛查；实线为参考分布，虚线为分块面积加权均值，"
            "阴影为分块间 P5–P95）",
            size=9,
            italic=True,
            color=_GRAY,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        caption.paragraph_format.space_after = Pt(8)
        _add_text(
            document,
            f"直方图说明：S、V 为有效像素计数归一化；H 仅统计 S≥"
            f"{result.config.hsv.min_saturation:g} 的像素并以饱和度加权。"
            "参考分布来自"
            f"{'整图均值' if result.reference.mode == 'image_mean' else '标准样'}。"
            "图中 H 为未对齐的原始色相分布；相关系数计算时按参考色相圆周均值对齐。",
            size=9,
            color=_GRAY,
        )
        hsv = result.hsv
        hsv_rows: list[tuple[str, object]] = [
            ("预警等级", _hsv_level_label(hsv.level)),
            ("综合相关均值", _fmt(hsv.block_r_mean)),
            ("综合相关最低值", _fmt(hsv.block_r_min)),
            ("综合相关 P5", _fmt(hsv.block_r_p5)),
            ("综合相关最大值", _fmt(hsv.block_r_max)),
            (
                "H / S / V 相关均值",
                " / ".join(_fmt(value) for value in (hsv.mean_r_h, hsv.mean_r_s, hsv.mean_r_v)),
            ),
            (
                "分块间相关均值 / 最低值",
                f"{_fmt(hsv.pairwise_r_mean)} / {_fmt(hsv.pairwise_r_min)}"
                f"（{hsv.pairwise_pairs} 对）",
            ),
            (
                f"低于 {thresholds.hsv_warning:g} 的面积占比",
                _pct(hsv.area_share_below_warning),
            ),
            ("参与相关统计的分块数", hsv.n_blocks_correlated),
        ]
        _add_kv_table(document, hsv_rows)
        _add_text(
            document,
            f"预警档位：r ≥ {thresholds.hsv_good:g} 好；"
            f"{thresholds.hsv_acceptable:g} ≤ r < {thresholds.hsv_good:g} 可接受；"
            f"{thresholds.hsv_warning:g} ≤ r < {thresholds.hsv_acceptable:g} 预警；"
            f"r < {thresholds.hsv_warning:g} 报警。",
            size=9,
            color=_GRAY,
        )

        document.add_heading("五、空间热力图", level=1)
        _add_picture(document, heatmap_file)
        caption = _add_text(
            document,
            "图 2  ΔE00 空间热力图（灰色块为有效面积不足的无效分块）",
            size=9,
            italic=True,
            color=_GRAY,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )
        caption.paragraph_format.space_after = Pt(8)

        document.add_heading("六、最差分块（前 10）", level=1)
        valid_blocks = [
            block
            for block in result.blocks
            if block.is_valid and block.delta_e00 is not None
        ]
        valid_blocks.sort(key=lambda block: float(block.delta_e00), reverse=True)
        if valid_blocks:
            top_rows: list[tuple[object, ...]] = []
            for index, block in enumerate(valid_blocks[:10], start=1):
                mean_l, mean_a, mean_b = (
                    block.mean_lab if block.mean_lab is not None else (None, None, None)
                )
                top_rows.append(
                    (
                        index,
                        block.row + 1,
                        block.col + 1,
                        _fmt(block.delta_e00),
                        f"{block.valid_px:,}",
                        _fmt(mean_l, 3),
                        _fmt(mean_a, 3),
                        _fmt(mean_b, 3),
                    )
                )
            _add_table(
                document,
                ("排名", "行", "列", "ΔE00", "有效面积 (px)", "L*", "a*", "b*"),
                top_rows,
            )
            _add_text(
                document,
                "按 ΔE00 从高到低排序；分块行列号从 1 开始；完整逐块数据见 分区数据.csv。",
                size=9,
                color=_GRAY,
            )
        else:
            document.add_paragraph("没有有效分块。")

        document.add_heading("七、判定与测量参数", level=1)
        grid_config = result.config.grid
        if grid_config.mode == "fixed":
            grid_text = (
                f"固定 {grid_config.rows}×{grid_config.cols}"
                f"（实际 {result.summary.grid_rows}×{result.summary.grid_cols}）"
            )
        else:
            grid_text = (
                f"自适应目标块尺寸 {grid_config.adaptive_block_size_px} px"
                f"（实际 {result.summary.grid_rows}×{result.summary.grid_cols}）"
            )
        required = 1.0 - thresholds.tolerance_ratio
        required_pct = f"{required * 100:.2f}%"
        rule_text = (
            f"优秀：ΔE00≤{thresholds.excellent_de:g} 面积占比≥{required_pct}，"
            f"且无 ΔE00>{thresholds.acceptable_de:g} 区域；"
            f"合格：ΔE00≤{thresholds.acceptable_de:g} 面积占比≥{required_pct}；否则不合格。"
        )
        preprocess = result.config.preprocess
        if (
            preprocess.artifact_max_area_px <= 0
            or preprocess.artifact_delta_e_threshold <= 0
        ):
            artifact_text = "关闭"
        else:
            artifact_text = (
                f"局部中值 {preprocess.artifact_local_median_ksize}×"
                f"{preprocess.artifact_local_median_ksize}；"
                f"ΔE00>{preprocess.artifact_delta_e_threshold:g}；"
                f"同色邻域 ΔE00≤{preprocess.artifact_same_color_de:g}；"
                f"面积≤{preprocess.artifact_max_area_px} px"
            )
        hsv_config = result.config.hsv
        parameter_rows: list[tuple[str, object]] = [
            (
                "参考模式",
                _REFERENCE_MODE_LABELS.get(result.reference.mode, result.reference.mode),
            ),
            ("网格", grid_text),
            (
                "ΔE00 优秀 / 合格阈值",
                f"≤ {thresholds.excellent_de:g} / ≤ {thresholds.acceptable_de:g}",
            ),
            ("允许超限面积比例（容差）", _pct(thresholds.tolerance_ratio)),
            ("判定规则", rule_text),
            (
                "HSV 相关档位",
                f"r ≥ {thresholds.hsv_good:g} 好；"
                f"{thresholds.hsv_acceptable:g} ≤ r < {thresholds.hsv_good:g} 可接受；"
                f"{thresholds.hsv_warning:g} ≤ r < {thresholds.hsv_acceptable:g} 预警；"
                f"r < {thresholds.hsv_warning:g} 报警",
            ),
            (
                "HSV 直方图分箱",
                f"H={hsv_config.hue_bins}，S/V={hsv_config.sv_bins}，"
                f"最低饱和度={hsv_config.min_saturation:g}",
            ),
            ("ROI 方式", _roi_text(result)),
            (
                "高斯平滑",
                f"σ={preprocess.gaussian_sigma_px:g} px（线性光空间）",
            ),
            ("伪影剔除", artifact_text),
            ("颜色空间", "sRGB (D65) → CIELAB (D65)，float64"),
            ("配置版本", result.config.schema_version),
        ]
        _add_kv_table(document, parameter_rows)

        document.add_heading("八、数据说明与限制", level=1)
        notes = (
            "颜色按 sRGB（D65）解释并转换至 CIELAB（D65）；ΔE00 按 CIEDE2000 计算，计算全程使用 float64。",
            "面积占比按有效分块的有效像素面积加权；有效像素不足的分块不参与统计。",
            "分块行列号从 1 开始；像素坐标从 0 开始，右下开区间。",
            "0.8 / 1.5 阈值与 HSV 档位为可配置的内控默认值，尚未用实物标准样、色卡和空白背景板完成计量标定；正式使用前需用实物样品标定。",
            "相机接入后必须固定曝光、增益与白平衡，并记录采集参数。",
            "参考色与参考直方图随指标 JSON 一并保存；分块直方图均值/P5/P95 位于 "
            "hsv_histograms 字段。逐块数据见分区数据.csv，直方图分布数据见 HSV直方图数据.csv。",
        )
        for note in notes:
            _add_text(document, f"• {note}", size=9.5)

        output.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output.with_name(output.name + ".tmp")
        document.save(str(temp_path))
        temp_path.replace(output)
        return output
    finally:
        if temp_context is not None:
            temp_context.cleanup()
