"""HSV 直方图辅助输出。

图中参考分布来自 result.reference.hsv；分块均值与 P5–P95 带来自
result.hsv_histograms。H 使用未对齐的原始色相直方图，相关性计算中的
色相圆周对齐与此图无关。图表顶部始终显示“辅助指标、不参与定级”的提示。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

from ..core.hsv import HSV_LEVEL_LABELS, HsvHistogramData
from ..core.models import MeasurementResult

_CJK_FONT_NAMES = (
    "Microsoft YaHei",
    "SimHei",
    "DengXian",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "SimSun",
)
_HSV_LEVEL_STYLES: dict[str | None, tuple[str, str]] = {
    "good": ("#1E7A3C", "#E8F5E9"),
    "acceptable": ("#0B4F7A", "#E3F2FD"),
    "warning": ("#8A4B00", "#FFF4E0"),
    "alarm": ("#9B1C1C", "#FDE8E8"),
    None: ("#555555", "#F2F2F2"),
}
_HSV_LEVEL_EN = {
    "good": "Good",
    "acceptable": "Acceptable",
    "warning": "Warning",
    "alarm": "Alarm",
}
_REFERENCE_COLOR = "#1F3A5F"
_MEAN_COLOR = "#C2571A"
_BAND_COLOR = "#E69F00"


def _cjk_font_family() -> str | None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in _CJK_FONT_NAMES:
        if name in available:
            return name
    return None


def _optional(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _banner_texts(
    result: MeasurementResult, *, chinese: bool
) -> tuple[str, str]:
    hsv = result.hsv
    level = hsv.level
    if chinese:
        level_text = HSV_LEVEL_LABELS.get(level, level) if level is not None else "不可用"
        headline = f"【辅助指标】HSV 直方图辅助筛查：{level_text}"
    else:
        level_text = _HSV_LEVEL_EN.get(level, "Unavailable") if level is not None else "Unavailable"
        headline = f"[AUXILIARY] HSV histogram screening: {level_text}"

    reference_label = "整图均值" if result.reference.mode == "image_mean" else "标准样"
    if not chinese:
        reference_label = "image mean" if result.reference.mode == "image_mean" else "standard"
    mean_text = _optional(hsv.block_r_mean)
    min_text = _optional(hsv.block_r_min)
    blocks_text = str(result.summary.n_blocks_valid)
    if chinese:
        detail = (
            "仅作预警，不参与最终等级判定　|　"
            f"综合相关均值 {mean_text}，最低 {min_text}　|　"
            f"有效分块 {blocks_text}　|　参考：{reference_label}"
        )
    else:
        detail = (
            "Auxiliary warning only - never determines the final grade  |  "
            f"mean r {mean_text}, min r {min_text}  |  "
            f"valid blocks {blocks_text}  |  reference: {reference_label}"
        )
    if result.hsv_histograms is None:
        detail += "　|　分块直方图统计不可用" if chinese else "  |  block histogram statistics unavailable"
    if level is None:
        detail += "　|　相关不可用，请结合 ΔE00 与图像复核" if chinese else "  |  correlation unavailable; review ΔE00 and image"
    return headline, detail


def _draw_channel(
    axes,
    centers: np.ndarray,
    reference: np.ndarray | None,
    mean: np.ndarray | None,
    p5: np.ndarray | None,
    p95: np.ndarray | None,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    xlim: tuple[float, float],
    ticks: list[float],
    ticklabels: list[str],
    empty_note: str,
    legend: tuple[str, str, str],
    show_legend: bool,
    available_note: str | None = None,
) -> None:
    has_reference = reference is not None
    has_block = mean is not None and p5 is not None and p95 is not None
    if has_reference:
        axes.plot(
            centers,
            np.asarray(reference, dtype=np.float64),
            color=_REFERENCE_COLOR,
            linewidth=1.9,
            label=legend[0],
            zorder=3,
        )
    if has_block:
        axes.fill_between(
            centers,
            np.asarray(p5, dtype=np.float64),
            np.asarray(p95, dtype=np.float64),
            color=_BAND_COLOR,
            alpha=0.25,
            linewidth=0.0,
            label=legend[2],
            zorder=1,
        )
        axes.plot(
            centers,
            np.asarray(mean, dtype=np.float64),
            color=_MEAN_COLOR,
            linewidth=1.5,
            linestyle="--",
            label=legend[1],
            zorder=4,
        )
    if not has_reference and not has_block:
        axes.text(
            0.5,
            0.55,
            empty_note,
            transform=axes.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            color="#777777",
        )
    axes.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
    axes.set_xlabel(xlabel, fontsize=9.5)
    axes.set_ylabel(ylabel, fontsize=9.5)
    axes.set_xlim(*xlim)
    axes.set_xticks(ticks)
    axes.set_xticklabels(ticklabels)
    axes.set_ylim(bottom=0.0)
    axes.tick_params(labelsize=8.5)
    axes.grid(axis="y", color="#B8B8B8", linewidth=0.5, alpha=0.45)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    if available_note:
        axes.text(
            1.0,
            1.015,
            available_note,
            transform=axes.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            color="#666666",
        )
    if show_legend:
        handles = [
            Line2D([0], [0], color=_REFERENCE_COLOR, linewidth=1.9),
            Line2D([0], [0], color=_MEAN_COLOR, linewidth=1.5, linestyle="--"),
            Patch(facecolor=_BAND_COLOR, alpha=0.25, linewidth=0.0),
        ]
        axes.legend(
            handles,
            list(legend),
            loc="upper right",
            ncol=3,
            fontsize=8.2,
            framealpha=0.92,
            borderpad=0.3,
            columnspacing=0.9,
            handlelength=1.8,
        )


def _channel_stats(
    data: HsvHistogramData | None, channel: str
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    if data is None:
        return None, None, None
    return (
        getattr(data, f"mean_{channel}"),
        getattr(data, f"p5_{channel}"),
        getattr(data, f"p95_{channel}"),
    )


def render_hsv_histogram(
    result: MeasurementResult,
    output_path: str | Path,
    *,
    dpi: int = 200,
) -> Path:
    """生成 H/S/V 三联直方图 PNG，并在顶部显示醒目的辅助指标提示。"""
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    output = Path(output_path)
    hsv_config = result.config.hsv
    reference_hsv = result.reference.hsv
    data = result.hsv_histograms

    cjk_family = _cjk_font_family()
    chinese = cjk_family is not None
    accent, fill = _HSV_LEVEL_STYLES.get(result.hsv.level, _HSV_LEVEL_STYLES[None])
    headline, detail = _banner_texts(result, chinese=chinese)
    if chinese:
        legend = ("参考分布", "分块均值（面积加权）", "P5–P95 区间")
        ylabel = "归一化频率"
        reference_label = "整图均值" if result.reference.mode == "image_mean" else "标准样"
        footer = (
            f"注：H 仅统计 S≥{hsv_config.min_saturation:g} 的像素并以饱和度加权；S/V 为有效像素计数归一化。"
            f"参考分布来自{reference_label}。本图显示未对齐的原始色相分布；"
            "相关系数计算时 H 按参考色相圆周均值对齐。"
        )
        h_title, s_title, v_title = "H — 色相", "S — 饱和度", "V — 明度"
        h_xlabel = "色相 H（°，饱和度加权）"
        s_xlabel = "饱和度 S（%）"
        v_xlabel = "明度 V（%）"
        hue_empty = "有效饱和像素不足，色相直方图不可用"
        sv_empty = "直方图数据不可用"
        h_available = (
            f"H 可用分块 {data.n_hue_blocks}/{data.n_blocks}" if data is not None else None
        )
        s_available = (
            f"S 可用分块 {data.n_s_blocks}/{data.n_blocks}" if data is not None else None
        )
        v_available = (
            f"V 可用分块 {data.n_v_blocks}/{data.n_blocks}" if data is not None else None
        )
    else:
        legend = ("Reference", "Block mean (area-weighted)", "P5–P95 range")
        ylabel = "Normalized frequency"
        reference_label = "image mean" if result.reference.mode == "image_mean" else "standard"
        footer = (
            f"Note: H includes S≥{hsv_config.min_saturation:g} pixels and is saturation-weighted; "
            "S/V are normalized pixel counts. The reference distribution is from the "
            f"{reference_label}. Raw (unaligned) hue distributions are shown; correlation aligns H "
            "to the reference circular hue mean."
        )
        h_title, s_title, v_title = "H - hue", "S - saturation", "V - value"
        h_xlabel = "Hue H (degrees, saturation-weighted)"
        s_xlabel = "Saturation S (%)"
        v_xlabel = "Value V (%)"
        hue_empty = "Insufficient saturated pixels; hue histogram unavailable"
        sv_empty = "Histogram data unavailable"
        h_available = (
            f"H blocks {data.n_hue_blocks}/{data.n_blocks}" if data is not None else None
        )
        s_available = (
            f"S blocks {data.n_s_blocks}/{data.n_blocks}" if data is not None else None
        )
        v_available = (
            f"V blocks {data.n_v_blocks}/{data.n_blocks}" if data is not None else None
        )

    fonts = ([cjk_family] if cjk_family else []) + ["DejaVu Sans"]
    rc = {"font.family": "sans-serif", "font.sans-serif": fonts, "axes.unicode_minus": False}
    with mpl.rc_context(rc):
        figure = Figure(figsize=(11.2, 7.9), dpi=dpi, layout="constrained")
        FigureCanvasAgg(figure)
        grid = figure.add_gridspec(3, 2, height_ratios=[0.25, 1.05, 0.95])
        banner_axes = figure.add_subplot(grid[0, :])
        banner_axes.axis("off")
        h_axes = figure.add_subplot(grid[1, :])
        s_axes = figure.add_subplot(grid[2, 0])
        v_axes = figure.add_subplot(grid[2, 1])

        banner_axes.add_patch(
            FancyBboxPatch(
                (0.004, 0.03),
                0.992,
                0.94,
                boxstyle="round,pad=0.01,rounding_size=0.025",
                transform=banner_axes.transAxes,
                facecolor=fill,
                edgecolor=accent,
                linewidth=1.4,
                clip_on=False,
                zorder=0,
            )
        )
        banner_axes.text(
            0.5,
            0.66,
            headline,
            transform=banner_axes.transAxes,
            ha="center",
            va="center",
            fontsize=13.5,
            fontweight="bold",
            color=accent,
        )
        banner_axes.text(
            0.5,
            0.24,
            detail,
            transform=banner_axes.transAxes,
            ha="center",
            va="center",
            fontsize=9.2,
            color="#333333",
        )

        h_centers = (np.arange(hsv_config.hue_bins) + 0.5) / hsv_config.hue_bins * 360.0
        sv_centers = (np.arange(hsv_config.sv_bins) + 0.5) / hsv_config.sv_bins * 100.0
        h_mean, h_p5, h_p95 = _channel_stats(data, "h")
        s_mean, s_p5, s_p95 = _channel_stats(data, "s")
        v_mean, v_p5, v_p95 = _channel_stats(data, "v")
        has_h_data = reference_hsv.hist_h is not None or h_mean is not None

        _draw_channel(
            h_axes,
            h_centers,
            reference_hsv.hist_h,
            h_mean,
            h_p5,
            h_p95,
            title=h_title,
            xlabel=h_xlabel,
            ylabel=ylabel,
            xlim=(0.0, 360.0),
            ticks=[0.0, 90.0, 180.0, 270.0, 360.0],
            ticklabels=["0°", "90°", "180°", "270°", "360°"],
            empty_note=hue_empty,
            legend=legend,
            show_legend=has_h_data,
            available_note=h_available,
        )
        _draw_channel(
            s_axes,
            sv_centers,
            reference_hsv.hist_s,
            s_mean,
            s_p5,
            s_p95,
            title=s_title,
            xlabel=s_xlabel,
            ylabel=ylabel,
            xlim=(0.0, 100.0),
            ticks=[0.0, 25.0, 50.0, 75.0, 100.0],
            ticklabels=["0%", "25%", "50%", "75%", "100%"],
            empty_note=sv_empty,
            legend=legend,
            show_legend=not has_h_data,
            available_note=s_available,
        )
        _draw_channel(
            v_axes,
            sv_centers,
            reference_hsv.hist_v,
            v_mean,
            v_p5,
            v_p95,
            title=v_title,
            xlabel=v_xlabel,
            ylabel=ylabel,
            xlim=(0.0, 100.0),
            ticks=[0.0, 25.0, 50.0, 75.0, 100.0],
            ticklabels=["0%", "25%", "50%", "75%", "100%"],
            empty_note=sv_empty,
            legend=legend,
            show_legend=False,
            available_note=v_available,
        )
        figure.supxlabel(footer, fontsize=8.0, color="#555555")

        output.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output.with_name(output.name + ".tmp")
        figure.savefig(
            temp_path,
            format="png",
            dpi=dpi,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.08,
        )
        temp_path.replace(output)
        figure.clear()
    return output
