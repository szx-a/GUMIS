"""ΔE00 空间热力图输出。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

from ..core.models import MeasurementResult


def heatmap_matrix(result: MeasurementResult) -> np.ndarray:
    """把分块 ΔE00 排列为 rows×cols 矩阵；无效分块为 NaN。"""
    rows = int(result.summary.grid_rows)
    cols = int(result.summary.grid_cols)
    if rows < 1 or cols < 1:
        raise ValueError("网格行列数必须 ≥ 1")
    matrix = np.full((rows, cols), np.nan, dtype=np.float64)
    filled = np.zeros((rows, cols), dtype=bool)
    for block in result.blocks:
        if not (0 <= block.row < rows and 0 <= block.col < cols):
            raise ValueError(f"分块坐标 ({block.row}, {block.col}) 超出网格 {rows}×{cols}")
        if filled[block.row, block.col]:
            raise ValueError(f"分块坐标 ({block.row}, {block.col}) 重复")
        filled[block.row, block.col] = True
        if block.is_valid:
            if block.delta_e00 is None or not np.isfinite(block.delta_e00):
                raise ValueError(f"有效分块 ({block.row}, {block.col}) 缺少有效 ΔE00")
            matrix[block.row, block.col] = float(block.delta_e00)
    if not np.isfinite(matrix).any():
        raise ValueError("没有有效分块，无法绘制热力图")
    return matrix


def _sample_text_color(cmap, normalized_value: float) -> str:
    red, green, blue = cmap(normalized_value)[:3]
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "black" if luminance > 0.55 else "white"


def render_heatmap(
    result: MeasurementResult,
    output_path: str | Path,
    *,
    show_values: bool | None = None,
    dpi: int = 220,
) -> Path:
    """生成分块 ΔE00 热力图 PNG。

    show_values=None 时，在行列都不超过 40 且总块数不超过 400 的情况下标注数值。
    灰色单元格表示有效像素不足的无效分块。
    """
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    output = Path(output_path)
    matrix = heatmap_matrix(result)
    thresholds = result.config.thresholds
    valid = np.isfinite(matrix)
    max_delta = float(np.max(matrix[valid]))
    vmax = max(max_delta, float(thresholds.acceptable_de) * 1.05, 1e-6)
    rows, cols = matrix.shape

    if show_values is None:
        show_values = rows * cols <= 400 and rows <= 40 and cols <= 40

    figure_width = min(14.0, max(5.0, cols * 0.42 + 2.4))
    figure_height = min(12.0, max(4.0, rows * 0.42 + 2.0))
    figure = Figure(figsize=(figure_width, figure_height), dpi=dpi, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(1, 1, 1)

    cmap = colormaps["viridis"].with_extremes(bad="#d9d9d9")
    masked = np.ma.masked_invalid(matrix)
    image = axes.imshow(
        masked,
        cmap=cmap,
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )

    if cols <= 24:
        axes.set_xticks(np.arange(cols))
        axes.set_xticklabels([str(index + 1) for index in range(cols)])
    else:
        axes.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        axes.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: str(int(round(value)) + 1))
        )
    if rows <= 24:
        axes.set_yticks(np.arange(rows))
        axes.set_yticklabels([str(index + 1) for index in range(rows)])
    else:
        axes.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        axes.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: str(int(round(value)) + 1))
        )
    axes.set_xlabel("Block column", fontsize=9)
    axes.set_ylabel("Block row", fontsize=9)
    axes.tick_params(labelsize=8)

    if rows * cols <= 400:
        axes.set_xticks(np.arange(-0.5, cols, 1), minor=True)
        axes.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        axes.grid(which="minor", color="white", linewidth=0.4, alpha=0.55)
        axes.tick_params(which="minor", length=0)

    if show_values:
        normalization = Normalize(vmin=0.0, vmax=vmax)
        font_size = max(5.0, min(9.0, 100.0 / max(rows, cols)))
        for row in range(rows):
            for col in range(cols):
                value = matrix[row, col]
                if not np.isfinite(value):
                    continue
                axes.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    color=_sample_text_color(cmap, normalization(value)),
                    fontweight="bold" if value > thresholds.acceptable_de else "normal",
                )

    mode_text = "image mean" if result.reference.mode == "image_mean" else "standard reference"
    title_lines = [
        f"CIEDE2000 block heatmap — {mode_text}",
        f"thresholds: excellent ≤ {thresholds.excellent_de:g}, "
        f"acceptable ≤ {thresholds.acceptable_de:g}",
    ]
    if not np.all(valid):
        title_lines.append("grey cells = invalid blocks")
    axes.set_title("\n".join(title_lines), fontsize=10.5)

    colorbar = figure.colorbar(image, ax=axes, fraction=0.046, pad=0.03)
    colorbar.set_label("ΔE00", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    tick_values = [float(value) for value in MaxNLocator(nbins=5).tick_values(0.0, vmax)]
    if vmax <= 6.0:
        tick_values.extend([thresholds.excellent_de, thresholds.acceptable_de])
    merged_ticks: list[float] = []
    for value in sorted(tick_values):
        if not 0.0 <= value <= vmax:
            continue
        if not merged_ticks or abs(value - merged_ticks[-1]) > max(1e-6, vmax * 0.01):
            merged_ticks.append(float(value))
    colorbar.set_ticks(merged_ticks)
    colorbar.set_ticklabels([f"{value:g}" for value in merged_ticks])
    for value in (thresholds.excellent_de, thresholds.acceptable_de):
        if 0.0 < value < vmax:
            colorbar.ax.axhline(value, color="white", linewidth=0.9, linestyle="--")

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
