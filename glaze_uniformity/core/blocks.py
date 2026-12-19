"""ROI 分块网格。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..config import GridConfig


@dataclass(frozen=True)
class Block:
    """网格中的一个分块，坐标为原图像素坐标，右下开区间。"""

    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area_px(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class GridLayout:
    """覆盖 ROI 外接框的规则网格。"""

    rows: int
    cols: int
    bbox: tuple[int, int, int, int]
    blocks: tuple[Block, ...]


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """返回布尔掩膜的外接框 (x0, y0, x1, y1)；空掩膜返回 None。"""
    array = np.asarray(mask)
    if array.dtype != np.bool_:
        raise ValueError("mask 必须是布尔数组")
    if array.ndim != 2:
        raise ValueError("mask 必须是二维数组")
    if not bool(np.any(array)):
        return None
    ys, xs = np.nonzero(array)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _even_edges(start: int, stop: int, count: int) -> np.ndarray:
    if count < 1:
        raise ValueError("分块数必须 ≥ 1")
    raw = np.linspace(float(start), float(stop), count + 1)
    edges = np.floor(raw + 0.5).astype(np.int64)
    edges[0] = start
    edges[-1] = stop
    if np.any(np.diff(edges) <= 0):
        raise ValueError("网格边数超过 ROI 像素尺寸，无法保证每个分块非空")
    return edges


def build_grid(mask: np.ndarray, config: GridConfig) -> GridLayout:
    """根据 ROI 掩膜构建固定或自适应分块网格。"""
    config.validate()
    array = np.asarray(mask)
    if array.dtype != np.bool_ or array.ndim != 2:
        raise ValueError("mask 必须是二维布尔数组")
    bbox = mask_bbox(array)
    if bbox is None:
        raise ValueError("ROI 为空，无法分块")
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    height = y1 - y0

    if config.mode == "fixed":
        rows, cols = config.rows, config.cols
        if rows > height or cols > width:
            raise ValueError(
                f"固定网格 {rows}×{cols} 超过 ROI 像素尺寸 {height}×{width}；"
                "请减小行列数或改用自适应模式"
            )
    else:
        rows = min(height, max(1, math.ceil(height / config.adaptive_block_size_px)))
        cols = min(width, max(1, math.ceil(width / config.adaptive_block_size_px)))

    edges_x = _even_edges(x0, x1, cols)
    edges_y = _even_edges(y0, y1, rows)
    blocks = tuple(
        Block(
            row=row,
            col=col,
            x0=int(edges_x[col]),
            y0=int(edges_y[row]),
            x1=int(edges_x[col + 1]),
            y1=int(edges_y[row + 1]),
        )
        for row in range(rows)
        for col in range(cols)
    )
    return GridLayout(rows=rows, cols=cols, bbox=bbox, blocks=blocks)


def block_slices(block: Block) -> tuple[slice, slice]:
    """返回用于 numpy 切片的 (y_slice, x_slice)。"""
    return slice(block.y0, block.y1), slice(block.x0, block.x1)
