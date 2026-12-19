"""统计工具：加权分位数、Pearson 相关与 ΔE00 分块汇总。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import ThresholdsConfig


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """面积加权分位数。

    使用排序后累积权重中点作为横坐标做线性插值。对单元素或 q=0/1
    的情况自然退化到首/末值。
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("分位数 q 必须在 [0, 1] 内")
    value_array = np.asarray(values, dtype=np.float64).ravel()
    weight_array = np.asarray(weights, dtype=np.float64).ravel()
    if value_array.size == 0:
        raise ValueError("values 不能为空")
    if value_array.shape != weight_array.shape:
        raise ValueError("values 与 weights 长度必须一致")
    if not np.all(np.isfinite(value_array)):
        raise ValueError("values 包含非有限数值")
    if not np.all(np.isfinite(weight_array)) or np.any(weight_array < 0):
        raise ValueError("weights 必须为非负有限数值")
    positive = weight_array > 0
    if not np.any(positive):
        raise ValueError("weights 之和必须大于 0")
    value_array = value_array[positive]
    weight_array = weight_array[positive]
    order = np.argsort(value_array, kind="mergesort")
    value_array = value_array[order]
    weight_array = weight_array[order]
    positions = (np.cumsum(weight_array) - 0.5 * weight_array) / np.sum(weight_array)
    return float(np.interp(q, positions, value_array))


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    """加权均值。"""
    value_array = np.asarray(values, dtype=np.float64).ravel()
    weight_array = np.asarray(weights, dtype=np.float64).ravel()
    if value_array.size == 0:
        raise ValueError("values 不能为空")
    if value_array.shape != weight_array.shape:
        raise ValueError("values 与 weights 长度必须一致")
    if not np.all(np.isfinite(value_array)):
        raise ValueError("values 包含非有限数值")
    if not np.all(np.isfinite(weight_array)) or np.any(weight_array < 0):
        raise ValueError("weights 必须为非负有限数值")
    total = float(np.sum(weight_array))
    if total <= 0:
        raise ValueError("weights 之和必须大于 0")
    return float(np.sum(value_array * weight_array) / total)


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Pearson 相关系数；向量为常量或长度不足时返回 None。"""
    first = np.asarray(x, dtype=np.float64).ravel()
    second = np.asarray(y, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise ValueError("Pearson 相关输入长度必须一致")
    if not (np.all(np.isfinite(first)) and np.all(np.isfinite(second))):
        raise ValueError("Pearson 相关输入包含非有限数值")
    if first.size < 2:
        return None
    first_centered = first - float(np.mean(first))
    second_centered = second - float(np.mean(second))
    denominator = float(
        np.sqrt(np.sum(first_centered * first_centered) * np.sum(second_centered * second_centered))
    )
    if denominator <= 0.0:
        return None
    result = float(np.sum(first_centered * second_centered) / denominator)
    return float(np.clip(result, -1.0, 1.0))


@dataclass(frozen=True)
class DeltaESummary:
    """有效分块 ΔE00 的面积加权分布与阈值面积占比。"""

    n_blocks: int
    area_px: int
    mean: float
    median: float
    variance: float
    std: float
    minimum: float
    maximum: float
    range: float
    p95: float
    share_le_excellent: float
    share_le_acceptable: float
    share_gt_acceptable: float


def summarize_delta_e(
    values: Sequence[float], weights_px: Sequence[int], thresholds: ThresholdsConfig
) -> DeltaESummary:
    """汇总有效分块的 ΔE00。

    weights_px 为每块有效像素数；均值、方差、分位数与面积占比均按此加权。
    """
    thresholds.validate()
    value_array = np.asarray(values, dtype=np.float64).ravel()
    weight_array = np.asarray(weights_px, dtype=np.float64).ravel()
    if value_array.size == 0:
        raise ValueError("没有可汇总的分块")
    if value_array.shape != weight_array.shape:
        raise ValueError("values 与 weights_px 长度必须一致")
    if not np.all(np.isfinite(value_array)):
        raise ValueError("ΔE00 含非有限数值")
    if not np.all(np.isfinite(weight_array)) or np.any(weight_array < 0):
        raise ValueError("weights_px 必须为非负数值")
    if not np.allclose(weight_array, np.rint(weight_array), rtol=0.0, atol=1e-9):
        raise ValueError("weights_px 必须为整数像素数")
    total = float(np.sum(weight_array))
    if total <= 0:
        raise ValueError("有效面积为 0")

    mean = float(np.sum(value_array * weight_array) / total)
    variance = float(np.sum(weight_array * (value_array - mean) ** 2) / total)
    share_le_excellent = float(np.sum(weight_array[value_array <= thresholds.excellent_de]) / total)
    share_le_acceptable = float(np.sum(weight_array[value_array <= thresholds.acceptable_de]) / total)
    share_gt_acceptable = float(np.sum(weight_array[value_array > thresholds.acceptable_de]) / total)

    return DeltaESummary(
        n_blocks=int(value_array.size),
        area_px=int(round(total)),
        mean=mean,
        median=weighted_quantile(value_array, weight_array, 0.5),
        variance=variance,
        std=float(np.sqrt(max(variance, 0.0))),
        minimum=float(np.min(value_array)),
        maximum=float(np.max(value_array)),
        range=float(np.max(value_array) - np.min(value_array)),
        p95=weighted_quantile(value_array, weight_array, 0.95),
        share_le_excellent=share_le_excellent,
        share_le_acceptable=share_le_acceptable,
        share_gt_acceptable=share_gt_acceptable,
    )
