"""HSV 直方图辅助筛查。

本模块中的相关性只用于辅助预警：最终等级由 CIELAB ΔE00 面积占比决定。
色相直方图按参考色相的圆周均值对齐后计算相关，因此只反映“分布形状”；
色相整体偏移由 CIEDE2000 负责衡量。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import warnings

import numpy as np

from ..config import HsvConfig, ThresholdsConfig
from .metrics import pearson, weighted_mean, weighted_quantile

HSV_LEVEL_LABELS = {
    "good": "好",
    "acceptable": "可接受",
    "warning": "预警",
    "alarm": "报警",
    "unavailable": "不可用",
}


@dataclass(frozen=True)
class HsvHistograms:
    """一个区域的 H/S/V 归一化直方图及色相圆周均值。"""

    hist_h: np.ndarray | None
    hist_s: np.ndarray | None
    hist_v: np.ndarray | None
    hue_mean: float | None
    hue_valid_ratio: float | None


@dataclass(frozen=True)
class HsvBlockCorrelation:
    """分块直方图与参考直方图的相关性。"""

    r_h: float | None
    r_s: float | None
    r_v: float | None
    r_mean: float | None
    hue_shift_deg: float | None
    hue_valid_ratio: float | None


@dataclass(frozen=True)
class HsvPairwiseSummary:
    """分块之间两两相关的汇总。"""

    mean: float | None
    minimum: float | None
    pair_count: int


@dataclass(frozen=True)
class HsvSummary:
    """HSV 相关性的汇总指标。"""

    block_r_mean: float | None
    block_r_min: float | None
    block_r_p5: float | None
    block_r_max: float | None
    mean_r_h: float | None
    mean_r_s: float | None
    mean_r_v: float | None
    pairwise_r_mean: float | None
    pairwise_r_min: float | None
    pairwise_pairs: int
    level: str | None
    area_share_below_warning: float | None
    n_blocks_correlated: int


@dataclass(frozen=True)
class HsvHistogramData:
    """有效分块 H/S/V 直方图的面积加权分布统计。

    每个通道保存逐分箱的加权均值以及 P5/P95 分布带，用于输出 HSV 直方图。
    H 使用的是未对齐的原始直方图；相关性计算中的色相圆周对齐仍单独进行。
    """

    hue_bins: int
    sv_bins: int
    n_blocks: int
    n_hue_blocks: int
    n_s_blocks: int
    n_v_blocks: int
    mean_h: np.ndarray | None
    p5_h: np.ndarray | None
    p95_h: np.ndarray | None
    mean_s: np.ndarray | None
    p5_s: np.ndarray | None
    p95_s: np.ndarray | None
    mean_v: np.ndarray | None
    p5_v: np.ndarray | None
    p95_v: np.ndarray | None


def _validate_hsv_inputs(hsv: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv_array = np.asarray(hsv, dtype=np.float64)
    mask_array = np.asarray(mask)
    if mask_array.dtype != np.bool_:
        raise ValueError("mask 必须是布尔数组")
    if hsv_array.ndim != 3 or hsv_array.shape[2] != 3:
        raise ValueError("HSV 图像必须为 H×W×3 数组")
    if mask_array.shape != hsv_array.shape[:2]:
        raise ValueError("mask 尺寸必须与 HSV 图像一致")
    if not np.all(np.isfinite(hsv_array)):
        raise ValueError("HSV 图像包含非有限数值")
    if hsv_array.size and (float(hsv_array.min()) < 0.0 or float(hsv_array.max()) > 1.0):
        raise ValueError("HSV 数值必须在 [0, 1] 内")
    return hsv_array, mask_array


def _normalize_histogram(histogram: np.ndarray) -> np.ndarray | None:
    array = np.asarray(histogram, dtype=np.float64)
    total = float(np.sum(array))
    if total <= 0.0:
        return None
    return array / total


def _circular_mean(hue_values: np.ndarray, weights: np.ndarray) -> float | None:
    total = float(np.sum(weights))
    if total <= 0.0:
        return None
    angles = 2.0 * math.pi * hue_values
    cos_sum = float(np.sum(weights * np.cos(angles))) / total
    sin_sum = float(np.sum(weights * np.sin(angles))) / total
    if math.hypot(cos_sum, sin_sum) <= 1e-12:
        return None
    return float((math.atan2(sin_sum, cos_sum) / (2.0 * math.pi)) % 1.0)


def compute_histograms(hsv: np.ndarray, mask: np.ndarray, config: HsvConfig) -> HsvHistograms:
    """在 mask 内计算 H/S/V 直方图。

    S、V 用计数直方图；H 只计入 S≥min_saturation 的像素，并以饱和度加权，
    避免近中性色块的色相噪声主导结果。
    """
    config.validate()
    hsv_array, mask_array = _validate_hsv_inputs(hsv, mask)
    pixels = hsv_array[mask_array]
    total = int(pixels.shape[0])
    if total == 0:
        return HsvHistograms(None, None, None, None, None)

    hist_s = _normalize_histogram(
        np.histogram(pixels[:, 1], bins=config.sv_bins, range=(0.0, 1.0))[0]
    )
    hist_v = _normalize_histogram(
        np.histogram(pixels[:, 2], bins=config.sv_bins, range=(0.0, 1.0))[0]
    )

    eligible = pixels[:, 1] >= config.min_saturation
    eligible_count = int(np.count_nonzero(eligible))
    hue_valid_ratio = float(eligible_count) / float(total)
    hist_h: np.ndarray | None = None
    hue_mean: float | None = None
    if eligible_count > 0:
        hues = np.mod(pixels[eligible, 0], 1.0)
        saturations = pixels[eligible, 1]
        raw_hist = np.histogram(
            hues, bins=config.hue_bins, range=(0.0, 1.0), weights=saturations
        )[0]
        hist_h = _normalize_histogram(raw_hist)
        hue_mean = _circular_mean(hues, saturations)

    return HsvHistograms(
        hist_h=hist_h,
        hist_s=hist_s,
        hist_v=hist_v,
        hue_mean=hue_mean,
        hue_valid_ratio=hue_valid_ratio,
    )


def hue_shift_deg(block_hue_mean: float | None, reference_hue_mean: float | None) -> float | None:
    """分块色相均值相对参考的偏移，范围 [-180, 180) 度。"""
    if block_hue_mean is None or reference_hue_mean is None:
        return None
    delta = (block_hue_mean - reference_hue_mean + 0.5) % 1.0 - 0.5
    return float(delta * 360.0)


def aligned_hue_hist(
    block_hist: np.ndarray | None,
    block_hue_mean: float | None,
    reference_hue_mean: float | None,
    config: HsvConfig,
) -> np.ndarray | None:
    """把分块色相直方图循环平移，使其圆周均值与参考对齐。"""
    if block_hist is None:
        return None
    if (
        not config.align_hue_to_reference
        or block_hue_mean is None
        or reference_hue_mean is None
    ):
        return block_hist
    shift = int(round((reference_hue_mean - block_hue_mean) * config.hue_bins))
    shift %= config.hue_bins
    return np.roll(block_hist, shift)


def correlate_block(
    block: HsvHistograms, reference: HsvHistograms, config: HsvConfig
) -> HsvBlockCorrelation:
    """计算单个分块与参考直方图的 H/S/V 相关性及综合值。"""
    if config.hue_bins >= 2 and reference.hist_h is not None and block.hist_h is not None:
        if block.hist_h.size != config.hue_bins or reference.hist_h.size != config.hue_bins:
            raise ValueError("色相直方图长度与 hsv.hue_bins 不一致")
    if reference.hist_s is not None and block.hist_s is not None:
        if block.hist_s.size != config.sv_bins or reference.hist_s.size != config.sv_bins:
            raise ValueError("S 直方图长度与 hsv.sv_bins 不一致")

    block_hue = aligned_hue_hist(block.hist_h, block.hue_mean, reference.hue_mean, config)
    r_h = (
        pearson(block_hue, reference.hist_h)
        if block_hue is not None and reference.hist_h is not None
        else None
    )
    r_s = (
        pearson(block.hist_s, reference.hist_s)
        if block.hist_s is not None and reference.hist_s is not None
        else None
    )
    r_v = (
        pearson(block.hist_v, reference.hist_v)
        if block.hist_v is not None and reference.hist_v is not None
        else None
    )
    available = [value for value in (r_h, r_s, r_v) if value is not None]
    r_mean = float(np.mean(available)) if available else None
    return HsvBlockCorrelation(
        r_h=r_h,
        r_s=r_s,
        r_v=r_v,
        r_mean=r_mean,
        hue_shift_deg=hue_shift_deg(block.hue_mean, reference.hue_mean),
        hue_valid_ratio=block.hue_valid_ratio,
    )


def _pearson_matrix(rows: Sequence[np.ndarray]) -> np.ndarray:
    count = len(rows)
    matrix = np.full((count, count), np.nan, dtype=np.float64)
    if count < 2:
        return matrix
    data = np.vstack([np.asarray(row, dtype=np.float64) for row in rows])
    centered = data - np.mean(data, axis=1, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=1))
    good_indices = np.flatnonzero(norms > 0.0)
    if good_indices.size >= 2:
        normalized = centered[good_indices] / norms[good_indices, None]
        subset = normalized @ normalized.T
        subset = np.clip(subset, -1.0, 1.0)
        matrix[np.ix_(good_indices, good_indices)] = subset
    return matrix


def pairwise_correlations(
    block_histograms: Sequence[HsvHistograms],
    reference: HsvHistograms,
    config: HsvConfig,
) -> HsvPairwiseSummary:
    """计算分块之间两两相关的均值与最小值。

    每个通道先独立计算相关矩阵，再对可用的通道取平均。
    """
    count = len(block_histograms)
    if count < 2:
        return HsvPairwiseSummary(mean=None, minimum=None, pair_count=0)

    matrices: list[np.ndarray] = []
    for attribute, is_hue in (("hist_h", True), ("hist_s", False), ("hist_v", False)):
        rows: list[np.ndarray] = []
        indices: list[int] = []
        for index, block in enumerate(block_histograms):
            histogram = getattr(block, attribute)
            if histogram is None:
                continue
            if is_hue:
                if reference.hist_h is None:
                    continue
                histogram = aligned_hue_hist(histogram, block.hue_mean, reference.hue_mean, config)
            if histogram is None:
                continue
            rows.append(histogram)
            indices.append(index)
        matrix = np.full((count, count), np.nan, dtype=np.float64)
        if rows:
            subset = _pearson_matrix(rows)
            index_array = np.asarray(indices)
            matrix[np.ix_(index_array, index_array)] = subset
        matrices.append(matrix)

    stacked = np.stack(matrices, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        combined = np.nanmean(stacked, axis=0)
    upper = combined[np.triu_indices(count, k=1)]
    values = upper[np.isfinite(upper)]
    if values.size == 0:
        return HsvPairwiseSummary(mean=None, minimum=None, pair_count=0)
    return HsvPairwiseSummary(
        mean=float(np.mean(values)),
        minimum=float(np.min(values)),
        pair_count=int(values.size),
    )


def summarize_hsv(
    correlations: Sequence[HsvBlockCorrelation],
    weights_px: Sequence[int],
    pairwise: HsvPairwiseSummary,
    thresholds: ThresholdsConfig,
) -> HsvSummary:
    """按分块有效面积汇总 HSV 相关结果。"""
    thresholds.validate()
    if len(correlations) != len(weights_px):
        raise ValueError("correlations 与 weights_px 长度必须一致")
    weights = np.asarray(weights_px, dtype=np.float64)
    if weights.size and (not np.all(np.isfinite(weights)) or np.any(weights < 0)):
        raise ValueError("weights_px 必须为非负有限数值")

    correlated_indices = [
        index
        for index, item in enumerate(correlations)
        if item.r_mean is not None and weights[index] > 0
    ]
    if not correlated_indices:
        return HsvSummary(
            block_r_mean=None,
            block_r_min=None,
            block_r_p5=None,
            block_r_max=None,
            mean_r_h=None,
            mean_r_s=None,
            mean_r_v=None,
            pairwise_r_mean=pairwise.mean,
            pairwise_r_min=pairwise.minimum,
            pairwise_pairs=pairwise.pair_count,
            level=None,
            area_share_below_warning=None,
            n_blocks_correlated=0,
        )

    r_values = np.asarray(
        [float(correlations[index].r_mean) for index in correlated_indices], dtype=np.float64
    )
    r_weights = weights[correlated_indices]

    def channel_mean(attribute: str) -> float | None:
        values: list[float] = []
        channel_weights: list[float] = []
        for index in correlated_indices:
            value = getattr(correlations[index], attribute)
            if value is not None:
                values.append(float(value))
                channel_weights.append(float(weights[index]))
        if not values:
            return None
        return weighted_mean(values, channel_weights)

    block_r_mean = weighted_mean(r_values, r_weights)
    block_r_min = float(np.min(r_values))
    block_r_p5 = weighted_quantile(r_values, r_weights, 0.05)
    block_r_max = float(np.max(r_values))
    total_weight = float(np.sum(r_weights))
    area_share_below_warning = float(
        np.sum(r_weights[r_values < thresholds.hsv_warning]) / total_weight
    )

    if block_r_min < thresholds.hsv_warning:
        level = "alarm"
    elif block_r_min < thresholds.hsv_acceptable:
        level = "warning"
    elif block_r_min < thresholds.hsv_good:
        level = "acceptable"
    else:
        level = "good"

    return HsvSummary(
        block_r_mean=block_r_mean,
        block_r_min=block_r_min,
        block_r_p5=block_r_p5,
        block_r_max=block_r_max,
        mean_r_h=channel_mean("r_h"),
        mean_r_s=channel_mean("r_s"),
        mean_r_v=channel_mean("r_v"),
        pairwise_r_mean=pairwise.mean,
        pairwise_r_min=pairwise.minimum,
        pairwise_pairs=pairwise.pair_count,
        level=level,
        area_share_below_warning=area_share_below_warning,
        n_blocks_correlated=int(r_values.size),
    )


def _histogram_band(
    histograms: Sequence[HsvHistograms],
    weights: np.ndarray,
    attribute: str,
    bins: int,
    channel: str,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """汇总一个通道的分块直方图：加权平均与 P5/P95 分布带。"""
    arrays: list[np.ndarray] = []
    selected_weights: list[float] = []
    for histogram, weight in zip(histograms, weights):
        values = getattr(histogram, attribute)
        if values is None:
            continue
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or array.size != bins:
            raise ValueError(f"{channel} 直方图长度与分箱数 {bins} 不一致")
        if not np.all(np.isfinite(array)) or np.any(array < 0.0):
            raise ValueError(f"{channel} 直方图包含无效频率")
        arrays.append(array)
        selected_weights.append(float(weight))
    if not arrays:
        return None, None, None, 0

    stack = np.vstack(arrays)
    weight_array = np.asarray(selected_weights, dtype=np.float64)
    total = float(np.sum(weight_array))
    if total <= 0.0:
        raise ValueError("直方图权重之和必须大于 0")
    mean = np.sum(stack * weight_array[:, None], axis=0) / total
    p5 = np.asarray(
        [weighted_quantile(stack[:, index], weight_array, 0.05) for index in range(bins)],
        dtype=np.float64,
    )
    p95 = np.asarray(
        [weighted_quantile(stack[:, index], weight_array, 0.95) for index in range(bins)],
        dtype=np.float64,
    )
    return mean, p5, p95, len(arrays)


def summarize_histograms(
    histograms: Sequence[HsvHistograms],
    weights_px: Sequence[int],
    *,
    hue_bins: int,
    sv_bins: int,
) -> HsvHistogramData:
    """生成有效分块的 H/S/V 直方图面积加权分布统计。

    weights_px 为各有效分块的有效像素数。H 仅使用含有效色相的分块；
    没有可靠色相像素（例如近中性色）时对应统计为 None。
    """
    if hue_bins < 2 or sv_bins < 1:
        raise ValueError("直方图分箱数无效")
    if len(histograms) == 0:
        raise ValueError("没有可汇总的直方图")
    if len(histograms) != len(weights_px):
        raise ValueError("直方图数量与权重数量必须一致")
    weights = np.asarray(weights_px, dtype=np.float64)
    if weights.ndim != 1 or not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("直方图权重必须为正值")

    mean_h, p5_h, p95_h, n_hue = _histogram_band(
        histograms, weights, "hist_h", hue_bins, "H"
    )
    mean_s, p5_s, p95_s, n_s = _histogram_band(
        histograms, weights, "hist_s", sv_bins, "S"
    )
    mean_v, p5_v, p95_v, n_v = _histogram_band(
        histograms, weights, "hist_v", sv_bins, "V"
    )
    return HsvHistogramData(
        hue_bins=hue_bins,
        sv_bins=sv_bins,
        n_blocks=len(histograms),
        n_hue_blocks=n_hue,
        n_s_blocks=n_s,
        n_v_blocks=n_v,
        mean_h=mean_h,
        p5_h=p5_h,
        p95_h=p95_h,
        mean_s=mean_s,
        p5_s=p5_s,
        p95_s=p95_s,
        mean_v=mean_v,
        p5_v=p5_v,
        p95_v=p95_v,
    )
