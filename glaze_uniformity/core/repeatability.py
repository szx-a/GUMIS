"""重复测量统计。

一组重复测量必须使用相同的图像尺寸、ROI、网格、分块、阈值与参考设置；
标准样模式还要求使用同一个标准样参考。标准差按样本标准差（ddof=1）计算。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Callable, Sequence

from .. import __version__
from ..config import MeasurementConfig
from ..errors import MeasurementError
from .models import MeasurementResult

REPEATABILITY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RepeatabilityMember:
    """重复测量分组中的一次测量。"""

    image_path: str
    image_sha256: str
    created_at: str
    grade_label: str
    grade_kind: str


@dataclass(frozen=True)
class RepeatabilityMetric:
    """单项指标在多次测量中的统计。"""

    key: str
    label: str
    kind: str  # de | r | ratio | number
    values: tuple[float | None, ...]
    mean: float | None
    std: float | None
    minimum: float | None
    maximum: float | None
    n: int


@dataclass(frozen=True)
class RepeatabilitySummary:
    """重复测量分组的完整统计结果。"""

    schema_version: int
    software_version: str
    created_at: str
    n_measurements: int
    config: MeasurementConfig
    reference_mode: str
    reference_kind: str
    grade_counts: dict[str, int]
    metrics: tuple[RepeatabilityMetric, ...]
    members: tuple[RepeatabilityMember, ...]
    warnings: tuple[str, ...]
    notes: tuple[str, ...]
    std_ddof: int


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _reference_key(result: MeasurementResult) -> tuple[object, ...]:
    reference = result.reference
    if reference.mode == "standard":
        source = reference.source or {}
        return (
            reference.mode,
            reference.kind,
            tuple(float(value) for value in reference.lab),
            source.get("name"),
            source.get("source_image_sha256"),
        )
    return (reference.mode, reference.kind)


def _validate_results(results: Sequence[MeasurementResult]) -> None:
    if len(results) == 0:
        raise ValueError("至少需要一次测量结果")
    for index, result in enumerate(results, start=1):
        if not isinstance(result, MeasurementResult):
            raise TypeError(f"第 {index} 个结果不是 MeasurementResult")

    first = results[0]
    first_reference_key = _reference_key(first)
    for index, current in enumerate(results[1:], start=2):
        if current.config != first.config:
            raise MeasurementError(
                f"第 {index} 次测量的配置与第 1 次不一致；重复测量必须使用完全相同的配置"
            )
        if _reference_key(current) != first_reference_key:
            raise MeasurementError(
                f"第 {index} 次测量的参考与第 1 次不一致；标准样模式必须使用同一个标准样参考"
            )
        if (current.image.width, current.image.height) != (
            first.image.width,
            first.image.height,
        ):
            raise MeasurementError(
                f"第 {index} 次测量的图像尺寸与第 1 次不一致；重复测量要求相同图像尺寸"
            )
        if (
            current.roi.method,
            current.roi.bbox,
            current.roi.area_px,
            current.roi.background_used,
        ) != (
            first.roi.method,
            first.roi.bbox,
            first.roi.area_px,
            first.roi.background_used,
        ):
            raise MeasurementError(
                f"第 {index} 次测量的 ROI 与第 1 次不一致；重复测量要求相同 ROI"
            )
        if (
            current.summary.grid_rows,
            current.summary.grid_cols,
            current.summary.grid_bbox,
        ) != (
            first.summary.grid_rows,
            first.summary.grid_cols,
            first.summary.grid_bbox,
        ):
            raise MeasurementError(
                f"第 {index} 次测量的网格与第 1 次不一致；重复测量要求相同分块"
            )


_METRIC_SPECS: tuple[
    tuple[str, str, str, Callable[[MeasurementResult], float | None]], ...
] = (
    ("de00_mean", "ΔE00 均值", "de", lambda r: r.summary.delta_e00.mean),
    ("de00_median", "ΔE00 中位数", "de", lambda r: r.summary.delta_e00.median),
    ("de00_variance", "ΔE00 方差", "number", lambda r: r.summary.delta_e00.variance),
    ("de00_std", "ΔE00 标准差", "de", lambda r: r.summary.delta_e00.std),
    ("de00_range", "ΔE00 极差", "de", lambda r: r.summary.delta_e00.range),
    ("de00_p95", "ΔE00 P95", "de", lambda r: r.summary.delta_e00.p95),
    ("de00_maximum", "ΔE00 最大值", "de", lambda r: r.summary.delta_e00.maximum),
    ("share_le_excellent", "ΔE00≤优秀阈值面积占比", "ratio", lambda r: r.summary.delta_e00.share_le_excellent),
    ("share_le_acceptable", "ΔE00≤合格阈值面积占比", "ratio", lambda r: r.summary.delta_e00.share_le_acceptable),
    ("share_gt_acceptable", "ΔE00>合格阈值面积占比", "ratio", lambda r: r.summary.delta_e00.share_gt_acceptable),
    ("analyzed_ratio_of_roi", "有效分析面积占 ROI 比例", "ratio", lambda r: r.summary.analyzed_ratio_of_roi),
    ("hsv_block_r_mean", "HSV 综合相关均值", "r", lambda r: r.hsv.block_r_mean),
    ("hsv_block_r_min", "HSV 综合相关最低值", "r", lambda r: r.hsv.block_r_min),
    ("hsv_block_r_p5", "HSV 综合相关 P5", "r", lambda r: r.hsv.block_r_p5),
    ("hsv_block_r_max", "HSV 综合相关最大值", "r", lambda r: r.hsv.block_r_max),
    ("mean_r_h", "HSV H 相关均值", "r", lambda r: r.hsv.mean_r_h),
    ("mean_r_s", "HSV S 相关均值", "r", lambda r: r.hsv.mean_r_s),
    ("mean_r_v", "HSV V 相关均值", "r", lambda r: r.hsv.mean_r_v),
    ("pairwise_r_mean", "HSV 分块间相关均值", "r", lambda r: r.hsv.pairwise_r_mean),
    ("pairwise_r_min", "HSV 分块间相关最低值", "r", lambda r: r.hsv.pairwise_r_min),
    ("area_share_below_warning", "HSV 低于报警阈值的面积占比", "ratio", lambda r: r.hsv.area_share_below_warning),
)


def _summarize_metric(
    key: str,
    label: str,
    kind: str,
    raw_values: Sequence[float | None],
) -> RepeatabilityMetric:
    values: list[float | None] = []
    available: list[float] = []
    for raw in raw_values:
        if raw is None:
            values.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value):
            raise MeasurementError(f"指标 {key} 含非有限数值，无法进行重复性统计")
        values.append(value)
        available.append(value)

    count = len(available)
    if count == 0:
        return RepeatabilityMetric(
            key=key,
            label=label,
            kind=kind,
            values=tuple(values),
            mean=None,
            std=None,
            minimum=None,
            maximum=None,
            n=0,
        )

    mean = math.fsum(available) / count
    if count >= 2:
        variance = math.fsum((value - mean) ** 2 for value in available) / (count - 1)
        std = math.sqrt(max(variance, 0.0))
    else:
        std = None
    return RepeatabilityMetric(
        key=key,
        label=label,
        kind=kind,
        values=tuple(values),
        mean=float(mean),
        std=std,
        minimum=float(min(available)),
        maximum=float(max(available)),
        n=count,
    )


def summarize_repeatability(results: Sequence[MeasurementResult]) -> RepeatabilitySummary:
    """汇总一组单次测量结果，输出每项指标的均值和样本标准差。"""
    _validate_results(results)
    first = results[0]
    resolved = list(results)

    metrics = tuple(
        _summarize_metric(
            key,
            label,
            kind,
            [getter(result) for result in resolved],
        )
        for key, label, kind, getter in _METRIC_SPECS
    )

    grade_counts: dict[str, int] = {"优秀": 0, "合格": 0, "不合格": 0}
    for result in resolved:
        grade_counts[result.grade.label] = grade_counts.get(result.grade.label, 0) + 1

    directions = {
        (
            result.image.icc_converted_to_srgb,
            result.image.alpha_composited,
            result.image.original_mode,
            result.image.icc_profile is not None,
        )
        for result in resolved
    }
    warnings_list: list[str] = []
    if len(resolved) < 2:
        warnings_list.append("仅 1 次测量，无法计算样本标准差，标准差显示为“—”。")
    if any(metric.n == 0 for metric in metrics):
        warnings_list.append("部分指标在本次分组中没有可用数值（显示为“—”）。")
    if len(directions) > 1:
        warnings_list.append(
            "各次测量的图像色彩处理条件不一致（ICC 转换、透明通道或原始模式不同），结果可比性需人工确认。"
        )

    members = tuple(
        RepeatabilityMember(
            image_path=result.image.source_path,
            image_sha256=result.image.file_sha256,
            created_at=result.created_at,
            grade_label=result.grade.label,
            grade_kind=result.grade.kind,
        )
        for result in resolved
    )

    notes = (
        "标准差采用样本标准差（ddof=1）；少于 2 次测量时标准差为空。",
        "重复测量要求相同的图像尺寸、ROI、网格、分块、阈值与参考设置；标准样模式还要求同一个标准样参考。",
        "本统计只反映软件测量结果的可重复性；相同的光照、相机曝光/增益/白平衡与样品放置条件仍需在采集端保证。",
    )

    return RepeatabilitySummary(
        schema_version=REPEATABILITY_SCHEMA_VERSION,
        software_version=__version__,
        created_at=_now_iso(),
        n_measurements=len(resolved),
        config=first.config,
        reference_mode=first.reference.mode,
        reference_kind=first.reference.kind,
        grade_counts=grade_counts,
        metrics=metrics,
        members=members,
        warnings=tuple(warnings_list),
        notes=notes,
        std_ddof=1,
    )
