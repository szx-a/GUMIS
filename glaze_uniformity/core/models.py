"""测量流程使用的数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import MeasurementConfig
from .hsv import HsvHistogramData, HsvHistograms, HsvSummary
from .metrics import DeltaESummary

RESULT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ImageMetadata:
    """输入图像的可追溯信息。"""

    source_path: str
    file_sha256: str
    width: int
    height: int
    original_mode: str
    exif_transposed: bool
    icc_profile: str | None
    icc_converted_to_srgb: bool
    alpha_composited: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoiInfo:
    """ROI 提取方式与覆盖信息。"""

    mode: str  # manual | auto
    method: str  # manual_rect | auto_background | auto_border
    bbox: tuple[int, int, int, int]
    area_px: int
    foreground_ratio: float
    rect: tuple[int, int, int, int] | None = None
    threshold_de: float | None = None
    background_used: bool = False


@dataclass(frozen=True)
class ReferenceData:
    """本次测量使用的参考色与参考直方图。"""

    mode: str  # image_mean | standard
    kind: str  # 均匀性等级 | 符合性等级
    lab: tuple[float, float, float]
    hsv: HsvHistograms
    hsv_hue_bins: int
    hsv_sv_bins: int
    hsv_min_saturation: float
    source: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BlockMeasurement:
    """一个分块的统计结果；无效分块保留坐标与覆盖率，数值字段为 None。"""

    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int
    total_px: int
    valid_px: int
    valid_ratio: float
    is_valid: bool
    mean_lab: tuple[float, float, float] | None
    delta_e00: float | None
    hsv_r_h: float | None
    hsv_r_s: float | None
    hsv_r_v: float | None
    hsv_r_mean: float | None
    hue_shift_deg: float | None
    hue_valid_ratio: float | None
    le_excellent: bool | None
    le_acceptable: bool | None
    gt_acceptable: bool | None


@dataclass(frozen=True)
class GradeInfo:
    """分级等级与判定原因。"""

    kind: str
    label: str
    is_excellent: bool
    is_qualified: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SummaryInfo:
    """面积统计、覆盖率与分块覆盖情况。"""

    delta_e00: DeltaESummary
    n_blocks_total: int
    n_blocks_valid: int
    roi_area_px: int
    valid_area_px: int
    analyzed_area_px: int
    artifact_px: int
    artifact_components: int
    analyzed_ratio_of_roi: float
    analyzed_ratio_of_valid_area: float
    grid_rows: int
    grid_cols: int
    grid_bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class MeasurementResult:
    """一次完整测量的结果，包含所有可追溯配置与输入信息。"""

    schema_version: int
    software_version: str
    created_at: str
    config: MeasurementConfig
    image: ImageMetadata
    background_image: ImageMetadata | None
    roi: RoiInfo
    reference: ReferenceData
    summary: SummaryInfo
    hsv: HsvSummary
    grade: GradeInfo
    blocks: tuple[BlockMeasurement, ...]
    warnings: tuple[str, ...]
    # 有效分块直方图的面积加权分布统计；旧调用方可不传。
    hsv_histograms: HsvHistogramData | None = None
