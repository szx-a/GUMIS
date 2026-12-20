"""测量流程编排：图像准备、ROI、分块、ΔE00、HSV 辅助、分级与结果组装。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .. import __version__
from ..config import MeasurementConfig
from ..errors import GlazeUniformityError, MeasurementError, ReferenceCompatibilityError
from ..formatting import format_percent
from ..io.image_loader import load_rgb_image
from ..serialization import to_builtin
from .blocks import block_slices, build_grid
from .color import delta_e00, smooth_srgb_linear, srgb_to_hsv, srgb_to_lab, validate_rgb
from .grading import classify_grade
from .hsv import (
    HsvBlockCorrelation,
    HsvHistograms,
    compute_histograms,
    correlate_block,
    pairwise_correlations,
    summarize_histograms,
    summarize_hsv,
)
from .metrics import summarize_delta_e
from .models import (
    RESULT_SCHEMA_VERSION,
    BlockMeasurement,
    GradeInfo,
    ImageMetadata,
    MeasurementResult,
    ReferenceData,
    RoiInfo,
    SummaryInfo,
)
from .preprocess import detect_small_artifacts
from .repeatability import RepeatabilitySummary, summarize_repeatability
from .reference import (
    STANDARD_REFERENCE_SCHEMA_VERSION,
    StandardReference,
    assert_reference_compatible,
)
from .roi import extract_roi


@dataclass(frozen=True)
class PreparedImage:
    """预处理完成后、用于统计的图像数据与掩膜。"""

    rgb: np.ndarray
    lab_raw: np.ndarray
    rgb_meas: np.ndarray
    lab_meas: np.ndarray
    hsv_meas: np.ndarray
    roi_mask: np.ndarray
    valid_mask: np.ndarray
    artifact_px: int
    artifact_components: int
    image_metadata: ImageMetadata
    background_image: ImageMetadata | None
    preparation_warnings: tuple[str, ...]
    roi_info: RoiInfo


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _memory_metadata(rgb: np.ndarray) -> ImageMetadata:
    height, width = rgb.shape[:2]
    return ImageMetadata(
        source_path="<memory>",
        file_sha256="",
        width=int(width),
        height=int(height),
        original_mode="RGB",
        exif_transposed=False,
        icc_profile=None,
        icc_converted_to_srgb=False,
        alpha_composited=False,
        warnings=(),
    )


def _add_unique(messages: list[str], message: str) -> None:
    if message not in messages:
        messages.append(message)


def prepare_rgb(
    rgb: np.ndarray,
    config: MeasurementConfig,
    *,
    image_metadata: ImageMetadata | None = None,
    background_rgb: np.ndarray | None = None,
    background_metadata: ImageMetadata | None = None,
) -> PreparedImage:
    """在内存中的 sRGB 图像上完成 ROI 与伪影预处理。"""
    config.validate()
    rgb_array = validate_rgb(rgb)
    height, width = rgb_array.shape[:2]
    if image_metadata is None:
        image_metadata = _memory_metadata(rgb_array)
    elif (image_metadata.width, image_metadata.height) != (width, height):
        raise MeasurementError(
            f"图像元数据尺寸 {image_metadata.width}×{image_metadata.height} "
            f"与实际数组 {width}×{height} 不一致"
        )

    preparation_warnings: list[str] = []
    background_lab: np.ndarray | None = None
    background_image_metadata: ImageMetadata | None = None
    if config.roi.mode == "auto":
        if background_rgb is not None:
            background_array = validate_rgb(background_rgb)
            if background_array.shape != rgb_array.shape:
                raise MeasurementError("空白背景图尺寸必须与待测图一致")
            background_lab = srgb_to_lab(background_array)
            if background_metadata is None:
                background_image_metadata = _memory_metadata(background_array)
            else:
                if (background_metadata.width, background_metadata.height) != (height, width):
                    raise MeasurementError("空白背景图元数据尺寸与待测图不一致")
                background_image_metadata = background_metadata
        else:
            preparation_warnings.append("自动 ROI 未提供空白背景图，使用图像边缘背景统计。")
    elif background_rgb is not None:
        preparation_warnings.append("当前为手动 ROI，已忽略提供的空白背景图。")

    lab_raw = srgb_to_lab(rgb_array)
    roi_extraction = extract_roi(
        lab_raw, config.roi, config.preprocess, background_lab=background_lab
    )
    artifact_result = detect_small_artifacts(
        lab_raw, roi_extraction.mask, config.preprocess
    )
    valid_mask = artifact_result.valid_mask
    if not bool(np.any(valid_mask)):
        raise MeasurementError("ROI 内没有有效像素（可能全部为背景或伪影），无法测量")

    rgb_meas = smooth_srgb_linear(rgb_array, config.preprocess.gaussian_sigma_px)
    if config.preprocess.gaussian_sigma_px > 0:
        lab_meas = srgb_to_lab(rgb_meas)
    else:
        lab_meas = lab_raw
    hsv_meas = srgb_to_hsv(rgb_meas)

    return PreparedImage(
        rgb=rgb_array,
        lab_raw=lab_raw,
        rgb_meas=rgb_meas,
        lab_meas=lab_meas,
        hsv_meas=hsv_meas,
        roi_mask=roi_extraction.mask,
        valid_mask=valid_mask,
        artifact_px=artifact_result.artifact_px,
        artifact_components=artifact_result.artifact_components,
        image_metadata=image_metadata,
        background_image=background_image_metadata,
        preparation_warnings=tuple(preparation_warnings),
        roi_info=roi_extraction.info,
    )


def prepare_image(
    image_path: str | Path,
    config: MeasurementConfig,
    background_path: str | Path | None = None,
) -> PreparedImage:
    """读取图像文件并完成预处理。手动 ROI 模式下不读取空白背景图。"""
    loaded = load_rgb_image(image_path)
    background_loaded = None
    if background_path is not None and config.roi.mode == "auto":
        background_loaded = load_rgb_image(background_path)
    return prepare_rgb(
        loaded.rgb,
        config,
        image_metadata=loaded.metadata,
        background_rgb=background_loaded.rgb if background_loaded is not None else None,
        background_metadata=background_loaded.metadata if background_loaded is not None else None,
    )


def create_standard_reference(
    image_path: str | Path,
    config: MeasurementConfig,
    *,
    background_path: str | Path | None = None,
    name: str | None = None,
) -> StandardReference:
    """用一张标准样图像和当前配置生成可保存的标准样参考。"""
    config.validate()
    prepared = prepare_image(image_path, config, background_path=background_path)
    reference_lab = np.mean(prepared.lab_meas[prepared.valid_mask], axis=0)
    reference_hsv = compute_histograms(prepared.hsv_meas, prepared.valid_mask, config.hsv)
    created_at = _now_iso()
    reference_name = Path(image_path).stem if name is None else str(name).strip()
    if not reference_name:
        raise ValueError("标准样名称不能为空")

    source: dict[str, Any] = {
        "name": reference_name,
        "source_image_path": prepared.image_metadata.source_path,
        "source_image_sha256": prepared.image_metadata.file_sha256,
        "created_at": created_at,
        "roi_method": prepared.roi_info.method,
        "description": "标准样参考色为 ROI 内有效像素的平均 Lab；直方图来自同一批有效像素。",
    }
    if prepared.background_image is not None:
        source["background_image"] = to_builtin(prepared.background_image)

    reference = ReferenceData(
        mode="standard",
        kind="符合性等级",
        lab=(
            float(reference_lab[0]),
            float(reference_lab[1]),
            float(reference_lab[2]),
        ),
        hsv=reference_hsv,
        hsv_hue_bins=config.hsv.hue_bins,
        hsv_sv_bins=config.hsv.sv_bins,
        hsv_min_saturation=config.hsv.min_saturation,
        source=source,
    )
    return StandardReference(
        schema_version=STANDARD_REFERENCE_SCHEMA_VERSION,
        name=reference_name,
        created_at=created_at,
        reference=reference,
        source_image=prepared.image_metadata,
        roi=prepared.roi_info,
        preprocess=config.preprocess,
        hsv_config=config.hsv,
    )


def _measure(
    prepared: PreparedImage,
    config: MeasurementConfig,
    standard_reference: StandardReference | None,
) -> MeasurementResult:
    config.validate()

    if config.reference_mode == "standard":
        if standard_reference is None:
            raise ReferenceCompatibilityError(
                "当前 reference_mode 为 'standard'，必须先创建或载入标准样参考"
            )
        assert_reference_compatible(standard_reference, config)
        reference = standard_reference.reference
    else:
        reference_lab_array = np.mean(prepared.lab_meas[prepared.valid_mask], axis=0)
        reference_hsv = compute_histograms(prepared.hsv_meas, prepared.valid_mask, config.hsv)
        reference = ReferenceData(
            mode="image_mean",
            kind="均匀性等级",
            lab=(
                float(reference_lab_array[0]),
                float(reference_lab_array[1]),
                float(reference_lab_array[2]),
            ),
            hsv=reference_hsv,
            hsv_hue_bins=config.hsv.hue_bins,
            hsv_sv_bins=config.hsv.sv_bins,
            hsv_min_saturation=config.hsv.min_saturation,
            source={
                "description": "当前 ROI 内有效像素的平均 Lab",
                "image_path": prepared.image_metadata.source_path,
                "image_sha256": prepared.image_metadata.file_sha256,
            },
        )

    grid = build_grid(prepared.roi_mask, config.grid)
    records: list[dict[str, Any]] = []
    valid_indices: list[int] = []

    for index, block in enumerate(grid.blocks):
        y_slice, x_slice = block_slices(block)
        valid_in_block = prepared.valid_mask[y_slice, x_slice]
        valid_px = int(np.count_nonzero(valid_in_block))
        total_px = block.area_px
        valid_ratio = float(valid_px) / float(total_px)
        is_valid = valid_px > 0 and valid_ratio >= config.preprocess.min_block_valid_ratio
        record: dict[str, Any] = {
            "block": block,
            "total_px": total_px,
            "valid_px": valid_px,
            "valid_ratio": valid_ratio,
            "is_valid": is_valid,
            "mean_lab": None,
            "histograms": None,
            "correlation": None,
            "delta_e00": None,
        }
        if is_valid:
            block_lab = prepared.lab_meas[y_slice, x_slice][valid_in_block]
            mean_values = np.mean(block_lab, axis=0)
            record["mean_lab"] = (
                float(mean_values[0]),
                float(mean_values[1]),
                float(mean_values[2]),
            )
            block_hsv = prepared.hsv_meas[y_slice, x_slice]
            histograms = compute_histograms(block_hsv, valid_in_block, config.hsv)
            record["histograms"] = histograms
            record["correlation"] = correlate_block(histograms, reference.hsv, config.hsv)
            valid_indices.append(index)
        records.append(record)

    if not valid_indices:
        raise MeasurementError(
            "没有满足最小有效面积比例的分块，无法测量；请检查 ROI 与分块设置"
        )

    valid_records = [records[index] for index in valid_indices]
    mean_labs = np.asarray([record["mean_lab"] for record in valid_records], dtype=np.float64)
    de_values = np.asarray(
        delta_e00(mean_labs, np.asarray(reference.lab, dtype=np.float64)),
        dtype=np.float64,
    ).reshape(-1)
    if de_values.shape[0] != len(valid_records):
        raise MeasurementError("ΔE00 计算数量与有效分块数量不一致")
    for record, value in zip(valid_records, de_values):
        record["delta_e00"] = float(value)

    weights = [int(record["valid_px"]) for record in valid_records]
    histograms = [record["histograms"] for record in valid_records]
    correlations = [record["correlation"] for record in valid_records]

    pairwise = pairwise_correlations(histograms, reference.hsv, config.hsv)
    hsv_summary = summarize_hsv(correlations, weights, pairwise, config.thresholds)
    histogram_data = summarize_histograms(
        histograms,
        weights,
        hue_bins=config.hsv.hue_bins,
        sv_bins=config.hsv.sv_bins,
    )
    delta_summary = summarize_delta_e(
        [float(record["delta_e00"]) for record in valid_records],
        weights,
        config.thresholds,
    )

    blocks_out: list[BlockMeasurement] = []
    for record in records:
        block = record["block"]
        if record["is_valid"]:
            delta_e = float(record["delta_e00"])
            correlation: HsvBlockCorrelation = record["correlation"]
            blocks_out.append(
                BlockMeasurement(
                    row=block.row,
                    col=block.col,
                    x0=block.x0,
                    y0=block.y0,
                    x1=block.x1,
                    y1=block.y1,
                    total_px=int(record["total_px"]),
                    valid_px=int(record["valid_px"]),
                    valid_ratio=float(record["valid_ratio"]),
                    is_valid=True,
                    mean_lab=record["mean_lab"],
                    delta_e00=delta_e,
                    hsv_r_h=correlation.r_h,
                    hsv_r_s=correlation.r_s,
                    hsv_r_v=correlation.r_v,
                    hsv_r_mean=correlation.r_mean,
                    hue_shift_deg=correlation.hue_shift_deg,
                    hue_valid_ratio=correlation.hue_valid_ratio,
                    le_excellent=delta_e <= config.thresholds.excellent_de,
                    le_acceptable=delta_e <= config.thresholds.acceptable_de,
                    gt_acceptable=delta_e > config.thresholds.acceptable_de,
                )
            )
        else:
            blocks_out.append(
                BlockMeasurement(
                    row=block.row,
                    col=block.col,
                    x0=block.x0,
                    y0=block.y0,
                    x1=block.x1,
                    y1=block.y1,
                    total_px=int(record["total_px"]),
                    valid_px=int(record["valid_px"]),
                    valid_ratio=float(record["valid_ratio"]),
                    is_valid=False,
                    mean_lab=None,
                    delta_e00=None,
                    hsv_r_h=None,
                    hsv_r_s=None,
                    hsv_r_v=None,
                    hsv_r_mean=None,
                    hue_shift_deg=None,
                    hue_valid_ratio=None,
                    le_excellent=None,
                    le_acceptable=None,
                    gt_acceptable=None,
                )
            )

    roi_area_px = int(prepared.roi_info.area_px)
    valid_area_px = int(np.count_nonzero(prepared.valid_mask))
    analyzed_area_px = int(sum(weights))
    if delta_summary.area_px != analyzed_area_px:
        raise MeasurementError("分块面积汇总不一致")
    n_blocks_total = len(grid.blocks)
    n_blocks_valid = len(valid_records)
    analyzed_ratio_of_roi = analyzed_area_px / float(roi_area_px)
    analyzed_ratio_of_valid_area = analyzed_area_px / float(valid_area_px)

    summary = SummaryInfo(
        delta_e00=delta_summary,
        n_blocks_total=n_blocks_total,
        n_blocks_valid=n_blocks_valid,
        roi_area_px=roi_area_px,
        valid_area_px=valid_area_px,
        analyzed_area_px=analyzed_area_px,
        artifact_px=prepared.artifact_px,
        artifact_components=prepared.artifact_components,
        analyzed_ratio_of_roi=analyzed_ratio_of_roi,
        analyzed_ratio_of_valid_area=analyzed_ratio_of_valid_area,
        grid_rows=grid.rows,
        grid_cols=grid.cols,
        grid_bbox=grid.bbox,
    )

    decision = classify_grade(
        delta_summary.share_le_excellent,
        delta_summary.share_le_acceptable,
        delta_summary.share_gt_acceptable,
        config.thresholds,
    )
    grade = GradeInfo(
        kind=reference.kind,
        label=decision.label,
        is_excellent=decision.is_excellent,
        is_qualified=decision.is_qualified,
        reasons=decision.reasons,
    )

    warnings_list: list[str] = []
    for message in prepared.image_metadata.warnings:
        _add_unique(warnings_list, message)
    for message in prepared.preparation_warnings:
        _add_unique(warnings_list, message)
    if prepared.artifact_px > 0:
        _add_unique(
            warnings_list,
            f"已剔除 {prepared.artifact_components} 个孤立小伪影，共 {prepared.artifact_px} 像素"
            f"（占 ROI {format_percent(prepared.artifact_px / float(roi_area_px))}）；仅剔除面积≤"
            f"{config.preprocess.artifact_max_area_px} 像素、与局部中值色差 ΔE00>"
            f"{config.preprocess.artifact_delta_e_threshold:g}、且邻域无同色延展（ΔE00≤"
            f"{config.preprocess.artifact_same_color_de:g}）的小连通域。",
        )
    invalid_blocks = n_blocks_total - n_blocks_valid
    if invalid_blocks > 0:
        _add_unique(
            warnings_list,
            f"{invalid_blocks} 个分块有效面积不足，未参与统计；"
            f"有效分析面积占 ROI 的 {format_percent(analyzed_ratio_of_roi)}。",
        )
    if hsv_summary.level == "alarm":
        assert hsv_summary.block_r_min is not None
        _add_unique(
            warnings_list,
            f"HSV 直方图相关系数最低值 {hsv_summary.block_r_min:.3f} 低于报警阈值 "
            f"{config.thresholds.hsv_warning:.2f}，提示可能明显不均匀，建议结合 ΔE00 复核。",
        )
    elif hsv_summary.level == "warning":
        assert hsv_summary.block_r_min is not None
        _add_unique(
            warnings_list,
            f"HSV 直方图相关系数最低值 {hsv_summary.block_r_min:.3f} 位于预警区间"
            f"（{config.thresholds.hsv_warning:.2f} ≤ r < {config.thresholds.hsv_acceptable:.2f}），"
            "建议结合 ΔE00 复核。",
        )
    elif hsv_summary.level is None:
        _add_unique(warnings_list, "HSV 直方图相关系数不可用（参考或分块直方图为常量），未作预警。")

    return MeasurementResult(
        schema_version=RESULT_SCHEMA_VERSION,
        software_version=__version__,
        created_at=_now_iso(),
        config=config,
        image=prepared.image_metadata,
        background_image=prepared.background_image,
        roi=prepared.roi_info,
        reference=reference,
        summary=summary,
        hsv=hsv_summary,
        grade=grade,
        blocks=tuple(blocks_out),
        warnings=tuple(warnings_list),
        hsv_histograms=histogram_data,
    )


def analyze_rgb(
    rgb: np.ndarray,
    config: MeasurementConfig,
    *,
    image_metadata: ImageMetadata | None = None,
    background_rgb: np.ndarray | None = None,
    background_metadata: ImageMetadata | None = None,
    standard_reference: StandardReference | None = None,
) -> MeasurementResult:
    """测量内存中的 sRGB 图像（[0,1]，float）。"""
    prepared = prepare_rgb(
        rgb,
        config,
        image_metadata=image_metadata,
        background_rgb=background_rgb,
        background_metadata=background_metadata,
    )
    return _measure(prepared, config, standard_reference)


def analyze_image(
    image_path: str | Path,
    config: MeasurementConfig,
    *,
    background_path: str | Path | None = None,
    standard_reference: StandardReference | None = None,
) -> MeasurementResult:
    """读取本地图片并完成一次测量。"""
    prepared = prepare_image(image_path, config, background_path=background_path)
    return _measure(prepared, config, standard_reference)


def analyze_group(
    image_paths: Sequence[str | Path],
    config: MeasurementConfig,
    *,
    background_path: str | Path | None = None,
    standard_reference: StandardReference | None = None,
) -> tuple[tuple[MeasurementResult, ...], RepeatabilitySummary]:
    """用相同配置测量多张图片并计算重复性统计。

    任意一张图片测量失败都会终止分组并抛出带文件名的 MeasurementError，
    避免在不完整的数据上计算重复性。
    """
    paths = tuple(Path(path) for path in image_paths)
    if not paths:
        raise MeasurementError("未选择用于重复测量的图像")
    results: list[MeasurementResult] = []
    for path in paths:
        try:
            results.append(
                analyze_image(
                    path,
                    config,
                    background_path=background_path,
                    standard_reference=standard_reference,
                )
            )
        except (GlazeUniformityError, OSError, ValueError) as exc:
            raise MeasurementError(f"处理图像 {path.name} 失败：{exc}") from exc
    summary = summarize_repeatability(results)
    return tuple(results), summary
