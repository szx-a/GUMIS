"""JSON 与 CSV 输出。"""

from __future__ import annotations

import csv
from datetime import datetime
import io
import json
from pathlib import Path
from typing import Any

from ..core.hsv import HSV_LEVEL_LABELS
from ..core.models import MeasurementResult
from ..core.repeatability import RepeatabilitySummary
from ..serialization import to_builtin

MEASUREMENT_SCHEMA = "glaze_uniformity_measurement"
REPEATABILITY_SCHEMA = "glaze_uniformity_repeatability"

BLOCK_CSV_HEADER = (
    "row_1based",
    "col_1based",
    "x0",
    "y0",
    "x1",
    "y1",
    "total_px",
    "valid_px",
    "valid_ratio",
    "is_valid",
    "mean_l",
    "mean_a",
    "mean_b",
    "delta_e00",
    "hsv_r_h",
    "hsv_r_s",
    "hsv_r_v",
    "hsv_r_mean",
    "hue_shift_deg",
    "hue_valid_ratio",
    "le_excellent",
    "le_acceptable",
    "gt_acceptable",
)
HSV_HISTOGRAM_CSV_HEADER = (
    "channel",
    "bin_index_1based",
    "bin_left",
    "bin_right",
    "reference",
    "block_mean",
    "p5",
    "p95",
    "n_blocks",
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_atomic_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_name(output.name + ".tmp")
    temp_path.write_text(text, encoding=encoding)
    temp_path.replace(output)
    return output


def _format_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return value


def measurement_to_dict(result: MeasurementResult) -> dict[str, Any]:
    """把单次测量结果转换为 JSON 可序列化的字典（不含逐块数据，逐块数据见 CSV）。"""
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    return {
        "schema": MEASUREMENT_SCHEMA,
        "schema_version": result.schema_version,
        "exported_at": _now_iso(),
        "software_version": result.software_version,
        "created_at": result.created_at,
        "image": to_builtin(result.image),
        "background_image": (
            to_builtin(result.background_image) if result.background_image is not None else None
        ),
        "config": result.config.to_dict(),
        "roi": to_builtin(result.roi),
        "reference": to_builtin(result.reference),
        "summary": to_builtin(result.summary),
        "hsv": to_builtin(result.hsv),
        "hsv_auxiliary": {
            "role": "auxiliary_only",
            "level": result.hsv.level,
            "level_label": (
                HSV_LEVEL_LABELS.get(result.hsv.level, result.hsv.level)
                if result.hsv.level is not None
                else "不可用"
            ),
            "notice": (
                "HSV 直方图与相关系数仅作辅助筛查和预警，不参与最终等级判定；"
                "最终等级由 CIELAB ΔE00 面积占比规则决定。"
            ),
        },
        "hsv_histograms": to_builtin(result.hsv_histograms),
        "grade": to_builtin(result.grade),
        "warnings": list(result.warnings),
        # 首版使用本地图片输入；相机接入后在此记录曝光、增益、白平衡等参数。
        "acquisition_parameters": None,
    }


def write_measurement_json(result: MeasurementResult, path: str | Path) -> Path:
    """写入指标与参数 JSON；不含逐块数据。"""
    payload = measurement_to_dict(result)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return _write_atomic_text(path, text, encoding="utf-8")


def write_blocks_csv(result: MeasurementResult, path: str | Path) -> Path:
    """写入逐块数据 CSV。

    分块行列号 row_1based / col_1based 从 1 开始；像素坐标 x0,y0,x1,y1
    从 0 开始，右下开区间。数值保持完整浮点精度。
    """
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(BLOCK_CSV_HEADER)
    for block in result.blocks:
        mean_l, mean_a, mean_b = block.mean_lab if block.mean_lab is not None else (None, None, None)
        row = (
            block.row + 1,
            block.col + 1,
            block.x0,
            block.y0,
            block.x1,
            block.y1,
            block.total_px,
            block.valid_px,
            block.valid_ratio,
            block.is_valid,
            mean_l,
            mean_a,
            mean_b,
            block.delta_e00,
            block.hsv_r_h,
            block.hsv_r_s,
            block.hsv_r_v,
            block.hsv_r_mean,
            block.hue_shift_deg,
            block.hue_valid_ratio,
            block.le_excellent,
            block.le_acceptable,
            block.gt_acceptable,
        )
        writer.writerow([_format_cell(value) for value in row])
    return _write_atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def write_hsv_histogram_csv(result: MeasurementResult, path: str | Path) -> Path:
    """写入 H/S/V 直方图分布数据（参考分布与分块面积加权分布带）。

    每个通道每行一个分箱。H 的参考直方图或分块统计不可用时对应单元格为空。
    这些数据正是 HSV 直方图 PNG 的数值来源；H 为未对齐的原始色相分布。
    """
    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    histogram_data = result.hsv_histograms
    if histogram_data is None:
        raise ValueError("测量结果缺少 HSV 直方图统计数据")

    def value_at(values, index):
        return None if values is None else float(values[index])

    reference = result.reference.hsv
    channels = (
        (
            "H",
            histogram_data.hue_bins,
            reference.hist_h,
            histogram_data.mean_h,
            histogram_data.p5_h,
            histogram_data.p95_h,
            histogram_data.n_hue_blocks,
        ),
        (
            "S",
            histogram_data.sv_bins,
            reference.hist_s,
            histogram_data.mean_s,
            histogram_data.p5_s,
            histogram_data.p95_s,
            histogram_data.n_s_blocks,
        ),
        (
            "V",
            histogram_data.sv_bins,
            reference.hist_v,
            histogram_data.mean_v,
            histogram_data.p5_v,
            histogram_data.p95_v,
            histogram_data.n_v_blocks,
        ),
    )
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(HSV_HISTOGRAM_CSV_HEADER)
    for channel, bins, ref_values, mean, p5, p95, n_blocks in channels:
        for index in range(bins):
            row = (
                channel,
                index + 1,
                index / bins,
                (index + 1) / bins,
                value_at(ref_values, index),
                value_at(mean, index),
                value_at(p5, index),
                value_at(p95, index),
                n_blocks,
            )
            writer.writerow([_format_cell(value) for value in row])
    return _write_atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def repeatability_to_dict(summary: RepeatabilitySummary) -> dict[str, Any]:
    """把重复性统计结果转换为 JSON 可序列化的字典。"""
    if not isinstance(summary, RepeatabilitySummary):
        raise TypeError("summary 必须是 RepeatabilitySummary")
    payload = to_builtin(summary)
    assert isinstance(payload, dict)
    return {"schema": REPEATABILITY_SCHEMA, "exported_at": _now_iso(), **payload}


def write_repeatability_json(summary: RepeatabilitySummary, path: str | Path) -> Path:
    """写入重复性统计 JSON。"""
    payload = repeatability_to_dict(summary)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return _write_atomic_text(path, text, encoding="utf-8")


def write_repeatability_csv(summary: RepeatabilitySummary, path: str | Path) -> Path:
    """写入重复性统计 CSV（每行一个指标）。"""
    if not isinstance(summary, RepeatabilitySummary):
        raise TypeError("summary 必须是 RepeatabilitySummary")
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(
        ("key", "label", "kind", "n", "mean", "std", "minimum", "maximum", "values")
    )
    for metric in summary.metrics:
        values_text = ";".join(
            "" if value is None else repr(float(value)) for value in metric.values
        )
        row = (
            metric.key,
            metric.label,
            metric.kind,
            metric.n,
            metric.mean,
            metric.std,
            metric.minimum,
            metric.maximum,
            values_text,
        )
        writer.writerow([_format_cell(value) for value in row])
    return _write_atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def export_bundle(result: MeasurementResult, output_dir: str | Path) -> dict[str, Path]:
    """生成一次测量的完整输出：热力图/HSV 直方图 PNG、分区/直方图 CSV、指标 JSON、Word 报告。

    文件名固定为：热力图.png、HSV直方图.png、分区数据.csv、HSV直方图数据.csv、
    指标.json、报告.docx。
    """
    from .docx_report import write_docx_report
    from .heatmap import render_heatmap
    from .hsv_histogram import render_hsv_histogram

    if not isinstance(result, MeasurementResult):
        raise TypeError("result 必须是 MeasurementResult")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    heatmap_path = render_heatmap(result, directory / "热力图.png")
    hsv_histogram_path = render_hsv_histogram(result, directory / "HSV直方图.png")
    csv_path = write_blocks_csv(result, directory / "分区数据.csv")
    hsv_csv_path = write_hsv_histogram_csv(result, directory / "HSV直方图数据.csv")
    json_path = write_measurement_json(result, directory / "指标.json")
    docx_path = write_docx_report(
        result,
        directory / "报告.docx",
        heatmap_path=heatmap_path,
        hsv_histogram_path=hsv_histogram_path,
    )
    return {
        "heatmap": heatmap_path,
        "hsv_histogram": hsv_histogram_path,
        "blocks_csv": csv_path,
        "hsv_histogram_csv": hsv_csv_path,
        "metrics_json": json_path,
        "report_docx": docx_path,
    }


def export_repeatability_bundle(
    summary: RepeatabilitySummary, output_dir: str | Path
) -> dict[str, Path]:
    """生成重复性统计输出：重复性统计.json 与 重复性统计.csv。"""
    if not isinstance(summary, RepeatabilitySummary):
        raise TypeError("summary 必须是 RepeatabilitySummary")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = write_repeatability_json(summary, directory / "重复性统计.json")
    csv_path = write_repeatability_csv(summary, directory / "重复性统计.csv")
    return {"repeatability_json": json_path, "repeatability_csv": csv_path}
