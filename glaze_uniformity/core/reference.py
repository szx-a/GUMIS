"""标准样参考配置的保存、读取与兼容性校验。"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ..config import HsvConfig, MeasurementConfig, PreprocessConfig
from ..errors import ReferenceCompatibilityError
from ..serialization import to_builtin
from .hsv import HsvHistograms
from .models import ImageMetadata, ReferenceData, RoiInfo

STANDARD_REFERENCE_KIND = "glaze_uniformity_standard_reference"
STANDARD_REFERENCE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class StandardReference:
    """可保存的标准样参考。参考色与直方图来自标准样 ROI 的有效像素。"""

    schema_version: int
    name: str
    created_at: str
    reference: ReferenceData
    source_image: ImageMetadata
    roi: RoiInfo
    preprocess: PreprocessConfig
    hsv_config: HsvConfig


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数字")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _optional_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _number(value, name)


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} 必须是字符串")
    return value


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} 必须是 JSON 对象")
    return value


def _unknown_keys(data: Mapping[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{name} 含未知字段：{', '.join(sorted(unknown))}")


def _rect4(value: Any, name: str, *, optional: bool) -> tuple[int, int, int, int] | None:
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} 不能为空")
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} 必须是长度 4 的数组")
    x0, y0, x1, y1 = (_integer(item, f"{name}[{index}]") for index, item in enumerate(value))
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
        raise ValueError(f"{name} 必须满足 0 ≤ x0 < x1 且 0 ≤ y0 < y1")
    return int(x0), int(y0), int(x1), int(y1)


def _histogram(value: Any, name: str) -> np.ndarray | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是数组")
    array = np.asarray([_number(item, f"{name}[]") for item in value], dtype=np.float64)
    if array.size == 0:
        raise ValueError(f"{name} 不能为空数组")
    if np.any(array < -1e-12) or abs(float(np.sum(array)) - 1.0) > 1e-6:
        raise ValueError(f"{name} 必须是非负且归一化的直方图")
    return array


def _construct_dataclass(cls: type, raw: Any, name: str) -> Any:
    data = _mapping(raw, name)
    allowed = {item.name for item in fields(cls)}
    _unknown_keys(data, allowed, name)
    try:
        instance = cls(**dict(data))
    except TypeError as exc:
        raise ValueError(f"{name} 字段不完整或类型错误：{exc}") from exc
    validator = getattr(instance, "validate", None)
    if validator is not None:
        validator()
    return instance


def _image_metadata_from_dict(raw: Any) -> ImageMetadata:
    data = _mapping(raw, "source_image")
    allowed = {item.name for item in fields(ImageMetadata)}
    _unknown_keys(data, allowed, "source_image")
    required = {
        "source_path",
        "file_sha256",
        "width",
        "height",
        "original_mode",
        "exif_transposed",
        "icc_profile",
        "icc_converted_to_srgb",
        "alpha_composited",
    }
    missing = required - set(data)
    if missing:
        raise ValueError(f"source_image 缺少字段：{', '.join(sorted(missing))}")
    warnings_raw = data.get("warnings", [])
    if not isinstance(warnings_raw, (list, tuple)) or any(
        not isinstance(item, str) for item in warnings_raw
    ):
        raise ValueError("source_image.warnings 必须是字符串数组")
    booleans = ("exif_transposed", "icc_converted_to_srgb", "alpha_composited")
    for key in booleans:
        if not isinstance(data[key], bool):
            raise ValueError(f"source_image.{key} 必须是布尔值")
    icc_profile = data["icc_profile"]
    if icc_profile is not None:
        icc_profile = _text(icc_profile, "source_image.icc_profile")
    return ImageMetadata(
        source_path=_text(data["source_path"], "source_image.source_path"),
        file_sha256=_text(data["file_sha256"], "source_image.file_sha256"),
        width=_integer(data["width"], "source_image.width"),
        height=_integer(data["height"], "source_image.height"),
        original_mode=_text(data["original_mode"], "source_image.original_mode"),
        exif_transposed=data["exif_transposed"],
        icc_profile=icc_profile,
        icc_converted_to_srgb=data["icc_converted_to_srgb"],
        alpha_composited=data["alpha_composited"],
        warnings=tuple(warnings_raw),
    )


def _roi_info_from_dict(raw: Any) -> RoiInfo:
    data = _mapping(raw, "roi")
    allowed = {item.name for item in fields(RoiInfo)}
    _unknown_keys(data, allowed, "roi")
    required = {"mode", "method", "bbox", "area_px", "foreground_ratio"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"roi 缺少字段：{', '.join(sorted(missing))}")
    mode = _text(data["mode"], "roi.mode")
    if mode not in ("manual", "auto"):
        raise ValueError("roi.mode 只能是 'manual' 或 'auto'")
    bbox = _rect4(data["bbox"], "roi.bbox", optional=False)
    assert bbox is not None
    background_used = data.get("background_used", False)
    if not isinstance(background_used, bool):
        raise ValueError("roi.background_used 必须是布尔值")
    return RoiInfo(
        mode=mode,
        method=_text(data["method"], "roi.method"),
        bbox=bbox,
        area_px=_integer(data["area_px"], "roi.area_px"),
        foreground_ratio=_number(data["foreground_ratio"], "roi.foreground_ratio"),
        rect=_rect4(data.get("rect"), "roi.rect", optional=True),
        threshold_de=_optional_number(data.get("threshold_de"), "roi.threshold_de"),
        background_used=background_used,
    )


def _reference_from_dict(raw: Any) -> ReferenceData:
    data = _mapping(raw, "reference")
    allowed = {
        "mode",
        "kind",
        "lab",
        "hsv",
        "hsv_hue_bins",
        "hsv_sv_bins",
        "hsv_min_saturation",
        "source",
    }
    _unknown_keys(data, allowed, "reference")
    missing = allowed - set(data)
    if missing:
        raise ValueError(f"reference 缺少字段：{', '.join(sorted(missing))}")
    mode = _text(data["mode"], "reference.mode")
    if mode != "standard":
        raise ValueError("标准样参考文件的 reference.mode 必须为 'standard'")
    kind = _text(data["kind"], "reference.kind")
    lab_raw = data["lab"]
    if not isinstance(lab_raw, (list, tuple)) or len(lab_raw) != 3:
        raise ValueError("reference.lab 必须是长度 3 的数组")
    lab = tuple(_number(item, f"reference.lab[{index}]") for index, item in enumerate(lab_raw))
    hsv_raw = _mapping(data["hsv"], "reference.hsv")
    hsv_allowed = {"hist_h", "hist_s", "hist_v", "hue_mean", "hue_valid_ratio"}
    _unknown_keys(hsv_raw, hsv_allowed, "reference.hsv")
    hsv = HsvHistograms(
        hist_h=_histogram(hsv_raw.get("hist_h"), "reference.hsv.hist_h"),
        hist_s=_histogram(hsv_raw.get("hist_s"), "reference.hsv.hist_s"),
        hist_v=_histogram(hsv_raw.get("hist_v"), "reference.hsv.hist_v"),
        hue_mean=_optional_number(hsv_raw.get("hue_mean"), "reference.hsv.hue_mean"),
        hue_valid_ratio=_optional_number(
            hsv_raw.get("hue_valid_ratio"), "reference.hsv.hue_valid_ratio"
        ),
    )
    source = data["source"]
    if not isinstance(source, Mapping):
        raise ValueError("reference.source 必须是 JSON 对象")
    return ReferenceData(
        mode=mode,
        kind=kind,
        lab=(float(lab[0]), float(lab[1]), float(lab[2])),
        hsv=hsv,
        hsv_hue_bins=_integer(data["hsv_hue_bins"], "reference.hsv_hue_bins"),
        hsv_sv_bins=_integer(data["hsv_sv_bins"], "reference.hsv_sv_bins"),
        hsv_min_saturation=_number(data["hsv_min_saturation"], "reference.hsv_min_saturation"),
        source=dict(source),
    )


def _validate_histograms(profile: StandardReference) -> None:
    reference = profile.reference
    if reference.hsv_hue_bins != profile.hsv_config.hue_bins:
        raise ValueError("reference.hsv_hue_bins 与 hsv_config.hue_bins 不一致")
    if reference.hsv_sv_bins != profile.hsv_config.sv_bins:
        raise ValueError("reference.hsv_sv_bins 与 hsv_config.sv_bins 不一致")
    if not math.isclose(
        reference.hsv_min_saturation,
        profile.hsv_config.min_saturation,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("reference.hsv_min_saturation 与 hsv_config.min_saturation 不一致")
    hsv = reference.hsv
    if hsv.hist_h is not None and hsv.hist_h.size != profile.hsv_config.hue_bins:
        raise ValueError("参考色相直方图长度与 hue_bins 不一致")
    for name, histogram in (("hist_s", hsv.hist_s), ("hist_v", hsv.hist_v)):
        if histogram is not None and histogram.size != profile.hsv_config.sv_bins:
            raise ValueError(f"参考 {name} 长度与 sv_bins 不一致")
    if hsv.hue_mean is not None and not 0.0 <= hsv.hue_mean < 1.0:
        raise ValueError("参考 hue_mean 必须在 [0, 1) 内")
    if hsv.hue_valid_ratio is not None and not 0.0 <= hsv.hue_valid_ratio <= 1.0:
        raise ValueError("参考 hue_valid_ratio 必须在 [0, 1] 内")


def _validate_profile_structure(profile: StandardReference) -> None:
    if not isinstance(profile, StandardReference):
        raise TypeError("profile 必须是 StandardReference")
    if profile.schema_version != STANDARD_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"不支持的标准样参考版本：{profile.schema_version}"
            f"（当前为 {STANDARD_REFERENCE_SCHEMA_VERSION}）"
        )
    _text(profile.name, "name")
    _text(profile.created_at, "created_at")
    if profile.reference.mode != "standard":
        raise ValueError("标准样参考的 reference.mode 必须为 'standard'")
    profile.preprocess.validate()
    profile.hsv_config.validate()
    _validate_histograms(profile)


def standard_reference_to_dict(profile: StandardReference) -> dict[str, Any]:
    """转换为可写入 JSON 的字典。"""
    _validate_profile_structure(profile)
    payload = to_builtin(profile)
    assert isinstance(payload, dict)
    return {"kind": STANDARD_REFERENCE_KIND, **payload}


def standard_reference_from_dict(data: Any) -> StandardReference:
    payload = _mapping(data, "标准样参考文件")
    allowed = {
        "kind",
        "schema_version",
        "name",
        "created_at",
        "reference",
        "source_image",
        "roi",
        "preprocess",
        "hsv_config",
    }
    _unknown_keys(payload, allowed, "标准样参考文件")
    missing = allowed - set(payload)
    if missing:
        raise ValueError(f"标准样参考文件缺少字段：{', '.join(sorted(missing))}")
    if payload["kind"] != STANDARD_REFERENCE_KIND:
        raise ValueError("文件 kind 不是标准样参考（glaze_uniformity_standard_reference）")
    schema_version = _integer(payload["schema_version"], "schema_version")
    if schema_version != STANDARD_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"不支持的标准样参考版本：{schema_version}"
            f"（当前为 {STANDARD_REFERENCE_SCHEMA_VERSION}）"
        )
    profile = StandardReference(
        schema_version=schema_version,
        name=_text(payload["name"], "name"),
        created_at=_text(payload["created_at"], "created_at"),
        reference=_reference_from_dict(payload["reference"]),
        source_image=_image_metadata_from_dict(payload["source_image"]),
        roi=_roi_info_from_dict(payload["roi"]),
        preprocess=_construct_dataclass(PreprocessConfig, payload["preprocess"], "preprocess"),
        hsv_config=_construct_dataclass(HsvConfig, payload["hsv_config"], "hsv_config"),
    )
    _validate_profile_structure(profile)
    return profile


def save_standard_reference(profile: StandardReference, path: str | Path) -> Path:
    """原子写入标准样参考 JSON 文件。"""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = standard_reference_to_dict(profile)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp_path = output_path.with_name(output_path.name + ".tmp")
    temp_path.write_text(text, encoding="utf-8")
    temp_path.replace(output_path)
    return output_path


def load_standard_reference(path: str | Path) -> StandardReference:
    """读取并校验标准样参考 JSON 文件。"""
    reference_path = Path(path)
    try:
        raw_text = reference_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        return standard_reference_from_dict(data)
    except ReferenceCompatibilityError:
        raise
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise ReferenceCompatibilityError(
            f"无法载入标准样参考：{reference_path}（{exc}）"
        ) from exc


def assert_reference_compatible(profile: StandardReference, config: MeasurementConfig) -> None:
    """标准样参考必须与当前测量配置的参考定义一致，否则要求重新创建。"""
    _validate_profile_structure(profile)
    config.validate()
    if profile.reference.mode != "standard":
        raise ReferenceCompatibilityError("当前参考不是标准样参考")

    issues: list[str] = []
    if profile.hsv_config.hue_bins != config.hsv.hue_bins:
        issues.append(
            f"色相直方图分箱不同（标准样 {profile.hsv_config.hue_bins}，当前 {config.hsv.hue_bins}）"
        )
    if profile.hsv_config.sv_bins != config.hsv.sv_bins:
        issues.append(
            f"S/V 直方图分箱不同（标准样 {profile.hsv_config.sv_bins}，当前 {config.hsv.sv_bins}）"
        )
    if not math.isclose(
        profile.hsv_config.min_saturation,
        config.hsv.min_saturation,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        issues.append(
            "最小饱和度不同"
            f"（标准样 {profile.hsv_config.min_saturation:g}，当前 {config.hsv.min_saturation:g}）"
        )

    if not math.isclose(
        profile.preprocess.gaussian_sigma_px,
        config.preprocess.gaussian_sigma_px,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        issues.append(
            "高斯平滑 sigma 不同"
            f"（标准样 {profile.preprocess.gaussian_sigma_px:g}，当前 {config.preprocess.gaussian_sigma_px:g}）"
        )
    if profile.preprocess.artifact_local_median_ksize != config.preprocess.artifact_local_median_ksize:
        issues.append("伪影检测局部中值窗口不同")
    if not math.isclose(
        profile.preprocess.artifact_delta_e_threshold,
        config.preprocess.artifact_delta_e_threshold,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        issues.append("伪影检测 ΔE 阈值不同")
    if profile.preprocess.artifact_max_area_px != config.preprocess.artifact_max_area_px:
        issues.append("伪影检测最大面积不同")

    if issues:
        raise ReferenceCompatibilityError(
            "标准样参考与当前设置不兼容："
            + "；".join(issues)
            + "。请使用当前设置重新创建标准样参考。"
        )
