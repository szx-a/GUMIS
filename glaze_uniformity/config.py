"""配置模型与默认值。

所有会影响测量结果或可复现性的参数都集中在这里，并随着结果一起保存。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Any, Mapping

CONFIG_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"


def _check_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是数字")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须是整数")
    return value


@dataclass(frozen=True)
class GridConfig:
    """分块设置。

    fixed：固定 rows x cols 网格，默认 10x10。
    adaptive：按目标块尺寸自适应计算行列数，每块边长不超过目标值。
    """

    mode: str = "fixed"
    rows: int = 10
    cols: int = 10
    adaptive_block_size_px: int = 120

    def validate(self) -> None:
        if self.mode not in ("fixed", "adaptive"):
            raise ValueError("grid.mode 只能是 'fixed' 或 'adaptive'")
        _check_int(self.rows, "grid.rows")
        _check_int(self.cols, "grid.cols")
        _check_int(self.adaptive_block_size_px, "grid.adaptive_block_size_px")
        if self.rows < 1 or self.cols < 1:
            raise ValueError("grid.rows 与 grid.cols 必须 ≥ 1")
        if self.adaptive_block_size_px < 1:
            raise ValueError("grid.adaptive_block_size_px 必须 ≥ 1")


@dataclass(frozen=True)
class RoiConfig:
    """ROI 设置。auto 模式优先使用调用方提供的空白背景图，否则使用图像边缘背景统计。"""

    mode: str = "manual"
    rect: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1)，右下开区间

    def validate(self) -> None:
        if self.mode not in ("manual", "auto"):
            raise ValueError("roi.mode 只能是 'manual' 或 'auto'")
        if self.rect is not None:
            if not isinstance(self.rect, tuple) or len(self.rect) != 4:
                raise ValueError("roi.rect 必须是 (x0, y0, x1, y1) 四元组")
            for index, value in enumerate(self.rect):
                _check_int(value, f"roi.rect[{index}]")
            x0, y0, x1, y1 = self.rect
            if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0:
                raise ValueError("roi.rect 必须满足 0 ≤ x0 < x1 且 0 ≤ y0 < y1")


@dataclass(frozen=True)
class ThresholdsConfig:
    """ΔE00 与 HSV 相关系数的判定阈值。"""

    excellent_de: float = 0.8
    acceptable_de: float = 1.5
    tolerance_ratio: float = 0.05  # 允许超出阈值的面积比例，默认 5%
    hsv_good: float = 0.9
    hsv_acceptable: float = 0.8
    hsv_warning: float = 0.7

    def validate(self) -> None:
        for name in (
            "excellent_de",
            "acceptable_de",
            "tolerance_ratio",
            "hsv_good",
            "hsv_acceptable",
            "hsv_warning",
        ):
            _check_number(getattr(self, name), name)
        if self.excellent_de <= 0 or self.acceptable_de <= 0:
            raise ValueError("ΔE00 阈值必须大于 0")
        if self.excellent_de > self.acceptable_de:
            raise ValueError("excellent_de 不能大于 acceptable_de")
        if not 0.0 <= self.tolerance_ratio < 1.0:
            raise ValueError("tolerance_ratio 必须在 [0, 1) 内")
        if not 0.0 <= self.hsv_warning <= self.hsv_acceptable <= self.hsv_good <= 1.0:
            raise ValueError("HSV 阈值必须满足 0 ≤ hsv_warning ≤ hsv_acceptable ≤ hsv_good ≤ 1")


@dataclass(frozen=True)
class HsvConfig:
    """HSV 直方图相关设置。"""

    hue_bins: int = 36
    sv_bins: int = 32
    min_saturation: float = 0.05
    align_hue_to_reference: bool = True

    def validate(self) -> None:
        _check_int(self.hue_bins, "hsv.hue_bins")
        _check_int(self.sv_bins, "hsv.sv_bins")
        if self.hue_bins < 2 or self.sv_bins < 2:
            raise ValueError("HSV 直方图分箱数必须 ≥ 2")
        _check_number(self.min_saturation, "hsv.min_saturation")
        if not 0.0 <= self.min_saturation < 1.0:
            raise ValueError("hsv.min_saturation 必须在 [0, 1) 内")
        if not isinstance(self.align_hue_to_reference, bool):
            raise ValueError("hsv.align_hue_to_reference 必须是布尔值")


@dataclass(frozen=True)
class PreprocessConfig:
    """去噪、伪影剔除、分块有效性及自动 ROI 设置。"""

    gaussian_sigma_px: float = 1.0
    artifact_local_median_ksize: int = 5
    artifact_delta_e_threshold: float = 2.0
    artifact_same_color_de: float = 1.0
    artifact_max_area_px: int = 100
    min_block_valid_ratio: float = 0.5
    auto_roi_border_fraction: float = 0.02
    auto_roi_border_sigma: float = 6.0
    auto_roi_min_foreground_ratio: float = 0.01
    auto_roi_max_foreground_ratio: float = 0.999
    auto_roi_min_component_ratio: float = 0.0005

    def validate(self) -> None:
        _check_number(self.gaussian_sigma_px, "preprocess.gaussian_sigma_px")
        if self.gaussian_sigma_px < 0:
            raise ValueError("preprocess.gaussian_sigma_px 不能小于 0")
        _check_int(self.artifact_local_median_ksize, "preprocess.artifact_local_median_ksize")
        if self.artifact_local_median_ksize < 3 or self.artifact_local_median_ksize % 2 == 0:
            raise ValueError("preprocess.artifact_local_median_ksize 必须是 ≥ 3 的奇数")
        _check_number(self.artifact_delta_e_threshold, "preprocess.artifact_delta_e_threshold")
        if self.artifact_delta_e_threshold < 0:
            raise ValueError("preprocess.artifact_delta_e_threshold 不能小于 0")
        _check_number(self.artifact_same_color_de, "preprocess.artifact_same_color_de")
        if self.artifact_same_color_de < 0:
            raise ValueError("preprocess.artifact_same_color_de 不能小于 0")
        _check_int(self.artifact_max_area_px, "preprocess.artifact_max_area_px")
        if self.artifact_max_area_px < 0:
            raise ValueError("preprocess.artifact_max_area_px 不能小于 0")
        _check_number(self.min_block_valid_ratio, "preprocess.min_block_valid_ratio")
        if not 0.0 < self.min_block_valid_ratio <= 1.0:
            raise ValueError("preprocess.min_block_valid_ratio 必须在 (0, 1] 内")
        _check_number(self.auto_roi_border_fraction, "preprocess.auto_roi_border_fraction")
        if not 0.0 < self.auto_roi_border_fraction < 0.5:
            raise ValueError("preprocess.auto_roi_border_fraction 必须在 (0, 0.5) 内")
        _check_number(self.auto_roi_border_sigma, "preprocess.auto_roi_border_sigma")
        if self.auto_roi_border_sigma <= 0:
            raise ValueError("preprocess.auto_roi_border_sigma 必须大于 0")
        _check_number(self.auto_roi_min_foreground_ratio, "preprocess.auto_roi_min_foreground_ratio")
        _check_number(self.auto_roi_max_foreground_ratio, "preprocess.auto_roi_max_foreground_ratio")
        if not 0.0 < self.auto_roi_min_foreground_ratio < self.auto_roi_max_foreground_ratio <= 1.0:
            raise ValueError(
                "需要 0 < auto_roi_min_foreground_ratio < auto_roi_max_foreground_ratio ≤ 1"
            )
        _check_number(self.auto_roi_min_component_ratio, "preprocess.auto_roi_min_component_ratio")
        if not 0.0 <= self.auto_roi_min_component_ratio < 1.0:
            raise ValueError("preprocess.auto_roi_min_component_ratio 必须在 [0, 1) 内")


@dataclass(frozen=True)
class MeasurementConfig:
    """一次测量使用的完整配置。"""

    schema_version: int = CONFIG_SCHEMA_VERSION
    reference_mode: str = "image_mean"  # image_mean | standard
    grid: GridConfig = field(default_factory=GridConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    hsv: HsvConfig = field(default_factory=HsvConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    roi: RoiConfig = field(default_factory=RoiConfig)

    def validate(self) -> None:
        _check_int(self.schema_version, "schema_version")
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"不支持的配置版本：{self.schema_version}（当前为 {CONFIG_SCHEMA_VERSION}）"
            )
        if self.reference_mode not in ("image_mean", "standard"):
            raise ValueError("reference_mode 只能是 'image_mean' 或 'standard'")
        for name, expected in (
            ("grid", GridConfig),
            ("thresholds", ThresholdsConfig),
            ("hsv", HsvConfig),
            ("preprocess", PreprocessConfig),
            ("roi", RoiConfig),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ValueError(f"{name} 必须是 {expected.__name__} 对象")
        self.grid.validate()
        self.thresholds.validate()
        self.hsv.validate()
        self.preprocess.validate()
        self.roi.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def _merged_section(default_obj: Any, raw: Any, name: str) -> dict[str, Any]:
    base = asdict(default_obj)
    if raw is None:
        raise ValueError(f"{name} 不能为 null")
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} 必须是 JSON 对象")
    unknown = set(raw) - set(base)
    if unknown:
        raise ValueError(f"{name} 含未知字段：{', '.join(sorted(unknown))}")
    base.update(raw)
    return base


def _normalize_rect(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    return value


def config_from_dict(data: Any) -> MeasurementConfig:
    """从 JSON 对象构造并验证配置；未知字段、错误类型和非法范围都会被拒绝。"""
    if not isinstance(data, Mapping):
        raise ValueError("配置根节点必须是 JSON 对象")
    allowed = {item.name for item in fields(MeasurementConfig)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"配置含未知字段：{', '.join(sorted(unknown))}")

    roi_values = _merged_section(RoiConfig(), data.get("roi", {}), "roi")
    roi_values["rect"] = _normalize_rect(roi_values.get("rect"))

    config = MeasurementConfig(
        schema_version=data.get("schema_version", CONFIG_SCHEMA_VERSION),
        reference_mode=data.get("reference_mode", "image_mean"),
        grid=GridConfig(**_merged_section(GridConfig(), data.get("grid", {}), "grid")),
        thresholds=ThresholdsConfig(
            **_merged_section(ThresholdsConfig(), data.get("thresholds", {}), "thresholds")
        ),
        hsv=HsvConfig(**_merged_section(HsvConfig(), data.get("hsv", {}), "hsv")),
        preprocess=PreprocessConfig(
            **_merged_section(PreprocessConfig(), data.get("preprocess", {}), "preprocess")
        ),
        roi=RoiConfig(**roi_values),
    )
    config.validate()
    return config


def load_config(path: str | Path | None = None) -> MeasurementConfig:
    """读取配置文件；path 为空时读取 configs/default.json。"""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return config_from_dict(data)


def save_config(config: MeasurementConfig, path: str | Path) -> Path:
    """把配置原子写入 JSON 文件。"""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp_path = config_path.with_name(config_path.name + ".tmp")
    temp_path.write_text(payload, encoding="utf-8")
    temp_path.replace(config_path)
    return config_path
