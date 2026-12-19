"""ROI 提取：手动矩形与自动背景分割。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu

from ..config import PreprocessConfig, RoiConfig
from ..errors import RoiExtractionError
from .blocks import mask_bbox
from .color import delta_e00
from .models import RoiInfo


@dataclass(frozen=True)
class RoiExtraction:
    mask: np.ndarray
    info: RoiInfo


def _border_mask(shape: tuple[int, int], fraction: float) -> np.ndarray:
    height, width = shape
    band = max(1, int(round(min(height, width) * fraction)))
    mask = np.zeros((height, width), dtype=bool)
    mask[:band, :] = True
    mask[-band:, :] = True
    mask[:, :band] = True
    mask[:, -band:] = True
    return mask


def _validate_lab(lab: np.ndarray) -> np.ndarray:
    array = np.asarray(lab, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Lab 图像必须为 H×W×3 数组")
    if not np.all(np.isfinite(array)):
        raise ValueError("Lab 图像包含非有限数值")
    return array


def manual_rect_mask(shape: tuple[int, int], rect: tuple[int, int, int, int] | None) -> np.ndarray:
    """由 (x0, y0, x1, y1) 构造矩形 ROI 掩膜。"""
    if rect is None:
        raise RoiExtractionError("手动 ROI 未指定；请先框选 ROI 或设置 roi.rect")
    height, width = shape
    x0, y0, x1, y1 = rect
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
        raise RoiExtractionError(
            f"ROI {rect} 超出图像范围 {width}×{height}，或宽高不是正数"
        )
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _auto_roi(
    lab: np.ndarray, config: PreprocessConfig, background_lab: np.ndarray | None
) -> tuple[np.ndarray, str, float, bool]:
    height, width = lab.shape[:2]
    if background_lab is not None:
        background = _validate_lab(background_lab)
        if background.shape != lab.shape:
            raise RoiExtractionError(
                "空白背景图与待测图尺寸不一致；自动 ROI 需要相同尺寸的背景图"
            )
        de_map = np.asarray(delta_e00(lab, background), dtype=np.float64)
        method = "auto_background"
        background_used = True
    else:
        border = _border_mask((height, width), config.auto_roi_border_fraction)
        background_lab_value = np.median(lab[border], axis=0)
        de_map = np.asarray(delta_e00(lab, background_lab_value), dtype=np.float64)
        method = "auto_border"
        background_used = False

    border = _border_mask((height, width), config.auto_roi_border_fraction)
    border_values = de_map[border]
    background_median = float(np.median(border_values))
    background_mad = float(np.median(np.abs(border_values - background_median))) * 1.4826
    guard = background_median + config.auto_roi_border_sigma * background_mad

    value_range = float(np.max(de_map) - np.min(de_map))
    if not np.isfinite(value_range) or value_range <= 1e-12:
        raise RoiExtractionError("自动 ROI 失败：图像与背景没有可区分的色差，请改用手动 ROI")
    otsu = float(threshold_otsu(de_map))
    threshold = max(otsu, guard)
    if threshold >= float(np.max(de_map)):
        raise RoiExtractionError("自动 ROI 失败：未找到稳定的前景，请改用手动 ROI")

    candidate = (de_map > threshold).astype(np.uint8)
    kernel_size = 3 if min(height, width) < 400 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:
        raise RoiExtractionError("自动 ROI 失败：未检测到样品前景，请改用手动 ROI")

    min_component_px = max(1, int(round(config.auto_roi_min_component_ratio * height * width)))
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    eligible = np.flatnonzero(component_areas >= min_component_px) + 1
    if eligible.size == 0:
        raise RoiExtractionError("自动 ROI 失败：前景连通域过小，请改用手动 ROI")
    largest_label = int(eligible[int(np.argmax(component_areas[eligible - 1]))])
    mask = binary_fill_holes(labels == largest_label)

    foreground_ratio = float(np.count_nonzero(mask)) / float(height * width)
    if not (
        config.auto_roi_min_foreground_ratio
        <= foreground_ratio
        <= config.auto_roi_max_foreground_ratio
    ):
        raise RoiExtractionError(
            f"自动 ROI 前景占比 {foreground_ratio:.2%} 不在合理范围，请改用手动 ROI"
        )
    return mask, method, threshold, background_used


def extract_roi(
    lab_raw: np.ndarray,
    roi_config: RoiConfig,
    preprocess_config: PreprocessConfig,
    background_lab: np.ndarray | None = None,
) -> RoiExtraction:
    """提取 ROI，返回掩膜与可追溯信息。"""
    roi_config.validate()
    preprocess_config.validate()
    lab = _validate_lab(lab_raw)
    height, width = lab.shape[:2]

    if roi_config.mode == "manual":
        mask = manual_rect_mask((height, width), roi_config.rect)
        rect = roi_config.rect
        assert rect is not None
        area_px = int(np.count_nonzero(mask))
        info = RoiInfo(
            mode="manual",
            method="manual_rect",
            bbox=rect,
            area_px=area_px,
            foreground_ratio=area_px / float(height * width),
            rect=rect,
            threshold_de=None,
            background_used=False,
        )
        return RoiExtraction(mask=mask, info=info)

    mask, method, threshold, background_used = _auto_roi(lab, preprocess_config, background_lab)
    bbox = mask_bbox(mask)
    if bbox is None:
        raise RoiExtractionError("自动 ROI 得到空区域")
    area_px = int(np.count_nonzero(mask))
    info = RoiInfo(
        mode="auto",
        method=method,
        bbox=bbox,
        area_px=area_px,
        foreground_ratio=area_px / float(height * width),
        rect=None,
        threshold_de=threshold,
        background_used=background_used,
    )
    return RoiExtraction(mask=mask, info=info)
