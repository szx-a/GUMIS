"""预处理：识别并去除空间上孤立的小伪影。

判定规则（保守）：像素颜色与局部中值滤波结果的 CIEDE2000 差值超过阈值，
所属连通域面积不超过上限，且邻域内不存在与其同色延展的像素时，才视为
灰尘、反光点、孤点并剔除。最后一条用于避免把大块真实色斑的边角误当噪声。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, median_filter

from ..config import PreprocessConfig
from .color import delta_e00


@dataclass(frozen=True)
class ArtifactResult:
    artifact_mask: np.ndarray
    valid_mask: np.ndarray
    artifact_components: int
    artifact_px: int


def _local_median_lab(lab: np.ndarray, ksize: int) -> np.ndarray:
    if ksize in (3, 5):
        median = np.empty(lab.shape, dtype=np.float32)
        for channel in range(lab.shape[2]):
            median[..., channel] = cv2.medianBlur(
                lab[..., channel].astype(np.float32), ksize
            )
        return median.astype(np.float64)
    filtered = median_filter(lab, size=(ksize, ksize, 1), mode="reflect")
    return np.asarray(filtered, dtype=np.float64)


def detect_small_artifacts(
    lab_raw: np.ndarray, roi_mask: np.ndarray, config: PreprocessConfig
) -> ArtifactResult:
    """在 ROI 内剔除孤立的小伪影，返回伪影掩膜与有效掩膜。"""
    config.validate()
    lab = np.asarray(lab_raw, dtype=np.float64)
    mask = np.asarray(roi_mask)
    if lab.ndim != 3 or lab.shape[2] != 3:
        raise ValueError("Lab 图像必须为 H×W×3 数组")
    if mask.dtype != np.bool_ or mask.shape != lab.shape[:2]:
        raise ValueError("roi_mask 必须是与原图同尺寸的布尔数组")
    if not np.all(np.isfinite(lab)):
        raise ValueError("Lab 图像包含非有限数值")

    if config.artifact_max_area_px <= 0 or config.artifact_delta_e_threshold <= 0:
        artifact_mask = np.zeros(lab.shape[:2], dtype=bool)
        return ArtifactResult(
            artifact_mask=artifact_mask,
            valid_mask=mask.copy(),
            artifact_components=0,
            artifact_px=0,
        )

    median_lab = _local_median_lab(lab, config.artifact_local_median_ksize)
    contrast = np.asarray(delta_e00(lab, median_lab), dtype=np.float64)
    candidates = (contrast > config.artifact_delta_e_threshold) & mask
    # 局部中值窗口大于伪影时能完整标记伪影；当伪影略大于窗口时，先填补候选
    # 掩膜的孔洞，按完整连通域面积判断是否属于需剔除的小伪影，避免只删掉边缘。
    candidates = binary_fill_holes(candidates)
    candidate_uint8 = candidates.astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate_uint8, connectivity=8)
    artifact_mask = np.zeros(lab.shape[:2], dtype=bool)
    artifact_components = 0
    dilation_kernel = np.ones((3, 3), dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > config.artifact_max_area_px:
            continue
        component = labels == label
        mean_lab = np.mean(lab[component], axis=0)
        left = int(stats[label, cv2.CC_STAT_LEFT])
        top = int(stats[label, cv2.CC_STAT_TOP])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        x0 = max(0, left - 1)
        y0 = max(0, top - 1)
        x1 = min(lab.shape[1], left + width + 1)
        y1 = min(lab.shape[0], top + height + 1)
        local_component = labels[y0:y1, x0:x1] == label
        dilated = cv2.dilate(local_component.astype(np.uint8), dilation_kernel)
        neighbors = (
            dilated.astype(bool)
            & ~local_component
            & mask[y0:y1, x0:x1]
        )
        if np.any(neighbors):
            neighbor_labs = lab[y0:y1, x0:x1][neighbors]
            neighbor_de = np.asarray(delta_e00(neighbor_labs, mean_lab), dtype=np.float64)
            if np.any(neighbor_de <= config.artifact_same_color_de):
                # 该小连通域邻接同色像素，属于更大色块/真实不均匀区域的边角，不剔除。
                continue
        artifact_mask |= component
        artifact_components += 1

    valid_mask = mask & ~artifact_mask
    artifact_px = int(np.count_nonzero(artifact_mask))
    return ArtifactResult(
        artifact_mask=artifact_mask,
        valid_mask=valid_mask,
        artifact_components=artifact_components,
        artifact_px=artifact_px,
    )
