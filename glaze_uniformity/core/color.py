"""颜色空间转换与 CIEDE2000 封装。

约定：输入图像为 sRGB（D65）编码的浮点 RGB，数值范围 [0, 1]。
所有 Lab 与 ΔE00 计算都使用 float64，避免 8 位量化误差。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import deltaE_ciede2000, rgb2hsv, rgb2lab


def validate_rgb(rgb: object) -> np.ndarray:
    """校验并返回连续的 float64 RGB 数组（H×W×3，范围 [0, 1]）。"""
    array = np.asarray(rgb, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("RGB 图像必须为 H×W×3 数组")
    if not np.all(np.isfinite(array)):
        raise ValueError("RGB 图像包含非有限数值")
    if array.size and (float(array.min()) < 0.0 or float(array.max()) > 1.0):
        raise ValueError("RGB 数值必须在 [0, 1] 内（sRGB 浮点）")
    return np.ascontiguousarray(array)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB 传输函数 → 线性光 RGB。"""
    array = np.asarray(rgb, dtype=np.float64)
    return np.where(
        array <= 0.04045,
        array / 12.92,
        ((array + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """线性光 RGB → sRGB 传输函数。"""
    array = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(
        array <= 0.0031308,
        12.92 * array,
        1.055 * (array ** (1.0 / 2.4)) - 0.055,
    )


def smooth_srgb_linear(rgb: np.ndarray, sigma_px: float) -> np.ndarray:
    """在线性光空间做高斯平滑后再编码回 sRGB。

    当 sigma_px 为 0 时返回输入的副本。在线性光空间平滑可避免
    直接在 gamma 编码值上平均带来的暗部偏差。
    """
    array = validate_rgb(rgb)
    sigma = float(sigma_px)
    if sigma < 0:
        raise ValueError("sigma_px 不能小于 0")
    if sigma == 0.0:
        return array.copy()
    linear = srgb_to_linear(array)
    smoothed = gaussian_filter(linear, sigma=(sigma, sigma, 0.0), mode="reflect", truncate=4.0)
    return linear_to_srgb(smoothed)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB（[0,1] 浮点）→ CIELAB（D65，float64）。"""
    array = validate_rgb(rgb)
    return np.asarray(rgb2lab(array), dtype=np.float64)


def srgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """sRGB（[0,1] 浮点）→ HSV（H/S/V 均在 [0,1]）。"""
    array = validate_rgb(rgb)
    return np.asarray(rgb2hsv(array), dtype=np.float64)


def delta_e00(
    lab1: np.ndarray | tuple[float, float, float], lab2: np.ndarray | tuple[float, float, float]
) -> np.ndarray | float:
    """计算 CIEDE2000 色差，支持标量色与任意前导维度广播。

    两个输入最后一维都必须为 3。两个 1×3 色对返回 Python float，
    其余情况返回 numpy 数组。
    """
    first = np.asarray(lab1, dtype=np.float64)
    second = np.asarray(lab2, dtype=np.float64)
    if first.shape[-1:] != (3,) or second.shape[-1:] != (3,):
        raise ValueError("CIEDE2000 输入最后一维必须为 3（L*, a*, b*）")
    if not (np.all(np.isfinite(first)) and np.all(np.isfinite(second))):
        raise ValueError("CIEDE2000 输入包含非有限数值")

    if first.ndim == 1 and second.ndim == 1:
        return float(deltaE_ciede2000(first, second, channel_axis=-1))

    ndim = max(first.ndim, second.ndim)
    if first.ndim == 1:
        first = first.reshape((1,) * (ndim - 1) + (3,))
    if second.ndim == 1:
        second = second.reshape((1,) * (ndim - 1) + (3,))
    first, second = np.broadcast_arrays(first, second)
    return np.asarray(deltaE_ciede2000(first, second, channel_axis=-1), dtype=np.float64)
