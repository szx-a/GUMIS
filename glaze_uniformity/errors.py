"""项目异常类型。"""

from __future__ import annotations


class GlazeUniformityError(Exception):
    """项目内所有可预期错误的公共基类。"""


class MeasurementError(GlazeUniformityError):
    """测量流程无法继续时抛出。"""


class RoiExtractionError(MeasurementError):
    """ROI 提取失败时抛出。"""


class ReferenceCompatibilityError(MeasurementError):
    """标准样参考与当前配置不兼容时抛出。"""


class ImageLoadError(GlazeUniformityError):
    """图像读取或色彩转换失败时抛出。"""
