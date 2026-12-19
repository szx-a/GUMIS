"""相机采集接口（首版预留）。

后续接入大恒相机（Galaxy SDK / gxipy）时实现本接口即可，
核心测量算法不需要改动。采集端必须固定曝光、增益和白平衡并记录参数。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class CameraError(RuntimeError):
    """相机采集相关错误。"""


class CameraUnavailableError(CameraError):
    """相机尚未接入或不可用时抛出。"""


@dataclass(frozen=True)
class CameraFrame:
    """一帧相机图像。

    rgb 约定为 sRGB 浮点 RGB，范围 [0,1]，与本地图片读取层的输出一致。
    acquisition 用于保存曝光、增益、白平衡等采集参数。
    """

    rgb: np.ndarray
    acquisition: dict[str, Any]
    captured_at: str


class CameraSource(ABC):
    """相机源抽象接口。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """界面显示名称。"""

    @abstractmethod
    def open(self) -> None:
        """打开相机并锁定采集参数。"""

    @abstractmethod
    def close(self) -> None:
        """关闭相机。"""

    @abstractmethod
    def is_open(self) -> bool:
        """相机是否已打开。"""

    @abstractmethod
    def grab(self) -> CameraFrame:
        """采集一帧图像。"""

    def get_parameters(self) -> dict[str, Any]:
        """返回当前采集参数，供界面显示与结果归档。"""
        return {}

    def set_parameters(self, **parameters: Any) -> None:
        """设置采集参数；具体相机实现负责校验与锁定。"""
        raise CameraError("该相机源不支持设置参数")


class DahengCameraSource(CameraSource):
    """大恒相机采集适配器占位实现。

    目标机型：MER2-231-41U3C 或 160 万像素工业相机（具体型号待确认）。
    接入时使用 Galaxy SDK / gxipy，并遵守以下要求：
    - 关闭自动曝光、自动增益、自动白平衡；
    - 固定曝光时间、增益、白平衡与图像格式；
    - 每帧记录采集参数和采集时间。
    """

    def __init__(self, serial_number: str | None = None, model: str = "MER2-231-41U3C") -> None:
        self.serial_number = serial_number
        self.model = model

    @property
    def name(self) -> str:
        return "大恒相机（未接入）"

    def open(self) -> None:
        raise CameraUnavailableError(
            "大恒相机采集接口已预留，将在后续阶段接入 Galaxy SDK / gxipy"
        )

    def close(self) -> None:
        return None

    def is_open(self) -> bool:
        return False

    def grab(self) -> CameraFrame:
        raise CameraUnavailableError(
            "大恒相机采集接口已预留，将在后续阶段接入 Galaxy SDK / gxipy"
        )
