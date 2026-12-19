"""把结果对象转换为可写入 JSON 的纯 Python 对象。"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def to_builtin(value: Any) -> Any:
    """递归转换 dataclass、ndarray 与 numpy 标量。

    不转换未知类型，避免在序列化时静默丢失信息。
    """
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: to_builtin(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return to_builtin(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"无法序列化类型：{type(value).__name__}")
