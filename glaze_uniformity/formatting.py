"""面向人工阅读的数值格式。"""

from __future__ import annotations


def format_percent(value: float | None, *, digits: int = 2, empty: str = "—") -> str:
    """格式化比例值（0.05 → 5.00%）。

    对非零但很小的比例增加小数位，避免把实际存在的超限或伪影面积显示成 0.00%。
    """
    if value is None:
        return empty
    percent = float(value) * 100.0
    magnitude = abs(percent)
    if percent != 0.0 and magnitude < 0.0001:
        decimals = 6
    elif percent != 0.0 and magnitude < 0.01:
        decimals = 4
    else:
        decimals = digits
    return f"{percent:.{decimals}f}%"
