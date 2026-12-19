"""按面积占比将 ΔE00 分布映射为优秀 / 合格 / 不合格。"""

from __future__ import annotations

from dataclasses import dataclass
import math

from ..config import ThresholdsConfig

_EPSILON = 1e-12


@dataclass(frozen=True)
class GradeDecision:
    """分级结论。优秀同时视为合格。"""

    label: str
    is_excellent: bool
    is_qualified: bool
    reasons: tuple[str, ...]


def _check_share(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} 必须在 [0, 1] 内")
    return number


def classify_grade(
    share_le_excellent: float,
    share_le_acceptable: float,
    share_gt_acceptable: float,
    thresholds: ThresholdsConfig,
) -> GradeDecision:
    """默认规则：

    优秀：ΔE00≤0.8 的面积占比 ≥ 95%，且不存在 ΔE00>1.5 的区域；
    合格：未达到优秀，但 ΔE00≤1.5 的面积占比 ≥ 95%；
    不合格：ΔE00≤1.5 的面积占比 < 95%。

    95% 由 tolerance_ratio=0.05 推导，阈值均来自配置。
    """
    thresholds.validate()
    share_exc = _check_share(share_le_excellent, "share_le_excellent")
    share_acc = _check_share(share_le_acceptable, "share_le_acceptable")
    share_gt = _check_share(share_gt_acceptable, "share_gt_acceptable")
    if share_exc > share_acc + 1e-9:
        raise ValueError("share_le_excellent 不能大于 share_le_acceptable")
    if abs(share_acc + share_gt - 1.0) > 1e-9:
        raise ValueError("share_le_acceptable 与 share_gt_acceptable 之和必须为 1")

    required = 1.0 - thresholds.tolerance_ratio
    required_pct = f"{required * 100:.2f}%"
    pct_exc = f"{share_exc * 100:.2f}%"
    pct_acc = f"{share_acc * 100:.2f}%"
    pct_gt = f"{share_gt * 100:.2f}%"

    is_excellent = share_exc + _EPSILON >= required and share_gt <= _EPSILON
    is_qualified = is_excellent or share_acc + _EPSILON >= required

    facts = (
        f"ΔE00≤{thresholds.excellent_de:g} 面积占比 {pct_exc}（优秀要求 ≥{required_pct}），"
        f"ΔE00≤{thresholds.acceptable_de:g} 面积占比 {pct_acc}（合格要求 ≥{required_pct}），"
        f"ΔE00>{thresholds.acceptable_de:g} 面积占比 {pct_gt}（优秀要求为 0）。"
    )

    if is_excellent:
        label = "优秀"
        conclusion = "满足优秀条件。"
    elif is_qualified:
        label = "合格"
        deficits: list[str] = []
        if share_exc + _EPSILON < required:
            deficits.append(f"ΔE00≤{thresholds.excellent_de:g} 的面积占比不足 {required_pct}")
        if share_gt > _EPSILON:
            deficits.append(f"存在 ΔE00>{thresholds.acceptable_de:g} 的区域")
        deficit_text = "；".join(deficits) if deficits else "未同时满足优秀条件"
        conclusion = f"未达到优秀（{deficit_text}），满足合格条件。"
    else:
        label = "不合格"
        conclusion = f"不合格：ΔE00≤{thresholds.acceptable_de:g} 的面积占比未达到 {required_pct}。"

    return GradeDecision(
        label=label,
        is_excellent=is_excellent,
        is_qualified=is_qualified,
        reasons=(conclusion, facts),
    )
