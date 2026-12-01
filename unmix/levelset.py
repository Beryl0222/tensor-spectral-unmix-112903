"""最优误差附近的证据允许集（allowance set）。

允许集定义为::

    S = { x : 约束内, 0.5 rᵀWr <= L* + fit_allowance }

拟合报告的配比区间是 ``S`` 上各成分的逐维极值；发布用的预测范围是同一
候选集在指定波段上的预测极值。允许集是凸集，逐极值为凸 QCQP，这里用
标量参数 ``tau`` 的二分法求解：

    minimize_x  cᵀx + tau * (0.5 xᵀHx + fᵀx)

随 ``tau`` 增大最优损失单调下降，二分找到损失恰为 ``L* + allowance``
的参数，再读回当时的最优解。``tau=0`` 已达标时（线性目标本身落在允许
集内）直接采用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qp import QPResult, solve_qp


@dataclass
class LevelExtreme:
    x: np.ndarray
    loss: float
    tau: float
    on_boundary: bool


def _level_solve(
    tau: float,
    c: np.ndarray,
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
) -> QPResult:
    return solve_qp(tau * H, c + tau * f, lo, hi, total)


def level_extreme(
    sign: int,
    c: np.ndarray,
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
    best_loss: float,
    allowance: float,
    *,
    max_iterations: int = 60,
    tau_max: float = 1e8,
) -> LevelExtreme:
    """求允许集上 ``sign * cᵀx`` 的最小值（``sign=+1`` 取 cᵀx 最小）。

    秩亏 ``H``（消光波段所致）下 ``tau→∞`` 也可能无法把损失压到目标，
    因此先解纯二次极限问题；若极限损失仍高于目标，允许集在该方向上退化，
    直接交付最优解而不是让 ``tau`` 倍增到数值溢出。
    """
    c = np.asarray(c, dtype=float)
    target = best_loss + allowance
    scale = max(1.0, abs(best_loss), float(np.max(np.abs(H))))
    loss_tol = 1e-10 * scale + 1e-14

    tau_zero = _level_solve(0.0, sign * c, H, f, lo, hi, total)
    if tau_zero.objective <= target + loss_tol:
        return LevelExtreme(tau_zero.x, tau_zero.objective, 0.0, False)

    # tau→∞ 的极限：线性项可忽略，退化为纯二次可行最小化
    limit = solve_qp(H, np.zeros_like(f), lo, hi, total)
    if limit.objective > target + loss_tol:
        # 允许集在可行域内退化为最优点（证据不足以沿该方向移动）
        best = solve_qp(H, f, lo, hi, total)
        return LevelExtreme(best.x, best.objective, float("inf"), True)

    # 找 tau 的上界：损失随 tau 增大而下降
    tau_hi = 1.0
    for _ in range(max_iterations):
        if tau_hi > tau_max:
            break
        res = _level_solve(tau_hi, sign * c, H, f, lo, hi, total)
        if res.objective <= target + loss_tol:
            break
        tau_hi *= 2.0
    else:
        best = solve_qp(H, f, lo, hi, total)
        return LevelExtreme(best.x, best.objective, float("nan"), True)
    if tau_hi > tau_max:
        # 数值保护：tau 过大时改用极限解（其损失已验证不超过目标）
        return LevelExtreme(limit.x, limit.objective, float("inf"), True)

    tau_lo = 0.0
    for _ in range(max_iterations):
        tau_mid = 0.5 * (tau_lo + tau_hi)
        res = _level_solve(tau_mid, sign * c, H, f, lo, hi, total)
        if res.objective > target + loss_tol:
            tau_lo = tau_mid
        else:
            tau_hi = tau_mid
        if tau_hi - tau_lo <= 1e-9 * max(1.0, tau_hi):
            break

    # 用区间上界（保证损失不超目标）的解交付
    res = _level_solve(tau_hi, sign * c, H, f, lo, hi, total)
    if res.objective > target + loss_tol:
        # 数值兜底：回到最优解，避免把超证据的候选发布出去
        best = solve_qp(H, f, lo, hi, total)
        return LevelExtreme(best.x, best.objective, float("nan"), True)
    return LevelExtreme(res.x, res.objective, tau_hi, True)


@dataclass
class ComponentInterval:
    component: str
    lower: float
    upper: float
    width: float
    distinguishable: bool


def component_intervals(
    specs: list[str],
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
    best_loss: float,
    allowance: float,
    component_tol: float,
    best_x: np.ndarray | None = None,
) -> list[ComponentInterval]:
    """允许集上逐成分的闭区间与可区分判定（宽度 <= component_tol）。

    ``best_x`` 给定后用于数值兜底：最优解必属于允许集，因此区间必然覆盖它。
    """
    n = len(specs)
    out: list[ComponentInterval] = []
    for j, name in enumerate(specs):
        c = np.zeros(n)
        c[j] = 1.0
        lower = level_extreme(+1, c, H, f, lo, hi, total, best_loss, allowance).x[j]
        upper = level_extreme(-1, c, H, f, lo, hi, total, best_loss, allowance).x[j]
        if best_x is not None:
            lower = min(lower, float(best_x[j]))
            upper = max(upper, float(best_x[j]))
        lower = float(min(lower, hi[j]))
        upper = float(max(upper, lo[j]))
        width = upper - lower
        out.append(
            ComponentInterval(
                component=name,
                lower=lower,
                upper=upper,
                width=width,
                distinguishable=width <= component_tol + 1e-12,
            )
        )
    return out


def prediction_extreme(
    vector: np.ndarray,
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
    best_loss: float,
    allowance: float,
    best_x: np.ndarray | None = None,
) -> tuple[float, float]:
    """允许集上线性预测 ``vectorᵀx`` 的 (下界, 上界)。"""
    low = level_extreme(
        +1, vector, H, f, lo, hi, total, best_loss, allowance
    )
    high = level_extreme(
        -1, vector, H, f, lo, hi, total, best_loss, allowance
    )
    lower, upper = float(low.x @ vector), float(high.x @ vector)
    if best_x is not None:
        center = float(vector @ best_x)
        lower = min(lower, center)
        upper = max(upper, center)
    return lower, upper
