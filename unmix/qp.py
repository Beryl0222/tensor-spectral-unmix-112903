"""闭区间 + 总量约束的凸二次规划与 KKT 活动面。

求解的标准形::

    minimize 0.5 xᵀHx + fᵀx
    subject to  sum(x) = s,  lo <= x <= hi

``H`` 半正定（失效波段只会产生秩亏，不改变凸性）。实现原活动集法，显式
返回活动约束、拉格朗日乘子与 KKT 零空间——后者是判断“哪些伴随请求在
当前最优面上具有稳定一阶响应”的依据。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class InfeasibleError(RuntimeError):
    """约束集合为空（应在建模阶段被拦截）。"""


@dataclass
class QPResult:
    x: np.ndarray
    active_lo: np.ndarray  # bool，下界活动
    active_hi: np.ndarray  # bool，上界活动
    multiplier_lo: np.ndarray  # 对应 lo 的乘子（>=0 为最优性要求）
    multiplier_hi: np.ndarray  # 对应 hi 的乘子（>=0）
    equality_multiplier: float  # sum(x)=s 的乘子
    objective: float
    iterations: int
    weak: np.ndarray  # bool，活动但乘子接近 0（活动约束可能切换）
    scale: float  # 用于容差尺度的目标量级


def _scale_tol(H: np.ndarray, f: np.ndarray) -> float:
    return max(
        1e-12,
        float(np.max(np.abs(H))) * 1e-10,
        float(np.max(np.abs(f))) * 1e-10,
        1e-9,
    )


def feasible_start(lo: np.ndarray, hi: np.ndarray, total: float) -> np.ndarray:
    """在闭区间内构造满足总量的可行点（沿各分量余量按比例分配）。"""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if total < lo.sum() - 1e-12 or total > hi.sum() + 1e-12:
        raise InfeasibleError("总量无法由成分闭区间兑现")
    x = lo.copy()
    remaining = total - x.sum()
    room = hi - lo
    room_total = room.sum()
    if room_total <= 1e-15:
        return x
    x = x + room * (remaining / room_total)
    # 数值夹紧
    return np.minimum(hi, np.maximum(lo, x))


def solve_qp(
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
    *,
    max_iterations: int = 500,
) -> QPResult:
    """求解等式总量 + 闭区间约束 QP（活动集为主，枚举兜底）。

    正常情况下活动集法快速收敛；遇到退化零步长循环、活动集提前停在次优
    面时，乘子校验会失败并切换到 :func:`_enumerative_solve` 穷举活动面，
    保证返回全局最优解。
    """
    result = _active_set_core(H, f, lo, hi, total, max_iterations=max_iterations)
    tol = _scale_tol(np.atleast_2d(np.asarray(H, dtype=float)), np.asarray(f, dtype=float))
    if not _multipliers_satisfied(result, np.atleast_2d(np.asarray(H, dtype=float)), tol):
        result = _enumerative_solve(
            np.atleast_2d(np.asarray(H, dtype=float)),
            np.asarray(f, dtype=float),
            np.asarray(lo, dtype=float),
            np.asarray(hi, dtype=float),
            float(total),
        )
    return result


def _active_set_core(
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
    *,
    max_iterations: int = 500,
) -> QPResult:
    """原活动集法求解等式总量 + 闭区间约束 QP。

    标准原活动集流程（Nocedal-Wright 算法 16.3 的等式变体）：自由变量
    上解 KKT 等式子问题，按最近活动界定步长；加入零步长/停滞保护，避免
    退化约束导致的活动集循环。退化无法推进时停在当前最优面，由调用方
    :func:`solve_qp` 用枚举法兜底。
    """
    H = np.atleast_2d(np.asarray(H, dtype=float))
    f = np.asarray(f, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    n = f.size
    tol = _scale_tol(H, f)
    x = feasible_start(lo, hi, total)

    active_lo = np.abs(x - lo) <= 10.0 * tol
    active_hi = np.abs(x - hi) <= 10.0 * tol
    # 区间退化为点时两边都可能活动，上界优先（数值上互斥）
    active_lo &= ~active_hi

    # 反循环（退化活动集）：因零步长加入工作集的约束进入“粘住集合”。
    # 释放它只会立刻零步长重新加入、构成循环，而粘住期间其他约束仍可正常
    # 释放推进；一旦出现正步长（真实下降），历史粘住全部解除。若所有负乘子
    # 约束都已粘住，则当前面即最优面，退化界交给 _finalize 的 weak 报告。
    stuck: set[tuple[str, int]] = set()
    for iteration in range(max_iterations):
        free = ~(active_lo | active_hi)
        idx = np.flatnonzero(free)
        g = H @ x + f

        if idx.size == 0:
            p_free = np.zeros(0)
            nu = 0.0
        else:
            F = free
            A_F = np.ones((1, idx.size))
            K = np.block(
                [
                    [H[np.ix_(F, F)], -A_F.T],
                    [A_F, np.zeros((1, 1))],
                ]
            )
            rhs = np.concatenate([-g[F], [0.0]])
            sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
            p_free = sol[: idx.size]
            nu = float(sol[-1])

        p = np.zeros(n)
        p[idx] = p_free
        gnorm = max(1.0, float(np.linalg.norm(g)))
        pnorm = max(1.0, float(np.linalg.norm(p)))
        gtp = float(g @ p)
        # 自由子问题最优性容差按 g、p 两者尺度归一，避免小 tol 把数值零
        # 当成下降方向，进而走出零步长并污染活动集
        opt_tol = 1e-9 * gnorm * pnorm

        if gtp > -opt_tol:
            # 自由子问题已最优：检查活动界乘子，释放最负者
            mult_tol = 1e-9 * gnorm
            grad_lo = g + nu  # dL/dx 在等式约束下的活动界梯度
            grad_hi = -g - nu
            negative = [("lo", int(j)) for j in np.flatnonzero(
                active_lo & (grad_lo < -mult_tol)
            )] + [("hi", int(j)) for j in np.flatnonzero(
                active_hi & (grad_hi < -mult_tol)
            )]
            if not negative:
                break
            releasable = [item for item in negative if item not in stuck]
            if not releasable:
                # 负乘子全部来自零步长粘住约束：释放它们无可行下降，
                # 当前面即终止面；退化界在 _finalize 标记为 weak。
                break
            scores = [
                grad_lo[j] if which == "lo" else grad_hi[j]
                for which, j in releasable
            ]
            which, pick = releasable[int(np.argmin(scores))]
            if which == "lo":
                active_lo[pick] = False
            else:
                active_hi[pick] = False
            continue

        # 沿 p 走到最近的活动界，取最小可行步长
        alpha = 1.0
        for j in idx:
            if p[j] < -tol:
                bound = (lo[j] - x[j]) / p[j]
                if bound < alpha:
                    alpha = bound
            elif p[j] > tol:
                bound = (hi[j] - x[j]) / p[j]
                if bound < alpha:
                    alpha = bound
        alpha = min(1.0, max(0.0, alpha))
        x = x + alpha * p
        x = np.minimum(hi, np.maximum(lo, x))

        zero_step = alpha <= tol
        landed_lo = np.abs(x - lo) <= 10.0 * tol
        landed_hi = np.abs(x - hi) <= 10.0 * tol
        for j in np.flatnonzero(landed_hi):
            if not active_hi[j]:
                active_hi[j] = True
                active_lo[j] = False
                if zero_step:
                    stuck.add(("hi", int(j)))
        for j in np.flatnonzero(landed_lo & ~landed_hi):
            if not active_lo[j]:
                active_lo[j] = True
                active_hi[j] = False
                if zero_step:
                    stuck.add(("lo", int(j)))
        if not zero_step:
            stuck.clear()  # 真实下降：退化历史作废，粘住约束恢复正常
    else:
        raise RuntimeError(f"活动集法在 {max_iterations} 次迭代内未收敛")

    return _finalize(H, f, lo, hi, x, active_lo, active_hi, iteration, tol)


def _multipliers_satisfied(result: "QPResult", H: np.ndarray, tol: float) -> bool:
    """检查活动界乘子是否满足最优性符号（容许退化弱乘子的数值误差）。"""
    mult_tol = 1e-7 * result.scale
    if np.any(result.active_lo & (result.multiplier_lo < -mult_tol)):
        return False
    if np.any(result.active_hi & (result.multiplier_hi < -mult_tol)):
        return False
    return True


def _enumerative_solve(
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
) -> "QPResult":
    """穷举活动面求解，作为退化情形的全局最优兜底。

    每个成分有三种状态（下界/自由/上界），共 3^n 个候选面；逐面解等式
    约束 KKT，校验可行性与乘子符号，取目标最小的合格面。``n`` 为成分数
    （交换包规模 ≤ 9），成本可控。
    """
    n = f.size
    tol = _scale_tol(H, f)
    best: QPResult | None = None

    def handle_face(state: tuple[int, ...]) -> None:
        nonlocal best
        at_lo = np.array([s == 0 for s in state])
        at_hi = np.array([s == 2 for s in state])
        free = np.array([s == 1 for s in state])
        fixed = np.where(at_lo, lo, np.where(at_hi, hi, 0.0))
        remaining = total - float(fixed.sum())
        idx = np.flatnonzero(free)
        x = fixed.copy()
        if idx.size == 0:
            if abs(remaining) > 10.0 * tol:
                return
        else:
            H_ff = H[np.ix_(free, free)]
            rhs_g = -(H[free] @ fixed + f[free])
            ones = np.ones((1, idx.size))
            K = np.block([[H_ff, -ones.T], [ones, np.zeros((1, 1))]])
            rhs = np.concatenate([rhs_g, [remaining]])
            sol, *_ = np.linalg.lstsq(
                K, rhs, rcond=1e-10 * max(1.0, float(np.max(np.abs(H))))
            )
            x[idx] = sol[: idx.size]
        # 可行性校验（自由分量须严格在界内，活动分量已钉在界上）
        if np.any(x < lo - 10.0 * tol) or np.any(x > hi + 10.0 * tol):
            return
        candidate = _finalize(H, f, lo, hi, x, at_lo, at_hi, 0, tol)
        # 乘子符号校验；退化弱乘子从宽
        if not _multipliers_satisfied(candidate, H, tol):
            return
        if best is None or candidate.objective < best.objective - tol:
            best = candidate

    def recurse(state: list[int]) -> None:
        if len(state) == n:
            handle_face(tuple(state))
            return
        for s in (0, 1, 2):
            state.append(s)
            recurse(state)
            state.pop()

    recurse([])
    if best is None:
        # 极端数值兜底：返回最接近可行的活动集解（不应到达，建模已校验可行）
        best = solve_active_set_only(H, f, lo, hi, total)
    return best


def solve_active_set_only(
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    total: float,
) -> "QPResult":
    """不做枚举兜底的纯活动集解（供枚举内部异常与测试使用）。"""
    return _active_set_core(H, f, lo, hi, total)


def _finalize(
    H: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    x: np.ndarray,
    active_lo: np.ndarray,
    active_hi: np.ndarray,
    iterations: int,
    tol: float,
) -> QPResult:
    n = f.size
    g = H @ x + f
    free = ~(active_lo | active_hi)
    idx = np.flatnonzero(free)

    multiplier_lo = np.zeros(n)
    multiplier_hi = np.zeros(n)
    if idx.size:
        # 自由分量平稳条件 g_F + nu·1 = 0。退化（H_FF 在 1⊥ 上秩亏）时
        # 用最小二乘取最一致的等式乘子，避免均值被零空间分量带偏。
        nu = float(
            -np.linalg.lstsq(
                np.ones((idx.size, 1)), g[idx], rcond=None
            )[0].item()
        )
    else:
        nu = 0.0

    if np.any(active_lo):
        # 下界约束 x>=lo，乘子 mu_lo>=0，平稳条件 g_i + nu - mu_lo = 0
        multiplier_lo[active_lo] = g[active_lo] + nu
    if np.any(active_hi):
        # 上界约束 x<=hi，乘子 mu_hi>=0，平稳条件 g_i + nu + mu_hi = 0
        multiplier_hi[active_hi] = -(g[active_hi] + nu)

    scale = max(
        1e-12,
        float(np.max(np.abs(H))),
        float(np.max(np.abs(f))),
        float(np.max(np.abs(g))),
    )
    # 退化界乘子在零附近可能带微小错误符号；弱活动判定从宽，把这些界交给
    # 灵敏度分析的 weak_directions 显式报告，而不是假装它们是强活动约束。
    weak_tol = 1e-6 * scale
    weak = (active_lo & (np.abs(multiplier_lo) <= weak_tol)) | (
        active_hi & (np.abs(multiplier_hi) <= weak_tol)
    )

    objective = float(0.5 * x @ H @ x + f @ x)
    return QPResult(
        x=x,
        active_lo=active_lo,
        active_hi=active_hi,
        multiplier_lo=multiplier_lo,
        multiplier_hi=multiplier_hi,
        equality_multiplier=nu,
        objective=objective,
        iterations=iterations,
        weak=weak,
        scale=scale,
    )


@dataclass
class FaceSensitivity:
    """当前最优活动面上的一阶灵敏度信息。

    ``nullspace`` 与 ``weak_directions`` 的列均嵌入完整配比维（活动分量
    处为 0），因此可直接与完整维请求泛函 ``c`` 做内积。
    """

    free: np.ndarray  # bool 自由分量
    nullspace: np.ndarray  # KKT 零空间（完整 n 维，列为方向）
    rank: int
    singular_values: np.ndarray
    weak: np.ndarray
    weak_directions: np.ndarray  # 弱活动约束释放方向（完整 n 维）
    rcond: float

    def response_span(
        self, c: np.ndarray, *, tol: float | None = None
    ) -> tuple[float, bool]:
        """请求泛函 ``cᵀδx`` 在最优面上的取值范围量级。

        返回 ``(span, unique)``：``span`` 是零空间/弱活动方向上 ``|cᵀd|``
        的最大值；``unique=True`` 表示该请求在适用最优面上一阶响应唯一。
        """
        c = np.asarray(c, dtype=float)
        threshold = (
            tol
            if tol is not None
            else max(self.rcond, 1e-9)
            * max(1.0, float(np.max(np.abs(c))) if c.size else 1.0)
        )
        null_span = 0.0
        if self.nullspace.size and self.nullspace.shape[1]:
            null_span = float(np.max(np.abs(c @ self.nullspace)))
        weak_span = 0.0
        if self.weak_directions.size and self.weak_directions.shape[1]:
            # 弱活动约束切换造成的额外非唯一性
            weak_span = float(np.max(np.abs(c @ self.weak_directions)))
        span = max(null_span, weak_span)
        unique = span <= threshold
        return span, unique, null_span, weak_span


def face_sensitivity(result: QPResult, H: np.ndarray) -> FaceSensitivity:
    """构造当前解处活动面的 KKT 矩阵并分解其零空间。

    只在自由分量上组装（等式 ``sum(x)=s`` 的行为全 1）。活动界分量在
    当前面上被钉住；弱活动分量另外给出“释放方向”，用于辨认活动约束
    切换导致的导数不唯一。
    """
    n = result.x.size
    free = ~(result.active_lo | result.active_hi)
    idx = np.flatnonzero(free)
    rcond = 1e-10 * max(1.0, float(np.max(np.abs(H))))

    if idx.size == 0:
        nullspace = np.zeros((n, 0))
        sv = np.zeros(0)
        rank = 0
    else:
        F = free
        A_F = np.ones((1, idx.size))
        K = np.block(
            [
                [H[np.ix_(F, F)], -A_F.T],
                [A_F, np.zeros((1, 1))],
            ]
        )
        u, sv, vt = np.linalg.svd(K)
        cutoff = rcond * (sv[0] if sv.size else 0.0)
        rank = int(np.count_nonzero(sv > cutoff))
        # K 的列序为 [自由变量(n_free), 等式乘子(1)]；零空间向量的最后
        # 一个分量对应乘子，配比方向只取前 n_free 个分量（天然满足 1ᵀd=0）
        null_rows = vt[rank:][:, : idx.size]
        nullity = K.shape[0] - rank
        nullspace = np.zeros((n, nullity))
        if nullity:
            nullspace[idx, :] = null_rows.T

    # 弱活动方向：释放一个弱活动界，需要从固定分量借量以保持总量
    weak_idx = np.flatnonzero(result.weak)
    weak_dirs = np.zeros((n, weak_idx.size))
    for k, j in enumerate(weak_idx):
        direction = np.zeros(n)
        direction[j] = 1.0
        if idx.size:
            direction[idx] = -1.0 / idx.size  # 平摊到自由分量维持 sum=0
        weak_dirs[:, k] = direction

    return FaceSensitivity(
        free=free,
        nullspace=nullspace,
        rank=rank,
        singular_values=sv if idx.size else np.zeros(0),
        weak=result.weak,
        weak_directions=weak_dirs,
        rcond=max(rcond, 1e-9),
    )


def solve_face_system(
    result: QPResult,
    H: np.ndarray,
    rhs_free: np.ndarray,
    rhs_equality: float,
    *,
    rcond: float | None = None,
) -> np.ndarray:
    """在当前活动面上解 KKT 系统，返回自由分量上的灵敏度解。

    矩阵奇异（存在配比多解）时用与 :func:`face_sensitivity` 相同的 rcond
    截断求最小范数解，保证灵敏度分解与零空间判定自洽。调用方需先用
    :func:`face_sensitivity` 确认请求可领取（``c`` 与零空间正交）。
    """
    free = ~(result.active_lo | result.active_hi)
    idx = np.flatnonzero(free)
    if idx.size == 0:
        return np.zeros(0)
    F = free
    A_F = np.ones((1, idx.size))
    K = np.block(
        [
            [H[np.ix_(F, F)], -A_F.T],
            [A_F, np.zeros((1, 1))],
        ]
    )
    if rcond is None:
        rcond = 1e-10 * max(1.0, float(np.max(np.abs(H))))
    rhs = np.concatenate([np.asarray(rhs_free, dtype=float), [rhs_equality]])
    sol, *_ = np.linalg.lstsq(K, rhs, rcond=rcond)
    return sol[: idx.size]
