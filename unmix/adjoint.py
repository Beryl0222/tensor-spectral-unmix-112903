"""训练侧伴随（adjoint）请求。

导数定义为当前局部最优解对所请求配比或重建的伴随（交换格式）：

* ``wrt=observations`` —— 扰动观测值，输出逐（观测 × 波段）伴随；
* ``wrt=basis``       —— 扰动底谱系数，输出逐（波段 × 成分）伴随；
* 照明、身份和成分约束在微分时固定；
* 消光或零权波段的观测扰动不改变拟合，伴随恒为 0。

可领取条件：请求在**适用最优面**上具有相同的稳定一阶响应。具体地，在
当前活动面的 KKT 零空间方向与弱活动约束释放方向上，请求泛函 ``cᵀδx``
必须不变化；否则返回 ``claimable=False`` 并说明原因。这样可以辨认“部分
成分已不可分辨，但组合重建仍有稳定一阶响应”的情况——配比请求被拒，
而同一重建请求仍可领取。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fit import FitResult, normal_matrices
from .model import FitCase, Record
from .qp import face_sensitivity, solve_face_system


@dataclass
class AdjointResponse:
    request_id: str
    fit_id: str
    group: str
    claimable: bool
    reasons: list[str]
    nullspace_span: float
    weak_span: float
    wrt: list[str] = field(default_factory=list)
    # wrt=observations: {record_id: np.ndarray(n_bands,)}
    observations: dict[str, np.ndarray] = field(default_factory=dict)
    # wrt=basis: np.ndarray(n_bands, n_components)
    basis: np.ndarray | None = None
    kind: str = ""
    target: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "request_id": self.request_id,
            "fit": self.fit_id,
            "group": self.group,
            "kind": self.kind,
            "target": self.target,
            "wrt": self.wrt,
            "claimable": self.claimable,
            "reasons": self.reasons,
            "nullspace_span": self.nullspace_span,
            "weak_span": self.weak_span,
        }
        if self.observations:
            out["observations"] = {
                rid: np.asarray(v, dtype=float).tolist()
                for rid, v in self.observations.items()
            }
        if self.basis is not None:
            out["basis"] = np.asarray(self.basis, dtype=float).tolist()
        return out


def _request_coefficient(
    request: dict[str, object],
    case: FitCase,
    group_records: list[Record],
) -> tuple[np.ndarray, str, list[str]]:
    """构造请求在完整配比空间上的线性泛函 c（cᵀx）。"""
    n = case.n_components
    c = np.zeros(n)
    if "components" in request:
        names = list(request["components"])  # type: ignore[arg-type]
        for name in names:
            if name not in case.specs:
                raise KeyError(f"未知成分 {name}")
            c[case.specs.index(name)] += 1.0
        return c, "components", names

    predictions = list(request["predictions"])  # type: ignore[arg-type]
    described: list[str] = []
    for entry in predictions:
        record_id, band, upstream = entry
        rec = case.record(record_id)  # type: ignore[arg-type]
        if rec.group != request["group"]:
            raise ValueError(
                f"请求 {request['id']} 引用了其他组的观测 {record_id}"
            )
        i = case.band_ids.index(band)  # type: ignore[arg-type]
        upstream = float(upstream)
        c += upstream * rec.scale[i] * case.basis[i, :]
        described.append(f"{record_id}/{band}*{upstream:g}")
    return c, "predictions", described


def _blocks(case: FitCase, group: str) -> list[tuple[Record, np.ndarray, np.ndarray]]:
    """逐观测返回 (record, A, W_diag)，只在有效波段上行。"""
    out = []
    for rec in case.group_records(group):
        live = rec.effective
        A = np.zeros((case.n_bands, case.n_components))
        A[live] = rec.scale[live, None] * case.basis[live, :]
        W = np.where(live, rec.weights, 0.0)
        out.append((rec, A, W))
    return out


def _delta_x(
    dH: np.ndarray,
    df: np.ndarray,
    result: FitResult,
    case: FitCase,
    group: str,
    H: np.ndarray,
) -> np.ndarray:
    """在当前活动面上解 KKT 灵敏度方程，返回完整维 δx（活动界处为 0）。"""
    qp = result.group(group).qp
    free = ~(qp.active_lo | qp.active_hi)
    delta = np.zeros(case.n_components)
    if not np.any(free):
        return delta
    rhs_free = -(dH @ qp.x + df)[free]
    delta_free = solve_face_system(qp, H, rhs_free, 0.0)
    delta[free] = delta_free
    return delta


def adjoint_request(
    request: dict[str, object],
    case: FitCase,
    result: FitResult,
) -> AdjointResponse:
    """处理单个导数请求，给出伴随或不可领取说明。"""
    group = str(request["group"])
    if group not in result.groups:
        raise KeyError(f"拟合 {case.fit_id} 不包含组 {group}")
    H, f, _ = normal_matrices(case, group)
    qp = result.group(group).qp
    x = qp.x
    sensitivity = face_sensitivity(qp, H)
    free = sensitivity.free
    idx = np.flatnonzero(free)

    c, kind, target = _request_coefficient(
        request, case, case.group_records(group)
    )

    null_span, null_unique, _, weak_span = sensitivity.response_span(c)
    unique = null_unique

    reasons: list[str] = []
    if not unique:
        if null_span > 0.0:
            reasons.append(
                "nonunique-on-optimal-face:nullspace-of-active-KKT"
            )
        if weak_span > 0.0:
            reasons.append(
                "nonunique-on-optimal-face:weak-active-constraint-switch"
            )

    wrt = list(request["wrt"])  # type: ignore[arg-type]
    response = AdjointResponse(
        request_id=str(request["id"]),
        fit_id=case.fit_id,
        group=group,
        claimable=unique,
        reasons=reasons,
        nullspace_span=float(null_span),
        weak_span=float(weak_span),
        wrt=wrt,
        kind=kind,
        target=target,
    )
    if not unique:
        # 不领取：不产生训练方向，避免把无法区分的成分推向端点
        return response

    blocks = _blocks(case, group)

    if "observations" in wrt:
        obs_adj: dict[str, np.ndarray] = {}
        for rec, A, W in blocks:
            # dy 只通过 f = -Σ AᵀWy 进入：df = -AᵀW dy
            df_unit = -(A * W[:, None]).T  # 每列对应一个波段的单位 dy
            adj = np.zeros(case.n_bands)
            for i in range(case.n_bands):
                if not rec.effective[i]:
                    continue  # 消光/零权波段扰动不改变拟合
                delta = _delta_x(
                    np.zeros_like(H), df_unit[:, i], result, case, group, H
                )
                adj[i] = float(c @ delta)
            obs_adj[rec.id] = adj
        response.observations = obs_adj

    if "basis" in wrt:
        basis_adj = np.zeros((case.n_bands, case.n_components))
        # 直接项：重建请求 q = up * s_i * B_i·x 对 B[i,k] 的显式偏导
        # up * s_i * x_k（与最优解如何移动无关）
        if kind == "predictions":
            for entry in request["predictions"]:
                record_id, band, upstream = entry
                rec_direct = case.record(record_id)  # type: ignore[arg-type]
                i = case.band_ids.index(band)  # type: ignore[arg-type]
                basis_adj[i, :] += (
                    float(upstream) * rec_direct.scale[i] * x
                )
        # 间接项：B 改变设计矩阵 A=sB，经正规方程推动最优解，再由 cᵀδx 汇总
        # 记录每个 (record, band) 的局部量，按波段聚合伴随
        for rec, A, W in blocks:
            for i in range(case.n_bands):
                if not rec.effective[i]:
                    continue
                s_i = rec.scale[i]
                w_i = rec.weights[i]
                for k in range(case.n_components):
                    # dB[i,k] 同时进入 A[i,k]=s*B[i,k]
                    dA = np.zeros_like(A)
                    dA[i, k] = s_i
                    dH = dA.T @ (W[:, None] * A) + A.T @ (W[:, None] * dA)
                    df = -(dA.T @ (W * rec.values))
                    delta = _delta_x(dH, df, result, case, group, H)
                    basis_adj[i, k] += float(c @ delta)
        response.basis = basis_adj

    return response
