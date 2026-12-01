"""同一批次观测的联合拟合（分块 CPU 算子）。

目标（交换格式）::

    L_g(x) = Σ_观测r Σ_有效波段i 0.5 * w_ri * (y_ri - s_ri * B_i·x)²

其中 ``s = atten * 照明倍数``。各观测只在自己的有效波段上贡献；消光或
零权波段自然被掩码剔除。正规方程

    H = Σ AᵀWA,  f = -Σ AᵀWy

通过 :mod:`unmix.archive` 按“记录 × 波段块”流式累加，活动单元数受
:class:`unmix.workspace.Workspace` 约束，整批观测与波段系数从不同时驻留。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .archive import BaseArchive, MemoryArchive
from .levelset import ComponentInterval, component_intervals
from .model import FitCase
from .qp import QPResult, face_sensitivity, solve_qp
from .workspace import BlockPlan, Workspace, plan_blocks


@dataclass
class GroupFit:
    group: str
    x: np.ndarray
    loss: float
    qp: QPResult
    intervals: list[ComponentInterval]
    n_effective_bands: int
    identifiable: list[str]
    unidentifiable: list[str]

    def interval(self, component: str) -> ComponentInterval:
        for item in self.intervals:
            if item.component == component:
                return item
        raise KeyError(component)


@dataclass
class FitResult:
    fit_id: str
    light_id: str
    groups: dict[str, GroupFit]
    block_plan: BlockPlan
    workspace_peak: int
    workspace_cells: int
    effective_bands: dict[str, int]
    dead_records: list[str]
    provenance: dict[str, object] = field(default_factory=dict)

    def group(self, name: str) -> GroupFit:
        return self.groups[name]


def _accumulate_group(
    case: FitCase,
    group: str,
    archive: BaseArchive,
    plan: BlockPlan,
    ws: Workspace,
) -> tuple[np.ndarray, np.ndarray, int]:
    n = case.n_components
    with ws.keep(f"H:{group}", n * n):
        H = np.zeros((n, n))
        with ws.keep(f"f:{group}", n):
            f = np.zeros(n)
            n_effective = 0
            for rec in case.group_records(group):
                for block in archive.iter_record_blocks(
                    rec, plan.block_bands, ws
                ):
                    live = block.effective
                    if not np.any(live):
                        continue
                    A = block.basis[live] * block.scale[live, None]
                    w = block.weights[live]
                    y = block.values[live]
                    n_effective += int(live.sum())
                    # 工作向量按块登记（与分块计划的保守估算一致）
                    with ws.temp("weighted-design", A.size):
                        WA = A * w[:, None]
                        H += A.T @ WA
                        f -= WA.T @ y
    return H, f, n_effective


def fit_case(
    case: FitCase,
    *,
    archive: BaseArchive | None = None,
    workspace: Workspace | None = None,
) -> FitResult:
    """执行一次拟合请求：逐组分块累加、求解、给证据区间。"""
    records = case.records
    plan = plan_blocks(
        case.n_bands,
        len(records),
        case.n_components,
        case.workspace_cells,
    )
    archive = archive or MemoryArchive(case.basis, records)
    ws = workspace or Workspace(case.workspace_cells)

    group_fits: dict[str, GroupFit] = {}
    effective_counts: dict[str, int] = {}
    dead: list[str] = []

    with ws:
        for group in case.groups:
            H, f, n_effective = _accumulate_group(
                case, group, archive, plan, ws
            )
            lo, hi, total = case.mins[group], case.maxs[group], case.sums[group]
            qp = solve_qp(H, f, lo, hi, total)
            loss = float(
                0.5 * qp.x @ H @ qp.x + f @ qp.x
                + 0.5 * sum(
                    float(rec.weights[rec.effective] @ rec.values[rec.effective] ** 2)
                    for rec in case.group_records(group)
                )
            )
            intervals = component_intervals(
                case.specs,
                H,
                f,
                lo,
                hi,
                total,
                best_loss=loss,
                allowance=case.fit_allowance,
                component_tol=case.component_tol,
                best_x=qp.x,
            )
            identifiable = [iv.component for iv in intervals if iv.distinguishable]
            unidentifiable = [
                iv.component for iv in intervals if not iv.distinguishable
            ]
            group_fits[group] = GroupFit(
                group=group,
                x=qp.x,
                loss=loss,
                qp=qp,
                intervals=intervals,
                n_effective_bands=n_effective,
                identifiable=identifiable,
                unidentifiable=unidentifiable,
            )
            effective_counts[group] = n_effective
        peak = ws.peak

        # 没有任何有效波段的观测：既无拟合证据，也无部署资格
        for rec in records:
            if not np.any(rec.effective):
                dead.append(rec.id)

    provenance = {
        "basis_digest": case.basis_digest,
        "light_digest": case.light_digest,
        "range_digest": case.range_digest,
        "record_digest": case.record_digest,
        "fit_id": case.fit_id,
        "light_id": case.light_id,
    }
    return FitResult(
        fit_id=case.fit_id,
        light_id=case.light_id,
        groups=group_fits,
        block_plan=plan,
        workspace_peak=peak,
        workspace_cells=case.workspace_cells,
        effective_bands=effective_counts,
        dead_records=dead,
        provenance=provenance,
    )


def normal_matrices(
    case: FitCase,
    group: str,
    archive: BaseArchive | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """导出某组的 (H, f, 常数项)，供伴随/复测复用，不占工作区账本。

    常数项 ``c = 0.5 Σ w y²``，满足 ``L(x) = 0.5 xᵀHx + fᵀx + c``。
    """
    plan = plan_blocks(
        case.n_bands, len(case.records), case.n_components, case.workspace_cells
    )
    archive = archive or MemoryArchive(case.basis, case.records)
    with Workspace(case.workspace_cells) as ws:
        H, f, _ = _accumulate_group(case, group, archive, plan, ws)
    const = 0.5 * sum(
        float(rec.weights[rec.effective] @ rec.values[rec.effective] ** 2)
        for rec in case.group_records(group)
    )
    return H, f, const


def sensitivity(result: FitResult, case: FitCase, group: str):
    """某组最优解处的 KKT 活动面灵敏度。"""
    H, _, _ = normal_matrices(case, group)
    return face_sensitivity(result.groups[group].qp, H)
