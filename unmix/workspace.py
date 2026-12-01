"""工作区（workspace cell）预算与分块计划。

交换包给出 ``workspace_cells``：同一时刻驻留的活动数值（不包括索引）不得
超过该上限。输出结果不计入预算；预算只约束数据处理路径上的驻留数组。

分块算子按“记录 × 波段块”扫描：正规方程累加器 ``H``、``f`` 持久驻留，
每块只申请当前波段块上的小切片；归档可再把观测/底谱切块落盘。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class WorkspaceExceeded(RuntimeError):
    """活动数值单元数超过工作区上限。"""


@dataclass
class Allocation:
    name: str
    cells: int
    persistent: bool


class Workspace:
    """记录活动数组单元数的预算账本。

    用法::

        with Workspace(cells=160) as ws:
            with ws.keep("H", n * n):   # 持久驻留
                H = np.zeros((n, n))
            with ws.temp("block", block_bands * n):
                ...  # 退出 with 自动释放

    任何时刻 ``used`` 超过预算即抛 :class:`WorkspaceExceeded`，保证整批
    观测/波段系数从不同时驻留。
    """

    def __init__(self, cells: int):
        if cells <= 0:
            raise ValueError("工作区单元数必须为正")
        self.cells = int(cells)
        self._active: list[Allocation] = []
        self.peak = 0

    @property
    def used(self) -> int:
        return sum(item.cells for item in self._active)

    def _check(self) -> None:
        self.peak = max(self.peak, self.used)
        if self.used > self.cells:
            active = ", ".join(
                f"{item.name}={item.cells}" for item in self._active
            )
            raise WorkspaceExceeded(
                f"活动单元 {self.used} 超过工作区 {self.cells}（{active}）"
            )

    def keep(self, name: str, cells: int) -> "_AllocationGuard":
        return _AllocationGuard(self, Allocation(name, int(cells), True))

    def temp(self, name: str, cells: int) -> "_AllocationGuard":
        return _AllocationGuard(self, Allocation(name, int(cells), False))

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc: object) -> None:
        if self._active:
            raise WorkspaceExceeded(
                "工作区退出时仍有未释放的分配："
                + ", ".join(item.name for item in self._active)
            )


class _AllocationGuard:
    def __init__(self, ws: Workspace, allocation: Allocation):
        self._ws = ws
        self._allocation = allocation

    def __enter__(self) -> Allocation:
        self._ws._active.append(self._allocation)
        self._ws._check()
        return self._allocation

    def __exit__(self, *exc: object) -> None:
        self._ws._active.remove(self._allocation)


@dataclass
class BlockPlan:
    """一次拟合的数据处理分块计划。"""

    block_bands: int
    persistent_cells: int
    block_cells: int
    total_cells: int
    n_components: int
    n_records: int
    n_bands: int
    workspace_cells: int

    def describe(self) -> dict[str, int]:
        return {
            "block_bands": self.block_bands,
            "persistent_cells": self.persistent_cells,
            "block_cells": self.block_cells,
            "peak_cells": self.total_cells,
            "workspace_cells": self.workspace_cells,
        }


def plan_blocks(
    n_bands: int,
    n_records: int,
    n_components: int,
    workspace_cells: int,
) -> BlockPlan:
    """推导可在预算内运行的波段块大小。

    持久驻留：正规方程 ``H``（n²）与右端项 ``f``（n）。
    每个波段块每条记录需要：底谱切片、权重、值、缩放、掩码及若干工作向量，
    按每记录每波段 ``6n + 8`` 个单元保守估算，块切片整体一次驻留。
    """
    n = int(n_components)
    persistent = n * n + n
    if persistent >= workspace_cells:
        raise WorkspaceExceeded(
            f"仅累加器就需要 {persistent} 个单元，工作区只有 {workspace_cells}"
        )
    per_record_per_band = 6 * n + 8
    headroom = workspace_cells - persistent
    # 至少处理一个波段；每块只处理一条记录，避免记录维也同时驻留
    block_bands = max(1, headroom // per_record_per_band)
    block_cells = per_record_per_band * block_bands
    total = persistent + block_cells
    if total > workspace_cells:  # 保守估算的舍入保护
        raise WorkspaceExceeded(
            f"分块计划峰值 {total} 超过工作区 {workspace_cells}"
        )
    return BlockPlan(
        block_bands=min(block_bands, n_bands),
        persistent_cells=persistent,
        block_cells=block_cells,
        total_cells=total,
        n_components=n,
        n_records=n_records,
        n_bands=n_bands,
        workspace_cells=workspace_cells,
    )
