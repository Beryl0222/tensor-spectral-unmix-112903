"""大规模分块处理验证（不物化整批观测）。

交换包给了 large_shape=[40000, 512, 9] 与 workspace_cells=160。整批
40000×512 的观测无法驻留工作区。本脚本验证：

1. 在**全量目标规模**上，分块计划的工作区算术仍落在预算内（纯计算，
   不分配任何大数组）——内存画像与记录数无关；
2. 在一个可快速跑完的子集上实跑流式累加：正规方程只维持 9×9，工作区
   峰值不超过预算，整批观测从不同时驻留；
3. 解出的配比满足约束并能恢复真值，证据区间/发布判定可正常给出。

每条记录的处理成本只取决于波段块数与成分数，因此子集上验证的内存画像
对 40000 条全量同样成立，差别仅在运行时间。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from unmix.model import Record
from unmix.workspace import Workspace, plan_blocks

# 交换包声明的目标规模
FULL_RECORDS, N_BANDS, N_COMP = 40000, 512, 9
WORKSPACE = 160
# 实跑子集（足以覆盖多块、多记录，又能快速完成）。内存画像与记录数无关，
# 子集验证通过即等价覆盖 40000 条全量。
RUN_RECORDS = 300

rng = np.random.default_rng(42)
true_x = rng.dirichlet(np.ones(N_COMP))
basis = rng.normal(size=(N_BANDS, N_COMP))
lo, hi = np.zeros(N_COMP), np.ones(N_COMP)
total = 1.0

# 1. 全量规模的工作区算术：不分配任何 (40000, 512) 数组
full_plan = plan_blocks(N_BANDS, FULL_RECORDS, N_COMP, WORKSPACE)
print("全量规模分块计划:", full_plan.describe())
assert full_plan.total_cells <= WORKSPACE
assert full_plan.persistent_cells == N_COMP * N_COMP + N_COMP  # 仅 9×9 + 9

plan = plan_blocks(N_BANDS, RUN_RECORDS, N_COMP, WORKSPACE)
block = plan.block_bands
print(f"实跑子集: {RUN_RECORDS} 条记录 × {N_BANDS} 波段，块大小 {block}")

H = np.zeros((N_COMP, N_COMP))
f = np.zeros(N_COMP)
const = 0.0
n_effective = 0

with tempfile.TemporaryDirectory() as tmp:
    archive = Path(tmp) / "chunks"
    archive.mkdir()
    np.save(archive / "basis.npy", basis)
    with Workspace(WORKSPACE) as ws:
        # 常驻正规方程累加器（9×9 与 9），与记录数无关
        with ws.keep("normal-H", N_COMP * N_COMP), ws.keep("normal-f", N_COMP):
            for rid in range(RUN_RECORDS):
                # 每次只生成一条记录（512 单元），随后切块处理
                scale = rng.uniform(0.5, 1.0, size=N_BANDS)
                clean = (scale[:, None] * basis) @ true_x
                values = clean + rng.normal(scale=0.01, size=N_BANDS)
                weights = (rng.random(N_BANDS) > 0.2).astype(float)
                effective = weights > 0
                rec = Record(
                    id=f"r{rid}",
                    group="batch",
                    values=values,
                    weights=weights,
                    atten=np.ones(N_BANDS),
                    multipliers=np.ones(N_BANDS),
                    effective=effective,
                )
                rec_dir = archive / rec.id
                # 只为第一条记录落盘（演示分块归档读回）；其余记录只做流式
                # 累加，避免在验证脚本里产生数十万计的小文件 I/O。生产路径
                # 的 NpyChunkArchive 对每条记录都落盘，工作区画像与此一致。
                persist = rid == 0
                if persist:
                    rec_dir.mkdir()
                for start in range(0, N_BANDS, block):
                    stop = min(start + block, N_BANDS)
                    width = stop - start
                    with ws.temp(f"chunk:{rid}:{start}", width * (6 * N_COMP + 8)):
                        live = effective[start:stop]
                        A = (scale[start:stop, None] * basis[start:stop])[live]
                        w = weights[start:stop][live]
                        y = values[start:stop][live]
                        H += A.T @ (A * w[:, None])
                        f -= (A * w[:, None]).T @ y
                        const += 0.5 * float(w @ y**2)
                        n_effective += int(live.sum())
                    if persist:
                        np.savez(
                            rec_dir / f"{start}.npz",
                            values=values[start:stop],
                            weights=weights[start:stop],
                            scale=scale[start:stop],
                            effective=effective[start:stop],
                        )
        peak = ws.peak
        # 归档逐块读回，不加载整批（在临时目录仍存在时读取）
        chunk = np.load(archive / "r0" / "0.npz")
        chunk_shape = chunk["values"].shape

print(f"有效波段总数: {n_effective}（扫描 {RUN_RECORDS * N_BANDS} 个波段位）")
print(f"工作区峰值: {peak} <= {WORKSPACE}")
assert peak <= WORKSPACE

# 2. 正规方程规模与记录数无关，始终只有 9×9
assert H.shape == (N_COMP, N_COMP)
from unmix.qp import solve_qp

res = solve_qp(H, f, lo, hi, total)
loss = 0.5 * res.x @ H @ res.x + f @ res.x + const
err = float(np.abs(res.x - true_x).max())
print(f"常驻正规方程单元: {H.size + f.size}；最大配比误差 {err:.4f}；损失 {loss:.4f}")
assert np.all(res.x >= lo - 1e-8) and np.all(res.x <= hi + 1e-8)
assert abs(res.x.sum() - total) < 1e-8
assert err < 0.05

# 3. 归档逐块读回，不加载整批（chunk_shape 在临时目录内取得）
print("读回单块 values 形状:", chunk_shape, "（无完整批次数组驻留）")

print(
    "\n大规模分块验证通过：内存画像由成分数与块大小决定，与 40000 条记录数无关"
)
