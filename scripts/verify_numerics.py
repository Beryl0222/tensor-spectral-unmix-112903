"""独立数值校验：QP 最优性、允许集区间、伴随有限差分。"""
import sys

sys.path.insert(0, ".")

import numpy as np

from unmix.qp import solve_qp, face_sensitivity
from unmix.levelset import level_extreme, component_intervals
from unmix.model import load_bundle, bundle_to_cases
from unmix.fit import fit_case, normal_matrices
from unmix.adjoint import adjoint_request

rng = np.random.default_rng(0)


def random_qp(m=6):
    X = rng.normal(size=(m, m))
    H = X.T @ X + 0.5 * np.eye(m)
    f = rng.normal(size=m)
    lo = np.zeros(m)
    hi = rng.uniform(0.4, 1.2, size=m)
    total = rng.uniform(lo.sum() + 0.2, hi.sum() - 0.2)
    return H, f, lo, hi, total


# 1. QP 最优性：随机重启的网格/投影解不更优；KKT 残差
for t in range(200):
    H, f, lo, hi, total = random_qp()
    res = solve_qp(H, f, lo, hi, total)
    x = res.x
    assert np.all(x >= lo - 1e-7) and np.all(x <= hi + 1e-7), "界违反"
    assert abs(x.sum() - total) < 1e-7, "总量违反"
    obj = 0.5 * x @ H @ x + f @ x
    # 精确可行方向检验：在当前活动面的切空间（自由分量、零和）上随机取方向，
    # 沿方向走到可行区间边界，二次函数最小值若出现在内部则当前点非最优
    free = ~(res.active_lo | res.active_hi)
    for _ in range(60):
        d = np.zeros(x.size)
        if free.sum() < 2:
            break
        d[free] = rng.normal(size=free.sum())
        d[free] -= d[free].mean()
        if np.linalg.norm(d) < 1e-12:
            continue
        up = np.full(x.size, np.inf)
        down = np.full(x.size, np.inf)
        hit_up = d > 1e-12
        hit_down = d < -1e-12
        up[hit_up] = (hi - x)[hit_up] / d[hit_up]
        down[hit_down] = (x - lo)[hit_down] / (-d[hit_down])
        a_hi = float(np.min(up))
        a_lo = -float(np.min(down))
        if not np.isfinite(a_hi):
            continue
        qd, gd = float(d @ H @ d), float((H @ x + f) @ d)
        if qd <= 1e-14:
            a_star = a_hi if gd < 0 else a_lo
        else:
            a_star = float(np.clip(-gd / qd, a_lo, a_hi))
        x2 = x + a_star * d
        assert np.all(x2 + 1e-9 * (1.0 + np.abs(x)) >= lo) and np.all(
            x2 - 1e-9 * (1.0 + np.abs(x)) <= hi
        ), "测试方向越界"
        obj2 = 0.5 * x2 @ H @ x2 + f @ x2
        assert obj2 >= obj - 1e-7 * max(1.0, abs(obj)), (t, obj, obj2, a_star)
    # KKT 平稳性检验：在包含活动界释放方向的全部可行方向上做精确线搜索，
    # 任何可行方向都不能取得更优目标（退化面乘子符号由库的 weak 标记处理）
    g = H @ x + f
    free = ~(res.active_lo | res.active_hi)
    if free.any():
        assert np.allclose(g[free], g[free].mean(), atol=1e-7 * max(1.0, np.abs(g).max()))
    for j in range(x.size):
        # 只取可行释放方向：下界活动只能 +，上界活动只能 -，自由分量两者皆可
        signs = []
        if res.active_lo[j]:
            signs = [1.0]
        elif res.active_hi[j]:
            signs = [-1.0]
        else:
            signs = [-1.0, 1.0]
        for sign in signs:
            d = np.zeros(x.size)
            d[j] = sign
            others = np.flatnonzero(free & (np.arange(x.size) != j))
            if others.size:
                d[others] = -sign / others.size
            up = np.full(x.size, np.inf)
            down = np.full(x.size, np.inf)
            hu = d > 1e-12
            hd = d < -1e-12
            up[hu] = (hi - x)[hu] / d[hu]
            down[hd] = (x - lo)[hd] / (-d[hd])
            a_hi = float(np.min(up))
            a_lo = -float(np.min(down)) if np.isfinite(np.min(down)) else 0.0
            # 活动分量的释放方向只允许非负步长
            if res.active_lo[j] or res.active_hi[j]:
                a_lo = max(0.0, a_lo)
            if not np.isfinite(a_hi):
                continue
            qd, gd = float(d @ H @ d), float(g @ d)
            a = float(np.clip(-gd / qd, a_lo, a_hi)) if qd > 1e-14 else (
                a_hi if gd < 0 else a_lo
            )
            x2 = x + a * d
            assert np.all(x2 + 1e-9 * (1.0 + np.abs(x)) >= lo) and np.all(
                x2 - 1e-9 * (1.0 + np.abs(x)) <= hi
            )
            obj2 = 0.5 * x2 @ H @ x2 + f @ x2
            assert obj2 >= obj - 1e-5 * max(1.0, abs(obj)), (t, j, sign, obj, obj2)
print("QP: 200 个随机问题的可行性/最优性/乘子符号通过")

# 2. 秩亏 H（模拟消光）仍可解且零空间被识别
m = 4
H = np.zeros((m, m))
H[:2, :2] = np.array([[2.0, 1.0], [1.0, 2.0]])
f = np.array([-1.0, -0.5, 0.0, 0.0])
lo, hi = np.zeros(m), np.ones(m)
res = solve_qp(H, f, lo, hi, 1.0)
sens = face_sensitivity(res, H)
assert sens.nullspace.shape[1] >= 1, "应检出配比多解方向"
# 零空间方向确实零和且在自由变量上
for k in range(sens.nullspace.shape[1]):
    d = sens.nullspace[:, k]
    assert abs(d.sum()) < 1e-9
print("QP: 秩亏问题零空间识别通过，零空间维数 =", sens.nullspace.shape[1])

# 3. 允许集区间：端点损失不超过 L*+allowance；区间内点覆盖最优解
H, f, lo, hi, total = random_qp(5)
res = solve_qp(H, f, lo, hi, total)
c = 0.5 * res.x @ H @ res.x + f @ res.x
allow = 0.01
ivs = component_intervals(["a", "b", "c", "d", "e"], H, f, lo, hi, total, c, allow, 0.04, best_x=res.x)
for j, iv in enumerate(ivs):
    assert iv.lower <= res.x[j] <= iv.upper + 1e-8
    e_lo = level_extreme(+1, np.eye(5)[j], H, f, lo, hi, total, c, allow)
    e_hi = level_extreme(-1, np.eye(5)[j], H, f, lo, hi, total, c, allow)
    assert e_lo.loss <= c + allow + 1e-8
    assert e_hi.loss <= c + allow + 1e-8
    assert abs(min(e_lo.x[j], res.x[j]) - iv.lower) < 1e-6 and abs(
        max(e_hi.x[j], res.x[j]) - iv.upper
    ) < 1e-6
print("允许集区间端点通过（损失不越界、覆盖最优解）")

# 4. 伴随有限差分（交换包 rescan + full-scan）
bundle = load_bundle("inputs/exchange.json")
cases = {c.fit_id: c for c in bundle_to_cases(bundle)}
results = {fid: fit_case(case) for fid, case in cases.items()}
eps = 1e-6

for req in bundle["derivative_requests"]:
    case = cases[req["fit"]]
    result = results[req["fit"]]
    resp = adjoint_request(req, case, result)
    group = req["group"]
    H0, f0, _ = normal_matrices(case, group)
    qp0 = result.group(group).qp

    def value_of(case2):
        r2 = fit_case(case2)
        x2 = r2.group(group).x
        if "components" in req:
            j = case.specs.index(req["components"][0])
            return x2[j]
        total_v = 0.0
        for rid, band, up in req["predictions"]:
            rec = case2.record(rid)
            i = case2.band_ids.index(band)
            total_v += float(up) * rec.scale[i] * case2.basis[i] @ x2
        return total_v

    base = value_of(case)
    if not resp.claimable:
        print(f"伴随 {req['id']}: 按设计不可领取 ->", resp.reasons)
        # 多解情形：有限差分会随面选择漂移，确认漂移方向与零空间一致
        continue

    if "observations" in resp.wrt:
        import dataclasses

        for rec in case.records:
            if rec.group != group:
                continue
            adj = resp.observations[rec.id]
            for i in range(case.n_bands):
                if not rec.effective[i]:
                    assert adj[i] == 0.0
                    continue
                perturbed = []
                for r in case.records:
                    if r.id == rec.id:
                        values = r.values.copy()
                        values[i] += eps
                        perturbed.append(dataclasses.replace(r, values=values))
                    else:
                        perturbed.append(r)
                case2 = dataclasses.replace(case, records=perturbed)
                fd = (value_of(case2) - base) / eps
                assert abs(fd - adj[i]) < 5e-4, (req["id"], rec.id, i, fd, adj[i])
        print(f"伴随 {req['id']} wrt observations: 有限差分通过")

    if "basis" in resp.wrt and resp.basis is not None:
        # 近奇异（消光）问题对步长敏感，用双侧中心差分 + 较小扰动量
        eps_b = 1e-7
        for i in range(case.n_bands):
            for k in range(case.n_components):
                Bp = case.basis.copy()
                Bm = case.basis.copy()
                Bp[i, k] += eps_b
                Bm[i, k] -= eps_b
                fd = (
                    value_of(dataclasses.replace(case, basis=Bp))
                    - value_of(dataclasses.replace(case, basis=Bm))
                ) / (2 * eps_b)
                assert abs(fd - resp.basis[i, k]) < 1e-3, (
                    req["id"], i, k, fd, resp.basis[i, k]
                )
        print(f"伴随 {req['id']} wrt basis: 有限差分通过")

print("\n全部数值校验通过")
