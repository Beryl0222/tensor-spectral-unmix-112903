"""约束二次规划求解器与活动面灵敏度测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
import unittest

import numpy as np

from unmix.qp import (
    InfeasibleError,
    face_sensitivity,
    feasible_start,
    solve_qp,
)


def make_problem(seed, m=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(m, m))
    H = X.T @ X + 0.5 * np.eye(m)
    f = rng.normal(size=m)
    lo = np.zeros(m)
    hi = rng.uniform(0.4, 1.2, size=m)
    total = rng.uniform(lo.sum() + 0.2, hi.sum() - 0.2)
    return H, f, lo, hi, total


class QPTests(unittest.TestCase):
    def test_feasibility_across_many_random_problems(self):
        for seed in range(120):
            H, f, lo, hi, total = make_problem(seed)
            res = solve_qp(H, f, lo, hi, total)
            np.testing.assert_array_less(res.x, hi + 1e-8)
            np.testing.assert_array_less(lo - 1e-8, res.x)
            self.assertAlmostEqual(res.x.sum(), total, places=8)

    def test_optimality_via_feasible_line_search(self):
        rng = np.random.default_rng(7)
        for seed in range(120):
            H, f, lo, hi, total = make_problem(seed)
            res = solve_qp(H, f, lo, hi, total)
            x = res.x
            obj = 0.5 * x @ H @ x + f @ x
            free = ~(res.active_lo | res.active_hi)
            # 自由面切空间随机方向 + 活动界朝内释放方向都不能改进目标
            directions = []
            if free.sum() >= 2:
                d = np.zeros(x.size)
                d[free] = rng.normal(size=free.sum())
                d[free] -= d[free].mean()
                directions.append(d)
            for j in np.flatnonzero(~free):
                d = np.zeros(x.size)
                # 下界活动只能 +，上界活动只能 -
                d[j] = 1.0 if res.active_lo[j] else -1.0
                others = np.flatnonzero(free)
                if others.size:
                    d[others] = -d[j] / others.size
                directions.append(d)
            for d in directions:
                up = np.full(x.size, np.inf)
                down = np.full(x.size, np.inf)
                hu, hd = d > 1e-12, d < -1e-12
                up[hu] = (hi - x)[hu] / d[hu]
                down[hd] = (x - lo)[hd] / (-d[hd])
                if not np.isfinite(up.min()):
                    continue
                # 完整可行步长区间（双向），保证移动不破坏任何界与总量
                a_hi = float(up.min())
                a_lo = -float(down.min()) if np.isfinite(down.min()) else 0.0
                # 活动界的释放方向只取非负步长
                qd, gd = float(d @ H @ d), float((H @ x + f) @ d)
                a = float(np.clip(-gd / qd, max(0.0, a_lo), a_hi)) if qd > 1e-14 else (
                    a_hi if gd < 0 else max(0.0, a_lo)
                )
                # 数值零步长不会移动解，跳过（其目标差异仅为浮点噪声）
                if a <= 1e-12:
                    continue
                x2 = x + a * d
                # 严格可行性：不允许用 clip 掩盖越界
                if np.any(x2 < lo - 1e-8) or np.any(x2 > hi + 1e-8):
                    continue
                self.assertAlmostEqual(x2.sum(), total, places=8)
                obj2 = 0.5 * x2 @ H @ x2 + f @ x2
                self.assertGreaterEqual(obj2, obj - 1e-6 * max(1.0, abs(obj)))

    def test_rank_deficient_reveals_nullspace(self):
        # 模拟消光：H 在某自由方向上完全无信息。零空间分量需落在可行域
        # 内部才不会被活动界钉住，因此用 4 分量、强凸的有信息子块构造。
        H = np.array(
            [
                [2.0, 1.0, 0.0, 0.0],
                [1.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        )
        f = np.array([-0.3, -0.3, 0.0, 0.0])
        lo, hi = np.zeros(4), np.ones(4)
        res = solve_qp(H, f, lo, hi, 1.0)
        sens = face_sensitivity(res, H)
        self.assertGreaterEqual(sens.nullspace.shape[1], 1)
        for k in range(sens.nullspace.shape[1]):
            direction = sens.nullspace[:, k]
            self.assertAlmostEqual(direction.sum(), 0.0, places=9)
            # 零空间方向确实不改变二次型，也不改变一次项
            self.assertAlmostEqual(
                float(direction @ H @ direction), 0.0, places=9
            )
            self.assertAlmostEqual(float(f @ direction), 0.0, places=9)

    def test_infeasible_total_raises(self):
        H = np.eye(3)
        with self.assertRaises(InfeasibleError):
            feasible_start(np.zeros(3), np.ones(3), 5.0)

    def test_point_interval_pinned(self):
        # 某成分区间退化为点：求解后必被某个界（lo 或 hi）钉住
        H = np.eye(3)
        f = np.zeros(3)
        lo = np.array([0.3, 0.0, 0.0])
        hi = np.array([0.3, 1.0, 1.0])
        res = solve_qp(H, f, lo, hi, 1.0)
        self.assertAlmostEqual(res.x[0], 0.3, places=8)
        self.assertTrue(res.active_lo[0] or res.active_hi[0])
        self.assertAlmostEqual(
            float(res.x[0] - lo[0]), 0.0, places=8
        )
        self.assertAlmostEqual(
            float(hi[0] - res.x[0]), 0.0, places=8
        )


if __name__ == "__main__":
    unittest.main()
