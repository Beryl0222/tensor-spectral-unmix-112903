"""联合拟合与证据允许集区间测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
from pathlib import Path
import unittest

import numpy as np

from unmix.archive import MemoryArchive
from unmix.fit import fit_case, normal_matrices
from unmix.levelset import component_intervals, prediction_extreme
from unmix.model import bundle_to_cases, load_bundle


class FitTests(unittest.TestCase):
    def setUp(self):
        bundle = load_bundle(
            Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        )
        self.bundle = bundle
        self.cases = {c.fit_id: c for c in bundle_to_cases(bundle)}

    def test_workspace_peak_within_budget(self):
        for case in self.cases.values():
            result = fit_case(case)
            self.assertLessEqual(result.workspace_peak, case.workspace_cells)

    def test_shared_mixture_satisfies_constraints(self):
        for case in self.cases.values():
            result = fit_case(case)
            for group in case.groups:
                x = result.groups[group].x
                np.testing.assert_array_less(x, case.maxs[group] + 1e-8)
                np.testing.assert_array_less(case.mins[group] - 1e-8, x)
                self.assertAlmostEqual(x.sum(), case.sums[group], places=8)

    def test_dead_record_detected_in_dim_light(self):
        result = fit_case(self.cases["rescan"])
        self.assertIn("x2", result.dead_records)
        # 白光下 x2 有有效波段，不是死观测
        white = fit_case(self.cases["full-scan"])
        self.assertNotIn("x2", white.dead_records)

    def test_normal_matrices_match_direct_assembly(self):
        case = self.cases["full-scan"]
        H, f, const = normal_matrices(case, "sample-a")
        # 直接拼装参考值
        H_ref = np.zeros_like(H)
        f_ref = np.zeros_like(f)
        for rec in case.group_records("sample-a"):
            live = rec.effective
            A = rec.scale[live, None] * case.basis[live, :]
            W = rec.weights[live]
            H_ref += A.T @ (A * W[:, None])
            f_ref -= (A * W[:, None]).T @ rec.values[live]
        np.testing.assert_allclose(H, H_ref, atol=1e-12)
        np.testing.assert_allclose(f, f_ref, atol=1e-12)
        self.assertGreaterEqual(const, 0.0)

    def test_intervals_cover_optimum_and_respect_allowance(self):
        case = self.cases["rescan"]
        result = fit_case(case)
        group = "sample-a"
        gf = result.groups[group]
        H, f, _ = normal_matrices(case, group)
        ivs = component_intervals(
            case.specs,
            H,
            f,
            case.mins[group],
            case.maxs[group],
            case.sums[group],
            gf.loss,
            case.fit_allowance,
            case.component_tol,
            best_x=gf.x,
        )
        for j, iv in enumerate(ivs):
            self.assertLessEqual(iv.lower, gf.x[j] + 1e-9)
            self.assertGreaterEqual(iv.upper, gf.x[j] - 1e-9)
            self.assertGreaterEqual(iv.width, 0.0)

    def test_prediction_interval_contains_optimum_prediction(self):
        case = self.cases["rescan"]
        result = fit_case(case)
        gf = result.groups["sample-a"]
        H, f, _ = normal_matrices(case, "sample-a")
        rec = case.record("x1")
        i = case.band_ids.index("red")
        vector = rec.scale[i] * case.basis[i]
        lower, upper = prediction_extreme(
            vector,
            H,
            f,
            case.mins["sample-a"],
            case.maxs["sample-a"],
            case.sums["sample-a"],
            gf.loss,
            case.fit_allowance,
            best_x=gf.x,
        )
        center = float(vector @ gf.x)
        self.assertLessEqual(lower, center + 1e-9)
        self.assertGreaterEqual(upper, center - 1e-9)

    def test_identifiability_lost_under_dim_light(self):
        # dim 下 sample-a 只剩 x1 的 red/green/ir，mat-a/mat-b 在这些有效行
        # 上系数相同 -> 活动面 KKT 存在零空间（a↔b 配比多解）。
        from unmix.qp import face_sensitivity
        from unmix.fit import normal_matrices

        case = self.cases["rescan"]
        result = fit_case(case)
        gf = result.groups["sample-a"]
        H, _, _ = normal_matrices(case, "sample-a")
        sens = face_sensitivity(gf.qp, H)
        self.assertGreaterEqual(sens.nullspace.shape[1], 1)
        # 零空间方向主要在 mat-a/mat-b 之间互换（分量 0 与 1）
        direction = sens.nullspace[:, 0]
        self.assertAlmostEqual(direction[0] + direction[1], 0.0, places=6)
        # mat-c 的证据区间最宽，按 component_tol 不可区分
        names = {iv.component: iv for iv in gf.intervals}
        self.assertFalse(names["mat-c"].distinguishable)


if __name__ == "__main__":
    unittest.main()
