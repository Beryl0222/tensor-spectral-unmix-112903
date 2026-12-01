"""发布资格判定测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
from pathlib import Path
import unittest

from unmix.deploy import evaluate_all, evaluate_deployment
from unmix.fit import fit_case
from unmix.model import bundle_to_cases, load_bundle


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        bundle = load_bundle(
            Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        )
        self.cases = {c.fit_id: c for c in bundle_to_cases(bundle)}

    def test_dim_light_x2_disqualified_all_consume_inactive(self):
        case = self.cases["rescan"]
        result = fit_case(case)
        verdict = evaluate_deployment(case, result, "x2")
        self.assertFalse(verdict.eligible)
        self.assertIn("consume-bands-all-inactive", verdict.reasons)
        self.assertEqual(verdict.effective_consume, [])

    def test_other_observation_still_deliverable_under_dim_light(self):
        # 即使配比多解，x1 的预测范围与残差有证据，仍可交付
        case = self.cases["rescan"]
        result = fit_case(case)
        verdict = evaluate_deployment(case, result, "x1")
        self.assertTrue(verdict.eligible, verdict.reasons)
        self.assertEqual(set(verdict.effective_consume), {"red", "green", "ir"})
        for band in verdict.bands:
            if band.effective:
                self.assertTrue(band.within_width)
                self.assertLessEqual(band.width, case.prediction_atol + 1e-12)

    def test_residual_violation_blocks_delivery(self):
        # y1 的加权 L2 残差超过 residual_tol
        case = self.cases["full-scan"]
        result = fit_case(case)
        verdict = evaluate_deployment(case, result, "y1")
        self.assertFalse(verdict.eligible)
        self.assertTrue(
            any("weighted-l2" in reason for reason in verdict.reasons)
        )

    def test_consume_by_record_takes_precedence(self):
        case = self.cases["full-scan"]
        result = fit_case(case)
        verdict = evaluate_deployment(case, result, "x2")
        self.assertEqual(
            verdict.consume_requested, ["aqua", "blue"]
        )

    def test_all_verdicts_serializable(self):
        for case in self.cases.values():
            result = fit_case(case)
            for verdict in evaluate_all(case, result):
                payload = verdict.as_dict()
                # 死波段用 None 而非 inf/nan，保证 JSON 可序列化
                import json

                json.dumps(payload)
                self.assertIn("eligible", payload)


if __name__ == "__main__":
    unittest.main()
