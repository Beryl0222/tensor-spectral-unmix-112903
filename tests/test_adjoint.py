"""伴随请求与可领取性测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
from pathlib import Path
import dataclasses
import unittest

import numpy as np

from unmix.adjoint import adjoint_request
from unmix.fit import fit_case
from unmix.model import bundle_to_cases, load_bundle


class AdjointTests(unittest.TestCase):
    def setUp(self):
        bundle = load_bundle(
            Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        )
        self.bundle = bundle
        self.cases = {c.fit_id: c for c in bundle_to_cases(bundle)}
        self.results = {
            fid: fit_case(case) for fid, case in self.cases.items()
        }
        self.requests = {
            req["id"]: req for req in bundle["derivative_requests"]
        }

    def _response(self, request_id):
        req = self.requests[request_id]
        return adjoint_request(req, self.cases[req["fit"]], self.results[req["fit"]])

    def test_identifiable_component_ratio_claimable(self):
        resp = self._response("component-ratio")
        self.assertTrue(resp.claimable)
        self.assertEqual(resp.reasons, [])

    def test_lost_ratio_not_claimable_due_to_nullspace(self):
        # dim 光下 mat-a/mat-b 不可区分，配比请求无法领取
        resp = self._response("lost-ratio")
        self.assertFalse(resp.claimable)
        self.assertTrue(
            any("nullspace" in reason for reason in resp.reasons)
        )
        self.assertGreater(resp.nullspace_span, 0.0)
        # 不领取时不产生训练方向
        self.assertEqual(resp.observations, {})
        self.assertIsNone(resp.basis)

    def test_reconstruction_stable_despite_unidentifiable_components(self):
        # 同一面下，组合重建请求仍有稳定一阶响应
        resp = self._response("robust-value")
        self.assertTrue(resp.claimable, resp.reasons)
        resp_basis = self._response("same-value-basis")
        self.assertTrue(resp_basis.claimable, resp_basis.reasons)

    def test_dead_band_observation_adjoint_is_zero(self):
        resp = self._response("robust-value")
        # x2 在 dim 光下全灭，伴随必须全零（消光波段扰动不改变拟合）
        np.testing.assert_array_equal(resp.observations["x2"], np.zeros(5))
        # x1 的非有效波段（aqua/blue 权重为 0）伴随也为零
        x1 = resp.observations["x1"]
        self.assertEqual(x1[1], 0.0)
        self.assertEqual(x1[3], 0.0)

    def test_observation_adjoint_matches_finite_difference(self):
        resp = self._response("robust-value")
        case = self.cases["rescan"]
        req = self.requests["robust-value"]
        eps = 1e-7

        def value(case2):
            r2 = fit_case(case2)
            x = r2.group(req["group"]).x
            total = 0.0
            for rid, band, up in req["predictions"]:
                rec = case2.record(rid)
                i = case2.band_ids.index(band)
                total += float(up) * rec.scale[i] * case2.basis[i] @ x
            return total

        base = value(case)
        for rec in case.records:
            if rec.group != req["group"]:
                continue
            for i in range(case.n_bands):
                if not rec.effective[i]:
                    continue
                perturbed = []
                for r in case.records:
                    if r.id == rec.id:
                        values = r.values.copy()
                        values[i] += eps
                        perturbed.append(dataclasses.replace(r, values=values))
                    else:
                        perturbed.append(r)
                fd = (
                    value(dataclasses.replace(case, records=perturbed)) - base
                ) / eps
                self.assertAlmostEqual(
                    fd, resp.observations[rec.id][i], places=4
                )

    def test_basis_adjoint_matches_centered_finite_difference(self):
        resp = self._response("same-value-basis")
        case = self.cases["rescan"]
        req = self.requests["same-value-basis"]
        eps = 1e-7

        def value(case2):
            r2 = fit_case(case2)
            x = r2.group(req["group"]).x
            total = 0.0
            for rid, band, up in req["predictions"]:
                rec = case2.record(rid)
                i = case2.band_ids.index(band)
                total += float(up) * rec.scale[i] * case2.basis[i] @ x
            return total

        for i in range(case.n_bands):
            for k in range(case.n_components):
                Bp, Bm = case.basis.copy(), case.basis.copy()
                Bp[i, k] += eps
                Bm[i, k] -= eps
                fd = (
                    value(dataclasses.replace(case, basis=Bp))
                    - value(dataclasses.replace(case, basis=Bm))
                ) / (2 * eps)
                self.assertAlmostEqual(fd, resp.basis[i, k], places=3)


if __name__ == "__main__":
    unittest.main()
