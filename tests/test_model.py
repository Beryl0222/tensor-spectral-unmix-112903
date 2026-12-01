"""建模与交换包解析测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
from pathlib import Path
import json
import unittest

import numpy as np

from unmix.model import (
    bundle_to_cases,
    digest_bundle,
    effective_mask,
    load_bundle,
)

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
        self.cases = bundle_to_cases(self.bundle)

    def test_two_fit_requests_and_lighting_multipliers(self):
        by_id = {case.fit_id: case for case in self.cases}
        self.assertEqual(set(by_id), {"full-scan", "rescan"})
        dim = by_id["rescan"]
        self.assertEqual(dim.light_id, "dim")
        x2 = dim.record("x2")
        # dim 照明把 x2 的 aqua/blue 倍数置零 -> 全灭
        self.assertFalse(np.any(x2.effective))
        white = by_id["full-scan"]
        self.assertTrue(np.all(white.record("x2").effective[[1, 3]]))

    def test_effective_mask_rules(self):
        weights = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
        mult = np.array([1.0, 0.0, 1.0, 1.0, 1.0])
        atten = np.array([1.0, 1.0, 1.0, 0.0, 0.5])
        mask = effective_mask(weights, mult, atten)
        self.assertEqual(mask.tolist(), [True, False, False, False, True])

    def test_consume_band_precedence(self):
        dim = next(c for c in self.cases if c.fit_id == "rescan")
        # x2 有逐观测登记，优先于全局 consume
        self.assertEqual(dim.consume_bands("x2"), ["aqua", "blue"])
        # x1 无逐观测登记，回退全局
        self.assertEqual(dim.consume_bands("x1"), ["red", "green", "ir"])

    def test_infeasible_range_rejected(self):
        bad = json.loads(json.dumps(self.bundle))
        bad["ranges"]["sample-a"]["sum"] = 99.0
        with self.assertRaises(ValueError):
            bundle_to_cases(bad)

    def test_negative_weight_rejected(self):
        bad = json.loads(json.dumps(self.bundle))
        bad["records"][0]["weights"][0] = -1.0
        with self.assertRaises(ValueError):
            bundle_to_cases(bad)

    def test_digest_stable_and_distinct(self):
        d1 = digest_bundle(self.bundle)
        d2 = digest_bundle(self.bundle)
        self.assertEqual(d1, d2)
        changed = json.loads(json.dumps(self.bundle))
        changed["basis"][0][0] += 0.1
        d3 = digest_bundle(changed)
        self.assertNotEqual(d1["basis"], d3["basis"])


if __name__ == "__main__":
    unittest.main()
