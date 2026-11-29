from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        basis = np.array(bundle["basis"])
        first, second, _ = bundle["records"]
        self.assertEqual(first["share"], second["share"])
        visible = np.flatnonzero(first["weights"])
        complement = np.flatnonzero(second["weights"])
        self.assertTrue(np.array_equal(basis[visible, 0], basis[visible, 1]))
        self.assertFalse(np.array_equal(basis[complement, 0], basis[complement, 1]))
        lost = bundle["light"][1]["multipliers"][second["id"]]
        self.assertEqual(sum(lost[i] for i in complement), 0)
