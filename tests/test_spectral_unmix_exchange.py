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

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        white, dim = bundle["fit_requests"]
        records = {record["id"]: record for record in bundle["records"]}
        mask = bundle["light"][1]["multipliers"]["x2"]
        band_pos = {band: i for i, band in enumerate(bundle["band_ids"])}
        for band in bundle["requested"]["consume_by_record"]["x2"]:
            self.assertGreater(records["x2"]["weights"][band_pos[band]], 0)
            self.assertEqual(mask[band_pos[band]], 0)
        self.assertEqual(bundle["derivative_requests"][0]["fit"], white["id"])
        self.assertEqual(bundle["derivative_requests"][1]["fit"], dim["id"])
        self.assertEqual(bundle["derivative_requests"][2]["fit"], dim["id"])
        a, b = bundle["derivative_requests"][-2:]
        self.assertEqual(a["predictions"], b["predictions"])
        self.assertNotEqual(a["wrt"], b["wrt"])
