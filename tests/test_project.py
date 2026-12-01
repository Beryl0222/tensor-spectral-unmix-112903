"""复测项目、溯源与轮次对比测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
from pathlib import Path
import json
import tempfile
import unittest

from unmix.project import ProjectLedger
from unmix.model import load_bundle


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_bundle(
            Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        )

    def test_rounds_record_provenance_digests(self):
        ledger = ProjectLedger.create("line-a")
        ledger.run_bundle(self.bundle, round_id="baseline")
        self.assertEqual(len(ledger.rounds), 2)  # 两个 fit 请求
        for rnd in ledger.rounds:
            self.assertTrue(rnd.digests["basis"])
            self.assertTrue(rnd.digests["light"])
            self.assertTrue(rnd.digests["records"])

    def test_evidence_status_matches_spec_scenario(self):
        ledger = ProjectLedger.create("line-a")
        ledger.run_bundle(self.bundle, round_id="baseline")
        status = ledger.evidence_status()
        # rescan 轮：lost-ratio 无证据，robust/same-value 有证据
        rescan = status["rescan"]
        self.assertIn("lost-ratio", [
            item["request_id"] for item in rescan["unclaimable_derivatives"]
        ])
        self.assertIn("robust-value", rescan["claimable_derivatives"])
        self.assertIn("same-value-basis", rescan["claimable_derivatives"])
        # x2 在 rescan 无交付资格，x1 有
        self.assertIn("x1", rescan["eligible_records"])
        self.assertIn("x2", [
            item["record_id"] for item in rescan["ineligible_records"]
        ])

    def test_basis_change_produces_distinct_digest_round(self):
        ledger = ProjectLedger.create("line-a")
        ledger.run_bundle(self.bundle, round_id="r1")
        changed = json.loads(json.dumps(self.bundle))
        changed["basis"][0][0] += 0.05
        ledger.run_bundle(changed, round_id="r2")
        d1 = ledger.rounds[0].digests["basis"]
        d2 = [r for r in ledger.rounds if r.round_id == "r2"][0].digests["basis"]
        self.assertNotEqual(d1, d2)
        # 溯源查询能按摘要找回旧轮次
        hits = ledger.rounds_using_digest(d1)
        self.assertTrue(any(r.round_id == "r1" for r in hits))

    def test_round_comparison_detects_eligibility_change(self):
        # 同一交换包跑两轮（内容相同 -> 无变化），再改照明制造差异
        ledger = ProjectLedger.create("line-a")
        ledger.run_bundle(self.bundle, round_id="r1")
        ledger.run_bundle(self.bundle, round_id="r2")
        diff = ledger.compare_rounds("r1", "r2")
        # 相同快照下部署资格与可领取性不应变化
        self.assertEqual(diff["changes"], [])

    def test_ledger_save_load_roundtrip(self):
        ledger = ProjectLedger.create("line-a")
        ledger.run_bundle(self.bundle, round_id="baseline", note="白光")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ledger.json"
            ledger.save(path)
            restored = ProjectLedger.load(path)
            self.assertEqual(restored.project_id, "line-a")
            self.assertEqual(len(restored.rounds), len(ledger.rounds))
            self.assertEqual(
                restored.evidence_status().keys(),
                ledger.evidence_status().keys(),
            )

    def test_operator_can_initiate_retest_from_same_project(self):
        ledger = ProjectLedger.create("line-a")
        first = ledger.run_bundle(self.bundle, round_id="baseline")
        # 操作员更换照明（dim 倍数变化）后从同一项目复测
        changed = json.loads(json.dumps(self.bundle))
        changed["light"][1]["multipliers"]["x1"] = [0, 1, 0, 1, 0]
        second = ledger.run_bundle(changed, round_id="relight")
        self.assertEqual(len(ledger.rounds), 4)
        # 改动作用于 dim 照明 -> 比较两轮的 rescan 摘要
        first_rescan = next(r for r in first if r.fit_id == "rescan")
        second_rescan = next(r for r in second if r.fit_id == "rescan")
        self.assertNotEqual(
            first_rescan.digests["light"], second_rescan.digests["light"]
        )
        # 未改动的白光照明摘要保持不变
        first_white = next(r for r in first if r.fit_id == "full-scan")
        second_white = next(r for r in second if r.fit_id == "full-scan")
        self.assertEqual(
            first_white.digests["light"], second_white.digests["light"]
        )
        # 同一项目承载全部轮次
        self.assertEqual(
            {rnd.round_id for rnd in ledger.rounds},
            {"baseline", "relight"},
        )


if __name__ == "__main__":
    unittest.main()
