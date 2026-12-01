"""工作区预算、分块计划与分块归档测试。"""
import _bootstrap  # noqa: F401  保证项目根在 sys.path
import unittest

import numpy as np

from unmix.archive import MemoryArchive, NpyChunkArchive
from unmix.model import bundle_to_cases, load_bundle
from unmix.workspace import Workspace, WorkspaceExceeded, plan_blocks
from pathlib import Path


class WorkspaceTests(unittest.TestCase):
    def test_budget_enforced(self):
        ws = Workspace(cells=10)
        with self.assertRaises(WorkspaceExceeded):
            with ws:
                with ws.keep("big", 12):
                    pass

    def test_temp_released_on_exit(self):
        with Workspace(cells=10) as ws:
            self.assertEqual(ws.used, 0)
            with ws.temp("block", 6):
                self.assertEqual(ws.used, 6)
            self.assertEqual(ws.used, 0)

    def test_plan_respects_budget(self):
        plan = plan_blocks(
            n_bands=5, n_records=3, n_components=3, workspace_cells=160
        )
        self.assertLessEqual(plan.total_cells, 160)
        self.assertGreaterEqual(plan.block_bands, 1)

    def test_tiny_workspace_still_runs_one_band(self):
        plan = plan_blocks(
            n_bands=5, n_records=2, n_components=2, workspace_cells=40
        )
        self.assertEqual(plan.block_bands, 1)
        self.assertLessEqual(plan.total_cells, 40)

    def test_impossible_workspace_rejected(self):
        with self.assertRaises(WorkspaceExceeded):
            plan_blocks(
                n_bands=5, n_records=2, n_components=8, workspace_cells=10
            )


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        bundle = load_bundle(
            Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        )
        self.case = bundle_to_cases(bundle)[0]

    def test_memory_and_chunk_archive_agree(self):
        mem = MemoryArchive(self.case.basis, self.case.records)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            chunked = NpyChunkArchive.write(
                tmp, self.case.basis, self.case.records, block_bands=2
            )
            rec = self.case.records[0]
            with Workspace(160) as ws1, Workspace(160) as ws2:
                blocks_mem = list(mem.iter_record_blocks(rec, 2, ws1))
                blocks_disk = list(chunked.iter_record_blocks(rec, 2, ws2))
            self.assertEqual(len(blocks_mem), len(blocks_disk))
            for a, b in zip(blocks_mem, blocks_disk):
                np.testing.assert_allclose(a.basis, b.basis)
                np.testing.assert_allclose(a.values, b.values)
                np.testing.assert_allclose(a.scale, b.scale)
                np.testing.assert_array_equal(a.effective, b.effective)

    def test_chunk_archive_peak_within_workspace(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            chunked = NpyChunkArchive.write(
                tmp, self.case.basis, self.case.records, block_bands=1
            )
            with Workspace(160) as ws:
                for rec in self.case.records:
                    for _ in chunked.iter_record_blocks(rec, 1, ws):
                        pass
                self.assertLessEqual(ws.peak, 160)


if __name__ == "__main__":
    unittest.main()
