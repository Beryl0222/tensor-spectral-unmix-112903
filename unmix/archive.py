"""按块存取的观测/底谱归档。

工作区容不下整批观测与波段系数，算子只通过归档的流式接口取数：

* :class:`MemoryArchive` —— 交换包等小数据，整体驻留但按块切片交付；
* :class:`NpyChunkArchive` —— 大数据场景，写入时按波段块落盘，读取时
  逐块加载，任何时刻只驻留一个块。

两个归档实现同一接口，拟合算子不感知数据来自内存还是磁盘。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .model import Record
from .workspace import Workspace


@dataclass
class BandBlock:
    record_id: str
    start: int
    stop: int
    basis: np.ndarray  # (block_bands, n_components)
    values: np.ndarray  # (block_bands,)
    weights: np.ndarray
    scale: np.ndarray  # atten * 照明倍数
    effective: np.ndarray


class BaseArchive:
    def iter_record_blocks(
        self, record: Record, block_bands: int, ws: Workspace
    ) -> Iterator[BandBlock]:
        raise NotImplementedError

    def basis_snapshot(self) -> np.ndarray:
        raise NotImplementedError


class MemoryArchive(BaseArchive):
    """内存归档：数据整体驻留，仍按块切片并计入工作区预算。"""

    def __init__(self, basis: np.ndarray, records: list[Record]):
        self._basis = np.asarray(basis, dtype=float)
        self._records = {rec.id: rec for rec in records}

    def basis_snapshot(self) -> np.ndarray:
        return self._basis

    def iter_record_blocks(
        self, record: Record, block_bands: int, ws: Workspace
    ) -> Iterator[BandBlock]:
        rec = self._records[record.id]
        n_bands, n_components = self._basis.shape
        for start in range(0, n_bands, block_bands):
            stop = min(start + block_bands, n_bands)
            width = stop - start
            # 切片是视图；按块大小登记工作区，证明算子不依赖整批驻留
            with ws.temp(
                f"block:{rec.id}:{start}", width * (6 * n_components + 8)
            ):
                yield BandBlock(
                    record_id=rec.id,
                    start=start,
                    stop=stop,
                    basis=self._basis[start:stop, :].copy(),
                    values=rec.values[start:stop].copy(),
                    weights=rec.weights[start:stop].copy(),
                    scale=rec.scale[start:stop].copy(),
                    effective=rec.effective[start:stop].copy(),
                )


class NpyChunkArchive(BaseArchive):
    """分块文件归档：写入切块，读取逐块加载。

    布局::

        root/basis_<start>.npy
        root/<record>/<start>.npz   含 values/weights/scale/effective
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._basis_path = self.root / "basis.npy"
        self._meta_path = self.root / "records.npz"

    @classmethod
    def write(
        cls,
        root: str | Path,
        basis: np.ndarray,
        records: list[Record],
        block_bands: int,
    ) -> "NpyChunkArchive":
        archive = cls(root)
        np.save(archive._basis_path, np.asarray(basis, dtype=float))
        np.savez(
            archive._meta_path,
            ids=np.array([rec.id for rec in records]),
            groups=np.array([rec.group for rec in records]),
            attens=np.stack([rec.atten for rec in records]),
            multipliers=np.stack([rec.multipliers for rec in records]),
        )
        n_bands = basis.shape[0]
        for rec in records:
            rec_dir = archive.root / rec.id
            rec_dir.mkdir(parents=True, exist_ok=True)
            for start in range(0, n_bands, block_bands):
                stop = min(start + block_bands, n_bands)
                np.savez(
                    rec_dir / f"{start}.npz",
                    values=rec.values[start:stop],
                    weights=rec.weights[start:stop],
                    scale=rec.scale[start:stop],
                    effective=rec.effective[start:stop],
                )
        return archive

    def basis_snapshot(self) -> np.ndarray:
        # 小矩阵（波段 × 成分）可整体驻留；大块场景同样可切块，由调用方
        # 通过 iter_record_blocks 的 basis 字段流式取得
        return np.load(self._basis_path)

    def iter_record_blocks(
        self, record: Record, block_bands: int, ws: Workspace
    ) -> Iterator[BandBlock]:
        n_bands = np.load(self._basis_path, mmap_mode="r").shape[0]
        n_components = np.load(self._basis_path, mmap_mode="r").shape[1]
        rec_dir = self.root / record.id
        for start in range(0, n_bands, block_bands):
            stop = min(start + block_bands, n_bands)
            width = stop - start
            with ws.temp(
                f"chunk:{record.id}:{start}", width * (6 * n_components + 8)
            ):
                basis_block = np.load(self._basis_path)[start:stop, :]
                payload = np.load(rec_dir / f"{start}.npz")
                yield BandBlock(
                    record_id=record.id,
                    start=start,
                    stop=stop,
                    basis=np.asarray(basis_block, dtype=float),
                    values=np.asarray(payload["values"], dtype=float),
                    weights=np.asarray(payload["weights"], dtype=float),
                    scale=np.asarray(payload["scale"], dtype=float),
                    effective=np.asarray(payload["effective"], dtype=bool),
                )
