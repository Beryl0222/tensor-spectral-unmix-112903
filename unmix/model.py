"""交换包解析与问题建模。

对应交换格式（``交换格式.md``）：底谱行是物理波段、列是物料成分；每次观测
在有效波段上给出加权半平方残差；照明版用逐观测、逐波段倍数描述，倍数为 0
即该波段消光，不提供辨别力。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _as_float_array(rows: Any, name: str) -> np.ndarray:
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} 必须是二维数组，实际维数 {arr.ndim}")
    return arr


def effective_mask(
    weights: np.ndarray, multipliers: np.ndarray, atten: np.ndarray
) -> np.ndarray:
    """有效波段：权重为正、未消光、衰减非零（零衰减使预测恒为零）。"""
    return (
        (np.asarray(weights) > 0.0)
        & (np.asarray(multipliers) > 0.0)
        & (np.asarray(atten) != 0.0)
    )


@dataclass(frozen=True)
class Record:
    """同一台架的一次观测。"""

    id: str
    group: str
    values: np.ndarray
    weights: np.ndarray
    atten: np.ndarray
    multipliers: np.ndarray
    effective: np.ndarray

    @property
    def scale(self) -> np.ndarray:
        """预测行的整体缩放：``atten * 照明倍数``。"""
        return self.atten * self.multipliers

    def design_row(self, basis: np.ndarray) -> np.ndarray:
        """有效波段上的设计矩阵行 ``scale * basis``。"""
        return self.scale[:, None] * basis

    def data_vector(self) -> np.ndarray:
        """有效波段上的右端项。"""
        return self.values


@dataclass
class FitCase:
    """一次拟合请求（照明版 + 若干共享配比组）的完整描述。"""

    fit_id: str
    light_id: str
    groups: list[str]
    records: list[Record]
    basis: np.ndarray
    band_ids: list[str]
    specs: list[str]
    mins: dict[str, np.ndarray]
    maxs: dict[str, np.ndarray]
    sums: dict[str, float]
    component_tol: float
    residual_tol: float
    fit_allowance: float
    prediction_atol: float
    workspace_cells: int
    consume: list[str]
    consume_by_record: dict[str, list[str]]
    record_digest: dict[str, str]
    light_digest: str
    basis_digest: str
    range_digest: dict[str, str]

    @property
    def n_bands(self) -> int:
        return self.basis.shape[0]

    @property
    def n_components(self) -> int:
        return self.basis.shape[1]

    def record(self, record_id: str) -> Record:
        for rec in self.records:
            if rec.id == record_id:
                return rec
        raise KeyError(f"本拟合中不存在观测 {record_id}")

    def group_records(self, group: str) -> list[Record]:
        return [rec for rec in self.records if rec.group == group]

    def consume_bands(self, record_id: str) -> list[str]:
        """发布消费波段：优先 ``consume_by_record``，缺项回退 ``consume``。"""
        return list(
            self.consume_by_record.get(record_id, self.consume)
        )

    def effective_consume_mask(self, record_id: str) -> np.ndarray:
        """该观测在消费波段上的有效掩码（bool，长度为波段数）。"""
        band_pos = {band: i for i, band in enumerate(self.band_ids)}
        mask = np.zeros(self.n_bands, dtype=bool)
        for band in self.consume_bands(record_id):
            if band not in band_pos:
                raise KeyError(f"未知消费波段 {band}")
            mask[band_pos[band]] = True
        rec = self.record(record_id)
        return mask & rec.effective


def load_bundle(path: str | Path) -> dict[str, Any]:
    """读取离线交换包（JSON）。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _canonical_digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def digest_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """计算交换包各部分的溯源摘要（照明、身份与成分约束的当时快照）。"""
    return {
        "basis": _canonical_digest(bundle["basis"]),
        "band_ids": _canonical_digest(bundle["band_ids"]),
        "specs": _canonical_digest(bundle["specs"]),
        "records": {
            rec["id"]: _canonical_digest(
                {k: rec[k] for k in ("id", "share", "values", "weights", "atten")}
            )
            for rec in bundle["records"]
        },
        "light": {
            light["id"]: _canonical_digest(light) for light in bundle["light"]
        },
        "ranges": {
            group: _canonical_digest(spec) for group, spec in bundle["ranges"].items()
        },
    }


def _validate_ranges(bundle: dict[str, Any], n_components: int) -> None:
    for group, spec in bundle["ranges"].items():
        lo = np.asarray(spec["min"], dtype=float)
        hi = np.asarray(spec["max"], dtype=float)
        if lo.shape != (n_components,) or hi.shape != (n_components,):
            raise ValueError(f"组 {group} 的成分区间长度与底谱列数不一致")
        if np.any(lo > hi):
            raise ValueError(f"组 {group} 存在 min > max 的成分")
        total = float(spec["sum"])
        if total < lo.sum() - 1e-12 or total > hi.sum() + 1e-12:
            raise ValueError(f"组 {group} 的总量 {total} 无法被闭区间兑现")
        if np.any(lo < 0.0):
            raise ValueError(f"组 {group} 的成分下界不能为负")


def bundle_to_cases(bundle: dict[str, Any]) -> list[FitCase]:
    """把交换包展开为逐拟合请求的 :class:`FitCase`。

    照明版通过逐观测 ``multipliers`` 作用；未登记的观测/波段倍数取 1。
    只保留出现在拟合请求 ``groups`` 中的观测。
    """
    basis = _as_float_array(bundle["basis"], "basis")
    n_bands, n_components = basis.shape
    band_ids = list(bundle["band_ids"])
    specs = list(bundle["specs"])
    if len(band_ids) != n_bands or len(specs) != n_components:
        raise ValueError("band_ids/specs 与 basis 形状不一致")
    _validate_ranges(bundle, n_components)

    light_map = {light["id"]: light for light in bundle["light"]}
    requested = bundle["requested"]
    digests = digest_bundle(bundle)

    raw_records: dict[str, dict[str, Any]] = {}
    for rec in bundle["records"]:
        if len(rec["values"]) != n_bands or len(rec["weights"]) != n_bands:
            raise ValueError(f"观测 {rec['id']} 的波段长度与 basis 不一致")
        if np.any(np.asarray(rec["weights"]) < 0.0):
            raise ValueError(f"观测 {rec['id']} 存在负权重")
        raw_records[rec["id"]] = rec

    cases: list[FitCase] = []
    for req in bundle["fit_requests"]:
        light = light_map[req["light"]]
        multipliers = light.get("multipliers", {})
        groups = list(req["groups"])
        records: list[Record] = []
        for group in groups:
            if group not in bundle["ranges"]:
                raise KeyError(f"拟合 {req['id']} 引用了未登记的组 {group}")
            for rec in bundle["records"]:
                if rec["share"] != group:
                    continue
                mult = np.asarray(
                    multipliers.get(rec["id"], [1.0] * n_bands), dtype=float
                )
                if mult.shape != (n_bands,):
                    raise ValueError(
                        f"照明 {light['id']} 对 {rec['id']} 的倍数长度错误"
                    )
                if np.any(mult < 0.0):
                    raise ValueError(f"照明倍数不能为负（观测 {rec['id']}）")
                weights = np.asarray(rec["weights"], dtype=float)
                atten = np.asarray(rec["atten"], dtype=float)
                records.append(
                    Record(
                        id=rec["id"],
                        group=group,
                        values=np.asarray(rec["values"], dtype=float),
                        weights=weights,
                        atten=atten,
                        multipliers=mult,
                        effective=effective_mask(weights, mult, atten),
                    )
                )
        if not records:
            raise ValueError(f"拟合 {req['id']} 没有任何观测")

        cases.append(
            FitCase(
                fit_id=req["id"],
                light_id=light["id"],
                groups=groups,
                records=records,
                basis=basis,
                band_ids=band_ids,
                specs=specs,
                mins={
                    g: np.asarray(bundle["ranges"][g]["min"], dtype=float)
                    for g in groups
                },
                maxs={
                    g: np.asarray(bundle["ranges"][g]["max"], dtype=float)
                    for g in groups
                },
                sums={g: float(bundle["ranges"][g]["sum"]) for g in groups},
                component_tol=float(requested["component_tol"]),
                residual_tol=float(requested["residual_tol"]),
                fit_allowance=float(requested["fit_allowance"]),
                prediction_atol=float(requested["prediction_atol"]),
                workspace_cells=int(requested["workspace_cells"]),
                consume=list(requested["consume"]),
                consume_by_record={
                    rid: list(bands)
                    for rid, bands in requested.get("consume_by_record", {}).items()
                },
                record_digest=digests["records"],
                light_digest=digests["light"][light["id"]],
                basis_digest=digests["basis"],
                range_digest={
                    g: digests["ranges"][g] for g in groups
                },
            )
        )
    return cases
