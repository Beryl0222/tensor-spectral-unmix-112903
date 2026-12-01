"""复测项目：同一项目下的拟合、发布、伴随与溯源。

操作员更换照明或底谱后从同一个项目发起复测；项目账本保留每轮判断所依据
的观测/照明/底谱/约束摘要，因此可以查清：

* 哪些旧判断来自当时的观测（provenance 摘要 + 轮次快照）；
* 当前哪些训练方向仍有证据（每轮伴随请求的 claimable 状态）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .adjoint import AdjointResponse, adjoint_request
from .deploy import DeploymentVerdict, evaluate_all
from .fit import FitResult, fit_case
from .model import FitCase, bundle_to_cases, digest_bundle, load_bundle


@dataclass
class ProjectRound:
    round_id: str
    note: str
    fit_id: str
    light_id: str
    digests: dict[str, Any]
    fit_summary: dict[str, Any]
    deployments: list[dict[str, Any]]
    derivatives: list[dict[str, Any]]
    intervals: dict[str, list[dict[str, Any]]]


@dataclass
class ProjectLedger:
    project_id: str
    rounds: list[ProjectRound] = field(default_factory=list)

    @classmethod
    def create(cls, project_id: str) -> "ProjectLedger":
        return cls(project_id=project_id)

    def run_bundle(
        self,
        bundle: dict[str, Any],
        *,
        round_id: str,
        note: str = "",
        derivative_requests: list[dict[str, Any]] | None = None,
    ) -> list[ProjectRound]:
        """对一个交换包快照执行全部拟合请求并登记一轮（或多轮）结果。"""
        digests = digest_bundle(bundle)
        cases = bundle_to_cases(bundle)
        derivative_requests = derivative_requests or bundle.get(
            "derivative_requests", []
        )
        requests_by_fit: dict[str, list[dict[str, Any]]] = {}
        for req in derivative_requests:
            requests_by_fit.setdefault(req["fit"], []).append(req)

        new_rounds: list[ProjectRound] = []
        for case in cases:
            result = fit_case(case)
            deployments = [
                verdict.as_dict()
                for verdict in evaluate_all(case, result)
            ]
            derivatives = [
                adjoint_request(req, case, result).as_dict()
                for req in requests_by_fit.get(case.fit_id, [])
            ]
            intervals = {
                group: [
                    {
                        "component": iv.component,
                        "lower": iv.lower,
                        "upper": iv.upper,
                        "width": iv.width,
                        "distinguishable": iv.distinguishable,
                    }
                    for iv in result.groups[group].intervals
                ]
                for group in case.groups
            }
            fit_summary = {
                "fit_id": result.fit_id,
                "light_id": result.light_id,
                "workspace_peak": result.workspace_peak,
                "workspace_cells": result.workspace_cells,
                "block_plan": result.block_plan.describe(),
                "effective_bands": result.effective_bands,
                "dead_records": result.dead_records,
                "losses": {
                    group: result.groups[group].loss for group in case.groups
                },
                "mixtures": {
                    group: np.asarray(result.groups[group].x).tolist()
                    for group in case.groups
                },
            }
            round_entry = ProjectRound(
                round_id=round_id,
                note=note,
                fit_id=case.fit_id,
                light_id=case.light_id,
                digests={
                    "basis": digests["basis"],
                    "light": digests["light"][case.light_id],
                    "ranges": {
                        g: digests["ranges"][g] for g in case.groups
                    },
                    "records": {
                        rid: digest
                        for rid, digest in digests["records"].items()
                        if rid in {r.id for r in case.records}
                    },
                },
                fit_summary=fit_summary,
                deployments=deployments,
                derivatives=derivatives,
                intervals=intervals,
            )
            self.rounds.append(round_entry)
            new_rounds.append(round_entry)
        return new_rounds

    def run_bundle_file(
        self,
        path: str | Path,
        *,
        round_id: str,
        note: str = "",
    ) -> list[ProjectRound]:
        return self.run_bundle(
            load_bundle(path), round_id=round_id, note=note
        )

    # ---- 溯源查询 -----------------------------------------------------

    def rounds_for_light(self, light_id: str) -> list[ProjectRound]:
        return [r for r in self.rounds if r.light_id == light_id]

    def rounds_using_digest(self, digest: str) -> list[ProjectRound]:
        """找出引用了某个底谱/照明摘要的所有轮次。"""
        out = []
        for rnd in self.rounds:
            if rnd.digests["basis"] == digest or rnd.digests["light"] == digest:
                out.append(rnd)
            elif digest in rnd.digests["records"].values():
                out.append(rnd)
            elif digest in rnd.digests["ranges"].values():
                out.append(rnd)
        return out

    def evidence_status(self) -> dict[str, Any]:
        """当前每轮仍有证据的训练方向与可交付观测。"""
        return {
            rnd.fit_id: {
                "round_id": rnd.round_id,
                "light_id": rnd.light_id,
                "claimable_derivatives": [
                    d["request_id"]
                    for d in rnd.derivatives
                    if d["claimable"]
                ],
                "unclaimable_derivatives": [
                    {
                        "request_id": d["request_id"],
                        "reasons": d["reasons"],
                    }
                    for d in rnd.derivatives
                    if not d["claimable"]
                ],
                "eligible_records": [
                    d["record_id"]
                    for d in rnd.deployments
                    if d["eligible"]
                ],
                "ineligible_records": [
                    {
                        "record_id": d["record_id"],
                        "reasons": d["reasons"],
                    }
                    for d in rnd.deployments
                    if not d["eligible"]
                ],
            }
            for rnd in self.rounds
        }

    def compare_rounds(
        self, first_round: str, second_round: str
    ) -> dict[str, Any]:
        """对比两轮（典型：改照明前后）判断差异。"""
        a = [r for r in self.rounds if r.round_id == first_round]
        b = [r for r in self.rounds if r.round_id == second_round]
        if not a or not b:
            raise KeyError("指定轮次不存在")

        def index(rounds: list[ProjectRound]) -> dict[tuple[str, str], Any]:
            table: dict[tuple[str, str], Any] = {}
            for rnd in rounds:
                for d in rnd.deployments:
                    table[(rnd.fit_id, d["record_id"])] = d
                for dr in rnd.derivatives:
                    table[(rnd.fit_id, dr["request_id"])] = dr
            return table

        ia, ib = index(a), index(b)
        changed: list[dict[str, Any]] = []
        for key in sorted(set(ia) | set(ib)):
            if key not in ia or key not in ib:
                changed.append({"key": list(key), "status": "added-or-removed"})
                continue
            left, right = ia[key], ib[key]
            if "eligible" in left:
                if left["eligible"] != right["eligible"]:
                    changed.append(
                        {
                            "key": list(key),
                            "status": "deployment-eligibility-changed",
                            "from": left["eligible"],
                            "to": right["eligible"],
                            "reasons": right["reasons"],
                        }
                    )
            elif left["claimable"] != right["claimable"]:
                changed.append(
                    {
                        "key": list(key),
                        "status": "claimability-changed",
                        "from": left["claimable"],
                        "to": right["claimable"],
                        "reasons": right["reasons"],
                    }
                )
        return {
            "left_round": first_round,
            "right_round": second_round,
            "changes": changed,
        }

    # ---- 持久化 -------------------------------------------------------

    def save(self, path: str | Path) -> None:
        payload = {
            "project_id": self.project_id,
            "rounds": [rnd.__dict__ for rnd in self.rounds],
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "ProjectLedger":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        ledger = cls.create(payload["project_id"])
        for item in payload["rounds"]:
            ledger.rounds.append(ProjectRound(**item))
        return ledger
