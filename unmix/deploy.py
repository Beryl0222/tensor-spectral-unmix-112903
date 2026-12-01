"""发布（分拣线部署）资格判定。

规则（交换格式）：

1. 消费波段优先取 ``consume_by_record[观测]``，缺项回退全局 ``consume``；
2. 消费波段必须在该观测的**有效**波段内（正权重、未消光、衰减非零）；
3. 同一候选集（拟合允许集）在每个有效消费波段上的预测区间宽度不得超过
   ``prediction_atol``；
4. 有效消费波段上的真实加权 L2 残差不得超过 ``residual_tol``；
5. 某次消费波段全灭（没有一个有效）时，该次观测没有部署资格。

允许集多解不影响交付：只要预测范围与真实残差都有足够证据，观测仍合格。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fit import FitResult, normal_matrices
from .levelset import prediction_extreme
from .model import FitCase


@dataclass
class BandVerdict:
    band: str
    index: int
    predicted: float
    lower: float
    upper: float
    width: float
    observed: float
    residual: float
    weighted_residual: float
    within_width: bool
    effective: bool


@dataclass
class DeploymentVerdict:
    record_id: str
    group: str
    eligible: bool
    reasons: list[str]
    bands: list[BandVerdict] = field(default_factory=list)
    weighted_l2: float = 0.0
    residual_tol: float = 0.0
    consume_requested: list[str] = field(default_factory=list)
    effective_consume: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        def safe(value: float) -> float | None:
            return None if not np.isfinite(value) else float(value)

        return {
            "record_id": self.record_id,
            "group": self.group,
            "eligible": self.eligible,
            "reasons": self.reasons,
            "weighted_l2": safe(self.weighted_l2),
            "residual_tol": self.residual_tol,
            "consume_requested": self.consume_requested,
            "effective_consume": self.effective_consume,
            "bands": [
                {
                    "band": bv.band,
                    "effective": bv.effective,
                    "predicted": safe(bv.predicted),
                    "interval": [safe(bv.lower), safe(bv.upper)],
                    "width": safe(bv.width),
                    "within_width": bv.within_width,
                    "observed": safe(bv.observed),
                    "residual": safe(bv.residual),
                    "weighted_residual": safe(bv.weighted_residual),
                }
                for bv in self.bands
            ],
        }


def evaluate_deployment(
    case: FitCase,
    result: FitResult,
    record_id: str,
) -> DeploymentVerdict:
    """评估单次观测在当前拟合证据下的部署资格。"""
    rec = case.record(record_id)
    group = rec.group
    group_fit = result.group(group)
    requested = case.consume_bands(record_id)
    band_pos = {band: i for i, band in enumerate(case.band_ids)}

    H, f, _ = normal_matrices(case, group)
    lo, hi, total = case.mins[group], case.maxs[group], case.sums[group]

    reasons: list[str] = []
    bands: list[BandVerdict] = []
    effective_idx: list[int] = []

    for band in requested:
        i = band_pos[band]
        effective = bool(rec.effective[i])
        if not effective:
            bands.append(
                BandVerdict(
                    band=band,
                    index=i,
                    predicted=float("nan"),
                    lower=float("nan"),
                    upper=float("nan"),
                    width=float("inf"),
                    observed=float(rec.values[i]),
                    residual=float("nan"),
                    weighted_residual=float("nan"),
                    within_width=False,
                    effective=False,
                )
            )
            continue
        effective_idx.append(i)
        vector = rec.scale[i] * case.basis[i, :]
        lower, upper = prediction_extreme(
            vector,
            H,
            f,
            lo,
            hi,
            total,
            best_loss=group_fit.loss,
            allowance=case.fit_allowance,
            best_x=group_fit.x,
        )
        predicted = float(vector @ group_fit.x)
        observed = float(rec.values[i])
        residual = observed - predicted
        weighted_residual = float(rec.weights[i]) * residual * residual
        width = upper - lower
        bands.append(
            BandVerdict(
                band=band,
                index=i,
                predicted=predicted,
                lower=lower,
                upper=upper,
                width=width,
                observed=observed,
                residual=residual,
                weighted_residual=weighted_residual,
                within_width=width <= case.prediction_atol + 1e-12,
                effective=True,
            )
        )

    if not effective_idx:
        reasons.append("consume-bands-all-inactive")
    else:
        too_wide = [bv.band for bv in bands if bv.effective and not bv.within_width]
        if too_wide:
            reasons.append("prediction-interval-too-wide:" + ",".join(too_wide))

    if effective_idx:
        weighted_l2 = float(
            np.sqrt(sum(bv.weighted_residual for bv in bands if bv.effective))
        )
    else:
        weighted_l2 = float("inf")
    if effective_idx and weighted_l2 > case.residual_tol + 1e-12:
        reasons.append(
            f"weighted-l2 {weighted_l2:.6g} > residual_tol {case.residual_tol:.6g}"
        )

    return DeploymentVerdict(
        record_id=record_id,
        group=group,
        eligible=not reasons,
        reasons=reasons,
        bands=bands,
        weighted_l2=weighted_l2,
        residual_tol=case.residual_tol,
        consume_requested=requested,
        effective_consume=[case.band_ids[i] for i in effective_idx],
    )


def evaluate_all(case: FitCase, result: FitResult) -> list[DeploymentVerdict]:
    """评估本次拟合涉及的全部观测。"""
    return [evaluate_deployment(case, result, rec.id) for rec in case.records]
