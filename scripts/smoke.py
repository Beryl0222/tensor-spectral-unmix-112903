import numpy as np

from unmix.model import load_bundle, bundle_to_cases
from unmix.fit import fit_case
from unmix.deploy import evaluate_all
from unmix.adjoint import adjoint_request

bundle = load_bundle("inputs/exchange.json")
cases = bundle_to_cases(bundle)
for case in cases:
    res = fit_case(case)
    print(
        "FIT",
        case.fit_id,
        case.light_id,
        "peak",
        res.workspace_peak,
        "/",
        case.workspace_cells,
        "dead",
        res.dead_records,
    )
    for g, gf in res.groups.items():
        print(" group", g, "x=", np.round(gf.x, 4), "loss", round(gf.loss, 6), "eff", gf.n_effective_bands)
        for iv in gf.intervals:
            print("    ", iv.component, np.round(iv.lower, 4), np.round(iv.upper, 4), "width", round(iv.width, 5), iv.distinguishable)
    for v in evaluate_all(case, res):
        print(
            " deploy",
            v.record_id,
            "eligible",
            v.eligible,
            v.reasons,
            "wl2=",
            round(v.weighted_l2, 5),
            "eff",
            v.effective_consume,
        )
        for bv in v.bands:
            print(
                "    band",
                bv.band,
                "eff",
                bv.effective,
                "width",
                None if np.isinf(bv.width) else round(bv.width, 5),
                "pred",
                None if np.isnan(bv.predicted) else round(bv.predicted, 4),
            )
    for req in [r for r in bundle["derivative_requests"] if r["fit"] == case.fit_id]:
        r = adjoint_request(req, case, res)
        print(" deriv", r.request_id, "claimable", r.claimable, r.reasons, "span", round(r.nullspace_span, 6), round(r.weak_span, 6))
        if r.observations:
            print("   obs", {k: np.round(v, 4).tolist() for k, v in r.observations.items()})
        if r.basis is not None:
            print("   basis", np.round(r.basis, 4).tolist())
