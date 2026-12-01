"""命令行入口：从交换包发起复测项目并输出 JSON 报告。

示例::

    python -m unmix.cli run inputs/exchange.json --project line-a \
        --round baseline --note "白光基线" --ledger ledger.json
    python -m unmix.cli evidence --ledger ledger.json
    python -m unmix.cli compare baseline rescan --ledger ledger.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .model import load_bundle
from .project import ProjectLedger


def _print(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多光源分块解混复测项目")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="对交换包执行一轮复测")
    run_p.add_argument("bundle", type=Path)
    run_p.add_argument("--project", required=True)
    run_p.add_argument("--round", required=True)
    run_p.add_argument("--note", default="")
    run_p.add_argument("--ledger", type=Path, default=None)

    ev_p = sub.add_parser("evidence", help="列出各轮仍有证据的方向")
    ev_p.add_argument("--ledger", type=Path, required=True)

    cmp_p = sub.add_parser("compare", help="对比两轮判断差异")
    cmp_p.add_argument("left")
    cmp_p.add_argument("right")
    cmp_p.add_argument("--ledger", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "run":
        ledger_path = args.ledger or Path(f"{args.project}.ledger.json")
        ledger = (
            ProjectLedger.load(ledger_path)
            if ledger_path.exists()
            else ProjectLedger.create(args.project)
        )
        bundle = load_bundle(args.bundle)
        rounds = ledger.run_bundle(
            bundle, round_id=args.round, note=args.note
        )
        ledger.save(ledger_path)
        _print(
            {
                "project": args.project,
                "ledger": str(ledger_path),
                "rounds": [
                    {
                        "fit_id": r.fit_id,
                        "light_id": r.light_id,
                        "fit_summary": r.fit_summary,
                        "deployments": r.deployments,
                        "derivatives": r.derivatives,
                        "intervals": r.intervals,
                        "digests": r.digests,
                    }
                    for r in rounds
                ],
            }
        )
        return 0

    if args.command == "evidence":
        ledger = ProjectLedger.load(args.ledger)
        _print(ledger.evidence_status())
        return 0

    if args.command == "compare":
        ledger = ProjectLedger.load(args.ledger)
        _print(ledger.compare_rounds(args.left, args.right))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
