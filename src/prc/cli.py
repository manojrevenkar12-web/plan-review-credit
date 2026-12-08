"""python -m prc.cli dev | heldout [--force REASON] | readme | track | train | review FILE"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(prog="prc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev", help="run every design on the dev worlds")
    h = sub.add_parser("heldout", help="run the held-out worlds once, against configs/claims.json")
    h.add_argument("--force", default=None, help="reason for a second run; it is logged")
    sub.add_parser("readme", help="regenerate README.md, docs/cases and the console data from results/")
    sub.add_parser("track", help="log results to MLflow")
    rp = sub.add_parser("reproduce", help="rerun one dev world and compare it with results/dev.json")
    rp.add_argument("--seed", type=int, default=1)
    rp.add_argument("--tol", type=float, default=0.02, help="largest allowed difference on any rate metric")
    t = sub.add_parser("train", help="train the service bundle on a synthetic labelled set")
    t.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "dev":
        from .lab.study import run_dev

        print(f"dev hash {run_dev()['hash']}")
    elif a.cmd == "heldout":
        from .lab.study import run_heldout

        out = run_heldout(a.force)
        print(f"{sum(c['held'] for c in out['claims'])}/{len(out['claims'])} claims held")
    elif a.cmd == "readme":
        from .lab.report import render

        render()
    elif a.cmd == "track":
        from .lab.tracking import log_results

        log_results()
    elif a.cmd == "reproduce":
        from .lab.study import reproduce

        bad = reproduce(a.seed, a.tol)
        if bad:
            print("\n".join(bad))
            raise SystemExit(1)
        print(f"world {a.seed} reproduces within {a.tol}")
    elif a.cmd == "train":
        from .service.bundle import train_bundle

        print(json.dumps(train_bundle(a.seed), indent=1))


if __name__ == "__main__":
    main()
