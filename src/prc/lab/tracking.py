"""Log the study to MLflow: one run per design, metrics averaged over worlds."""

from __future__ import annotations

import json

from ..world.plans import ROOT


def log_results(experiment: str = "plan-review-credit") -> None:
    import mlflow

    for name in ("dev", "heldout"):
        path = ROOT / "results" / f"{name}.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        mlflow.set_experiment(experiment)
        for design, metrics in res["summary"].items():
            with mlflow.start_run(run_name=f"{name}-{design}"):
                mlflow.log_params({"split": name, "design": design, "seeds": ",".join(map(str, res["seeds"]))})
                mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
