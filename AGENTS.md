# AGENTS.md

Rules for anyone (person or agent) changing this repository.

## Invariants

1. **Same plans for every design.** `make_world(seed)` is a pure function of the seed. Every design
   sees the same submissions in the same order, and the same starting models (cached per seed).
2. **Truth stays in the lab.** Pipelines read the plan image and the declared drafting style. Only
   `credit/`, `lab/evaluate.py`, oracle runs in `pipeline.analyse(..., oracle=...)` and the label
   helpers in `lab/simulate.py` (which stand in for a reviewer's corrections) read `plan.mask`,
   `plan.rooms`, `plan.doors` or `plan.facts`.
3. **The rule engine is exact.** `rules/engine.py` never guesses and has no learned parts. Every
   judgement call is upstream of it, in a component that can be swapped for its oracle.
4. **Credit is counterfactual.** Blame is the Shapley value of swapping components for the truth
   (`credit/shapley.py`). Do not add heuristics that name a culprit without a counterfactual run.
5. **Held-out runs once.** `python -m prc.cli heldout` refuses a second run without `--force "<reason>"`.
   Claims in `configs/claims.json` are committed before that run and never edited after it.
6. **Results are generated.** `results/*.json`, `README.md`, `docs/cases/*.png` and
   `web/public/data/report.json` come from the CLI. Edit `docs/README.template.md`, not `README.md`.
7. **Deterministic training.** One thread, fixed seeds, `torch.use_deterministic_algorithms(True)`.
   Dev results reproduce byte for byte on one machine (`reproduce --strict`). Across CPUs they may
   not; CI retrains world 1, fails only on a broken pipeline and reports the drift. Never widen a
   tolerance to make a number match.
8. **Say what is simulated.** Any new mechanic gets a line in the README's limits section.

## Commands

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests && ruff format --check src tests
cd src && python -m prc.cli dev        # every design on the dev worlds
cd src && python -m prc.cli readme     # README, case images, console data
uvicorn prc.service.app:create_app --factory --port 8080 --app-dir src
```
