# SKILLS.md

## Add a rule to the code
Add it to `configs/code.json` (a `kind` the engine knows, a value and a tolerance), or add a new
`kind` branch in `src/prc/rules/engine.py` with a test in `tests/test_rules.py`. Check the rule fails
on some generated plans (`tests/test_world.py::test_a_mix_of_verdicts`). Rerun the dev study.

## Add a component
Give it an oracle in `pipeline.analyse` (what the truth would hand downstream), add its name to
`COMPONENTS`, a label type and cost in `configs/lab.json`, and a retraining step in
`lab/simulate.py`. Credit assignment picks it up; 2^n oracle runs per wrong plan.

## Add a design or ablation
Add an entry to `configs/designs.json` (fields of `DesignConfig` in `src/prc/lab/simulate.py`), a
label in `LABEL` in `src/prc/lab/report.py`, then `cd src && python -m prc.cli dev`.

## Change the plans
Edit `configs/world.json` or `src/prc/world/plans.py`. This invalidates the cached starting models
(the cache key hashes both) and the held-out run: rerun it only with `--force "<reason>"`, logged in
`docs/HELDOUT_LOG.md`.

## Serve a model
`cd src && python -m prc.cli train` writes `models/bundle.pt`; the API loads it at start. Style B
stays in shadow mode (`configs/service.json`, `known_styles`) until it is calibrated.

## Regenerate README and console data
`cd src && python -m prc.cli readme`, then `cd web && npm run build`; screenshots with
`python docs/screenshots/shoot.py` while `npx vite preview --port 4343` runs in `web/`.
