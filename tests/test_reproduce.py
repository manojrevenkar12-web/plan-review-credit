import json

from prc.lab import study


def _fake_rerun(monkeypatch, nudge):
    dev = json.loads((study.RESULTS / "dev.json").read_text())
    world = next(w for w in dev["worlds"] if w["seed"] == 1)["designs"]
    monkeypatch.setattr(study, "all_designs", lambda: {name: None for name in world})

    def run_design(seed, name):
        metrics = dict(world[name])
        if name == "platform":
            metrics["automation"] = metrics["automation"] + nudge
        return {"design": name, "metrics": metrics}

    monkeypatch.setattr(study, "run_design", run_design)


def test_other_cpu_reports_moves_without_failing(monkeypatch):
    _fake_rerun(monkeypatch, 0.05)
    fails, report = study.reproduce(1, 0.02)
    assert fails == []
    assert any(line.startswith("| platform.automation |") for line in report)
    assert any("credit_finds_culprit" in line for line in report)


def test_strict_fails_on_a_moved_metric(monkeypatch):
    _fake_rerun(monkeypatch, 0.05)
    fails, _ = study.reproduce(1, 0.02, strict=True)
    assert fails == [f for f in fails if f.startswith("platform.automation")] and len(fails) == 1


def test_identical_rerun_passes_strict(monkeypatch):
    _fake_rerun(monkeypatch, 0.0)
    fails, report = study.reproduce(1, 0.02, strict=True)
    assert fails == [] and not any(line.endswith("| yes |") for line in report)
