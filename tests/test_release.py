"""Regression tests for split validation, replay and solver evidence."""

import json

import pytest
from ortools.sat.python import cp_model as cp

import foldplanner as fp
from foldplanner.artifacts import digest
from foldplanner.cli import main

Y = [1, 0] * 2
G = [1, 1, 2, 2]
PAIRS = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
IDS = [1, "1", True, "π"]


def test_mixed_indices_and_changed_representation():
    assert not fp.audit_splits([([2, 3], [0, True]), PAIRS[1]], Y, G).valid
    with pytest.raises(ValueError):
        fp.audit_splits(PAIRS, [[1, 0], [0, 1]] * 2, G, fp.plan(Y, G, 2))


@pytest.mark.parametrize(
    "field,value",
    [
        ("original_k", 2),
        ("original_rules", []),
        ("requirements", []),
        ("protected", []),
        ("verified", False),
        ("multilabel", 0),
        ("history.changes", []),
        ("history.original_k", 2),
        ("history.menu", {}),
        ("history.cost", ["9"]),
        ("history.priorities", {"n_splits": 3}),
        ("history.original_status", "FEASIBLE"),
        ("settings", None),
    ],
)
def test_inconsistent_history(tmp_path, field, value):
    path = tmp_path / "folds.json"
    plan = fp.plan(Y, G, 3, min_groups_per_class=1)
    plan.analyze(allowed_folds=[2], mode="weighted").select(0).save(path, sample_ids=IDS)
    obj = fp.load_evaluation(path)
    del obj["sha256"]
    if "." in field:
        obj["history"][field.split(".")[1]] = value
    else:
        obj[field] = value
    obj["sha256"] = digest(obj)
    with pytest.raises(ValueError):
        fp.verify(obj, Y, G, sample_ids=IDS)


def test_class_types_and_partial_identity(tmp_path):
    path = tmp_path / "folds.json"
    fp.plan(Y, G, 2).solve().save(path)
    with pytest.raises(ValueError):
        fp.verify(path, Y, G, classes=[True, 0])
    checked = fp.verify(path, Y, G)
    assert not checked.valid and checked.policy_valid and checked.assurance == "partial"
    assert len(list(checked.split())) == 2


@pytest.mark.parametrize("fmt", ["text", "md", "json", "html"])
def test_replay_summary(tmp_path, fmt, capsys):
    data = tmp_path / "rows.csv"
    data.write_text("y,g\n1,a\n0,a\n1,b\n0,b\n")
    path = tmp_path / "folds.json"
    args = [str(data), "--target", "y", "--group", "g", "--folds", "2"]
    assert main(["solve", *args, "--output", str(path), "-q"]) == 0
    audit = ["audit", *args, "--splits", str(path), "--format", fmt]
    for flags, expected in [([], 0), (["--min-groups-per-class", "2"], 5), ([], 5)]:
        if not flags and expected == 5:
            path.write_text(
                json.dumps({"schema": "foldplanner/1", "assignment": [0, 0, 1, 1], "n_splits": 2})
            )
        assert main([*audit, *flags]) == expected
        text = capsys.readouterr().out
        if fmt == "json":
            report = json.loads(text)
            assert not report["valid"] and report["metrics"]["selected_policy_valid"]
        else:
            assert "Reuse the checked indices." not in text and "Audit PASS" not in text


def test_duplicate_config(tmp_path):
    data = tmp_path / "rows.csv"
    data.write_text("y,g\n1,a\n0,a\n1,b\n0,b\n")
    path = tmp_path / "config.json"
    path.write_text('{"folds":3,"folds":2}')
    assert main(["solve", str(data), "--target", "y", "--group", "g", "--config", str(path)]) == 2


def test_frozen_repair_policy():
    choices = [[1, 3], [1, 3]]
    p = fp.plan([1] * 5, range(5), 2).require("groups", [2, 2])
    r = p.analyze(relax={"groups": choices}, mode="weighted")
    choices[0][1] = 2
    assert r.select(0).history["menu"] == {"groups": [[1, 3]]}
    assert len(r.recommendations) == 1


@pytest.mark.parametrize("error", ["invalid", "exception"])
def test_preserve_witness(monkeypatch, error):
    def fail(*args):
        raise RuntimeError("backend failure")

    if error == "invalid":
        monkeypatch.setattr(cp.CpModel, "validate", lambda model: "invalid")
    else:
        monkeypatch.setattr(cp.CpSolver, "solve", fail)
    r = fp.plan(Y, G, 2).solve(optimize=True)
    assert r.status == "FEASIBLE" and r.audit.valid and r.limit and r.stats["solver_error"]


def test_multiple_selected_folds(monkeypatch):
    values = iter([1, 0, 1, 1])
    monkeypatch.setattr(cp.CpSolver, "value", lambda solver, v: next(values))
    with pytest.raises(RuntimeError, match="one fold"):
        fp.plan(Y, G, 2).solve(strategy="exact")
