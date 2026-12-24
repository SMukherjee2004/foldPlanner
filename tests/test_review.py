"""Regression cases from the independent review."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from ortools.sat.python import cp_model as cp

from foldplanner import EvaluationPlan as Plan
from foldplanner import Rule, audit_splits
from foldplanner.reporting import render


def test_syntax_and_exports():
    for source in Path("src/foldplanner").glob("*.py"):
        ast.parse(source.read_text(encoding="utf8"), feature_version=(3, 10))


def test_backend_error(monkeypatch):
    p = Plan.from_arrays([1, 2], [0, 1], 2)
    monkeypatch.setattr(cp.CpModel, "validate", lambda model: "broken")
    r = p.solve(strategy="exact")
    assert r.status == "SOLVER_ERROR" and not r.assignment


def test_interrupt(monkeypatch):
    def interrupt(solver, model):
        raise KeyboardInterrupt

    monkeypatch.setattr(cp.CpSolver, "solve", interrupt)
    assert Plan.from_arrays([1, 2], [0, 1], 2).solve(strategy="exact").status == "UNKNOWN"


def test_cap():
    p = Plan.from_arrays([1, 2], [0, 1], 600001, checks=False)
    assert p.solve().status == "UNKNOWN"


def test_numeric_serialization():
    p = Plan.from_arrays(np.array([1, 2] * 3), range(6), 2)
    p.require_min_groups(label=np.int64(1), minimum=np.int64(2))
    r = p.analyze(relax={"validation_groups:1": [1]})
    assert json.loads(render(r, "json"))["recommendations"][0]["verified"]


def test_auditor_does_not_reuse_model_bounds(monkeypatch):
    monkeypatch.setattr(Rule, "bounds", lambda *args: (0, 100))
    y = [1] * 5
    a = audit_splits(
        [([0, 1], [2, 3, 4]), ([2, 3, 4], [0, 1])], y, range(5), [Rule("size_tolerance", 0)]
    )
    assert not a.valid and a.metrics["max_size_deviation"] == 0.2
    assert a.folds[0]["validation"]["size"] == 3


def test_missing_class_and_multilabel():
    p = Plan.from_arrays([1, 1, 1, 1], range(4), 2, classes=[1, 2]).require_class_coverage()
    assert p.solve().status == "INFEASIBLE"
    q = Plan.from_arrays([[1, 1], [1, 0], [0, 0], [0, 1]], range(4), 2)
    assert q.solve().audit.folds[0]["js"] is None


def test_invalid_shape_and_metadata():
    with pytest.raises(ValueError):
        Plan.from_arrays(np.ones((2, 2, 1)), range(2), 2)
    with pytest.raises(ValueError):
        Plan.from_arrays([[1, 1], [0, 0]], range(2), 2, classes=[1])
    with pytest.raises(ValueError):
        audit_splits([], [1], [2], n_splits=2, required_metadata=["unknown"])
    p = Plan.from_arrays([1, 2], [1, 2], 2)
    with pytest.raises(ValueError):
        audit_splits([], [1, 2], [2, 1], p)


def test_edit_proof_boundary():
    p = (
        Plan.from_arrays([1] * 7, range(7), 5)
        .require_min_groups(1, 2)
        .require_min_samples(1, 2, "training")
    )
    r = p.analyze(
        relax={"n_splits": [3], "validation_groups:1": [1]},
        costs={"validation_groups:1": 2},
        mode="lex",
        max_candidates=1,
    )
    assert r.search["remaining"] == 2 and not r.recommendations[0].minimum
    assert r.recommendations[0].solution.requirements[1] == p.rules[1]
    assert p.rules[0].value == 2 and r.recommendations[0].solution.audit.valid
    with pytest.raises(ValueError):
        p.analyze(relax={"n_splits": [3] * 50001}, shrink=False)
