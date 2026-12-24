from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import foldplanner as fp
from foldplanner.cli import main


@settings(max_examples=20, deadline=None, derandomize=True)
@given(st.integers(1, 8), st.integers(1, 6))
def test_exact_boundary(n, m):
    y = ([1] * n + [0] * m) * 2
    g = [0] * (n + m) + [1] * (n + m)
    ratio = Fraction(n, n + m)
    bound = int(ratio * 100)
    pairs = [
        (list(range(n + m)), list(range(n + m, 2 * (n + m)))),
        (list(range(n + m, 2 * (n + m))), list(range(n + m))),
    ]
    for level in (bound, bound + 1):
        p = fp.plan(y, g, 2, min_groups_per_class=1).require("proportions", [level / 100, 1], 1)
        q = (
            fp.EvaluationPlan.from_arrays(y, g, 2)
            .require_min_groups()
            .require("proportions", [level / 100, 1], 1)
        )
        assert p.rules == q.rules
        expected = ratio >= Fraction(level, 100)
        assert fp.audit_splits(pairs, y, g, p).valid == expected
        assert (p.solve().status == "FEASIBLE") == expected


def test_timeout_and_hints(monkeypatch):
    from ortools.sat.python import cp_model as cp

    p = fp.plan([0, 1] * 8, range(16), 2, min_groups_per_class=1)
    solve = cp.CpSolver.solve

    def timeout(s, m):
        s.parameters.max_time_in_seconds = 0
        return solve(s, m)

    monkeypatch.setattr(cp.CpSolver, "solve", timeout)
    r = p.solve(optimize=True)
    assert r.status == "FEASIBLE" and r.limit and r.audit.valid and r.objective is not None
    assert p.solve(strategy="exact").status == "UNKNOWN"
    with pytest.raises(ValueError):
        p.solve(strategy="bad")
    with pytest.raises(ValueError):
        p.solve(strategy="constructive", optimize=True)


def test_artifact_entry(tmp_path):
    groups = [1, 2, 3, 4]
    y = [0, 1, 0, 1]
    path = tmp_path / "x.json"
    fp.plan(y, groups, 2).solve().save(path)
    v = fp.audit(path, y, groups)
    assert v.policy_valid and not v.valid and v.assurance == "partial"
    v.show()
    with pytest.raises(ValueError):
        fp.audit(path, y, groups, n_splits=3)
    with pytest.raises(ValueError):
        fp.audit([([0, True], [2, 3])] * 2, y, groups)
    with pytest.raises(ValueError):
        fp.verify(path, y, groups, alternative=fp.plan(y, groups, 2, links=[(0, 1)]))


def test_cli_repair_and_legacy(tmp_path):
    path = tmp_path / "selected.json"
    assert (
        main(
            [
                "recommend",
                "examples/example.csv",
                "--config",
                "examples/repair.json",
                "--select",
                "0",
                "--output",
                str(path),
            ]
        )
        == 0
    )
    assert fp.load_evaluation(path)["history"]["original_status"] == "INFEASIBLE"
    assert main(["audit", "examples/example.csv", "--splits", str(path)]) == 0
    old = tmp_path / "old.json"
    old.write_text('{"schema":"foldplanner/1","n_splits":2,"assignment":[0,0,1,1]}')
    data = tmp_path / "data.csv"
    data.write_text("y,g\n0,a\n1,a\n0,b\n1,b\n")
    assert main(["audit", str(data), "--group", "g", "--target", "y", "--splits", str(old)]) == 5


def test_insufficient_budget():
    y = [1] * 7
    p = fp.plan(y, range(7), 5, min_groups_per_class=2)
    a = p.analyze(allowed_folds=[4, 3, 2], max_candidates=1, mode="weighted")
    assert not a.recommendations and a.search["remaining"] == 2
    with pytest.raises(ValueError):
        p.analyze(allowed_folds=[3], relax={"n_splits": [3]})
    with pytest.raises(ValueError):
        p.analyze(protected=["absent"])


def test_exact_solver_unnecessary():
    # A triangle needs all three colors if each pair of incident vertices must separate.
    y = [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    p = fp.plan(y, range(3), 2, min_samples_per_class=1)
    assert p.solve(strategy="constructive").status == "UNKNOWN"
    assert p.solve().status == "INFEASIBLE"
