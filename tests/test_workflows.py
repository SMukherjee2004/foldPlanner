import json
from importlib.metadata import version

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from foldplanner import ConstrainedGroupKFold, Rule, SplitError, audit_splits
from foldplanner import EvaluationPlan as Plan
from foldplanner.cli import main
from foldplanner.reporting import render, save
from foldplanner.solver import Settings


def test_version():
    import foldplanner

    assert foldplanner.__version__ == "0.2.0"
    try:
        installed = version("foldplanner")
    except ModuleNotFoundError:
        return
    assert installed == foldplanner.__version__


@pytest.mark.parametrize("route", [False, True])
def test_integration(route):
    X = np.arange(24).reshape(12, 2)
    y = [0, 1] * 6
    g = np.repeat(np.arange(6), 2)
    with config_context(enable_metadata_routing=route):
        cv = ConstrainedGroupKFold(
            3, 2, 0, training_minimum=2, min_samples_per_class=2, optimize=True
        )
        pipe = make_pipeline(StandardScaler(), LogisticRegression())
        kw = {"params": {"groups": g}} if route else {"groups": g}
        assert len(cross_validate(pipe, X, y, cv=cv, **kw)["test_score"]) == cv.get_n_splits()
        assert len(cross_val_score(pipe, X, y, cv=cv, **kw)) == 3
        for search in (
            GridSearchCV(pipe, {"logisticregression__fit_intercept": [True, False]}, cv=cv),
            RandomizedSearchCV(
                pipe, {"logisticregression__fit_intercept": [True, False]}, n_iter=1, cv=cv
            ),
        ):
            assert search.fit(X, y, groups=g).best_estimator_


def test_cv_fail():
    cv = ConstrainedGroupKFold(2, 2)
    with pytest.raises(SplitError) as e:
        list(cv.split(None, [1, 2], [1, 2]))
    assert e.value.report.status == "INFEASIBLE"
    with pytest.raises(ValueError):
        list(cv.split([1]))
    with pytest.raises(ValueError):
        list(cv.split([], [1], [2]))


def test_frame():
    frame = pd.DataFrame(
        {"a": [0, 1, 1, 0], "b": [1, 0, 1, 1], "id": [4, 5, 6, 7]}, index=[2, 7, 3, 20]
    )
    p = Plan(frame, ["a", "b"], "id", 2, group_links=[(4, 6)])
    assert p.solve().audit.valid
    frame.index = [0] * 4
    with pytest.raises(ValueError):
        Plan(frame, "a", "id", 2)


def test_escaping(tmp_path):
    r = Plan.from_arrays(["<script>", "\u00e9"] * 2, range(4), 2).require_class_coverage().analyze()
    r.show()
    for ext in ("md", "csv", "html", "txt", "json"):
        r.save(tmp_path / f"r.{ext}")
    html = (tmp_path / "r.html").read_text(encoding="utf8")
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert json.loads(render(r, "json"))["assignment"] == list(r.assignment)
    with pytest.raises(ValueError):
        r.save(tmp_path / "file.bin")
    with pytest.raises(ValueError):
        save(audit_splits([], [1], [2], n_splits=2), tmp_path / "a.csv")


def test_cli(tmp_path, capsys):
    root = ["examples/example.csv", "--config", "examples/evaluation.json"]
    directory = ["--output-dir", str(tmp_path)]
    assert main(["solve", *root, *directory, "-v"]) == 0
    assert main(["audit", *root, "--splits", str(tmp_path / "solve.json"), "--format", "json"]) == 0
    assert main(["audit", *root]) == 2
    path = tmp_path / "external.json"
    path.write_text("[[[],[0,1]]]")
    assert main(["audit", *root, "--splits", str(path)]) == 5
    assert main(["recommend", *root]) == 2
    assert main(["recommend", root[0], "--config", "examples/repair.json", *directory]) == 0
    assert main(["analyze", *root, "--folds", "5", "--quiet"]) == 1
    assert main(["analyze", *root, "--time-limit", "0"]) == 3
    assert main(["analyze", root[0]]) == 2
    for value in (
        "[]",
        '{"typo":1,"target":"label","group":"patient"}',
        '{"schema":"bad"}',
        "broken",
    ):
        path.write_text(value)
        assert main(["analyze", root[0], "--config", str(path)]) == 2
    source = tmp_path / "items.csv"
    source.write_text("g,a,b,r,l,h\n1,0,1,x,0,1\n2,1,1,x,1,2\n")
    path.write_text('{"target":["a","b"],"group":"g","interval_columns":["r","l","h"],"folds":2}')
    assert (
        main(["solve", str(source), "--config", str(path), "--output", str(tmp_path / "x.csv")])
        == 0
    )
    with pytest.raises(SystemExit):
        main(["--version"])


@pytest.mark.parametrize(
    "options",
    [
        {"workers": 0},
        {"workers": 2},
        {"workers": 65},
        {"time_limit": -1},
        {"random_state": -1},
        {"deterministic": 3},
    ],
)
def test_settings(options):
    with pytest.raises(ValueError):
        Settings(**options)


@pytest.mark.parametrize(
    "extra",
    [
        {"intervals": [("x", 0, 0)] * 3},
        {"group_links": [(1, 4)]},
        {"links": [(0, 3)]},
        {"intervals": []},
        {"classes": [0, 0, 1]},
        {"classes": [0]},
    ],
)
def test_bad_inputs(extra):
    with pytest.raises(ValueError):
        Plan.from_arrays([0, 1, 1], range(3), 2, **extra)


@pytest.mark.parametrize(
    "rule",
    [
        ("groups", [5, 4]),
        ("foo", 1),
        ("groups", [1, 2], 0),
        ("counts", [1, 2], 7),
        ("validation_samples", -1, 0),
        ("proportions", [0, 2], 0),
        ("size_tolerance", -1),
        ("size_tolerance", True),
    ],
)
def test_bad_rules(rule):
    with pytest.raises(ValueError):
        Plan.from_arrays([0, 1, 1], range(3), 2).require(*rule)


def test_links():
    t = [("x", 0, 8), ("x", 0, 2), ("x", 3, 9), ("x", 8, 10), ("x", 10, 12), ("y", 0, 8)]
    p = Plan.from_arrays([1] * 6, range(6), 2, intervals=t, links=[(4, 5)])
    r = p.solve()
    assert r.assignment[:4] == (0,) * 4 and r.assignment[4:] == (1, 1)
    a = audit_splits(
        [([1, 3, 5], [0, 2, 4]), ([0, 2, 4], [1, 3, 5])],
        [1] * 6,
        range(6),
        intervals=t,
        group_links=[(0, 1)],
        links=[(2, 3)],
    )
    assert not a.valid and len(a.violations) == 6
    with pytest.raises(ValueError):
        audit_splits(r.split(), [1] * 6, range(6), p, n_splits=3)


def test_rules():
    p = Plan.from_arrays([1] * 6, range(6), 2).require_min_samples().require_min_samples(1, 2)
    assert p.rules == (Rule("validation_samples", 2, 1),)
    with pytest.raises(ValueError):
        p.require("validation_samples", 3, 1)
    with pytest.raises(ValueError):
        p.require_min_groups(partition="bad")
    with pytest.raises(ValueError):
        p.solve(weights={"abc": 3})
    r = p.require("size", [4, 5]).analyze(shrink=False)
    assert not r.recommendations and r.diagnosis
    for kw in ({"mode": "bad"}, {"costs": {"xx": 3}}):
        with pytest.raises(ValueError):
            p.analyze(relax={}, **kw)
    with pytest.raises(ValueError):
        p.analyze(relax={"size": [[5, 6]]})
    p = Plan.from_arrays([1] * 4, [1] * 4, 2)
    assert p.analyze().conflicts == ()
    assert (
        p.require_min_groups(1, 2).analyze(relax={"validation_groups:1": [1]}).recommendations == ()
    )
