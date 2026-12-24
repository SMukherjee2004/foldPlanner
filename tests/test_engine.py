import pytest

from foldplanner import EvaluationPlan as Plan
from foldplanner import SplitError, analyze_split, audit_splits


def triangle(**kwargs):
    return Plan.from_arrays(
        [[1, 1, 0], [0, 1, 1], [1, 0, 1]], range(3), 2, **kwargs
    ).require_class_coverage()


def test_joint():
    p = triangle()
    assert not p.precheck()
    r = p.analyze()
    assert r.status == "INFEASIBLE" and len(r.conflicts) == 3 and "inclusion-minimal" in r.diagnosis
    assert "incomplete" in p.analyze(diagnostic_seconds=0).diagnosis
    with pytest.raises(SplitError):
        list(r.split())


@pytest.mark.parametrize("mode", ["count", "weighted", "lex"])
def test_repairs(mode):
    p = triangle()
    r = p.analyze(relax={q.id: [0] for q in p.rules}, mode=mode, costs={p.rules[0].id: 3})
    assert r.recommendations[0].minimum and len(r.recommendations[0].changes) == 1
    for rec in r.recommendations:
        assert rec.solution.audit.valid
        assert audit_splits(
            rec.solution.split(), p.dataset.y, range(3), rec.solution.requirements
        ).valid
    assert p.solve().status == "INFEASIBLE"
    assert not p.analyze(relax={p.rules[0].id: [0]}, repair_seconds=0).recommendations


def test_all():
    p = Plan.from_arrays([0, 1] * 4, [10, 10, 2, 2, 7, 7, 5, 5], 2)
    p.require_min_samples(partition="training").require_min_groups().require_min_groups(
        partition="training"
    )
    p.require("size", (3, 5)).require("groups", [2, 2]).require("counts", [2, 2], 0).require(
        "proportions", [0.5, 0.5], 1
    )
    assert p.limit_fold_size_deviation(0.1).solve(optimize=True).objective == 0
    assert p.solve().status == "FEASIBLE"
    assert p.solve().assignment == p.solve().assignment
    assert analyze_split([0, 1] * 4, range(8), 2, 1, 1).audit.valid


def test_not_monotone():
    for k, status in [(2, "INFEASIBLE"), (3, "FEASIBLE")]:
        p = Plan.from_arrays([1] * 3, range(3), k).require_min_samples(1, 2, "training")
        assert p.solve().status == status


def test_unknown():
    assert triangle(time_limit=0).solve().status == "UNKNOWN"
    assert triangle(time_limit=1e-9).solve().status == "UNKNOWN"


def test_counterexample():
    for positives in (7, 10):
        p = (
            Plan.from_arrays([1] * positives + [0], range(positives + 1), 5)
            .require_min_groups(1, 2)
            .require_class_coverage()
        )
        assert p.solve().status == "INFEASIBLE"
    assert "deficit 3" in analyze_split([1] * 7, range(7), 5, 2).prechecks[0]


@pytest.mark.parametrize(
    "menu",
    [{"GROUP_ISOLATION": [0]}, {"n_splits": [1]}, {"n_splits": [3]}, {"validation_samples:0": [2]}],
)
def test_protection(menu):
    with pytest.raises(ValueError):
        triangle().analyze(relax=menu)


def test_bounds_repair():
    p = (
        Plan.from_arrays([1] * 5, range(5), 2)
        .limit_fold_size_deviation(0)
        .require("groups", [2, 2])
        .require("counts", [2, 2], 1)
        .require("proportions", [0, 0.9], 1)
    )
    menu = {
        "size_tolerance": [0.2],
        "groups": [[2, 3]],
        "counts:1": [[2, 3]],
        "proportions:1": [[0, 1]],
    }
    assert p.analyze(relax=menu).recommendations[0].minimum
