import json
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import foldplanner as fp
from foldplanner.artifacts import digest
from foldplanner.cli import main

Y = [1, 0, 1, 0, 1, 0]
G = [1, 1, 2, 2, 3, 3]
IDS = [1, True, "1", "d", 5, 6]


def sample():
    return fp.plan(Y, G, 3, min_groups_per_class=1, training_samples=2).limit_fold_size_deviation(0)


def test_policy(tmp_path):
    path = tmp_path / "new.json"
    sample().solve().save(path)
    weak = fp.plan(Y, G, 3)
    strong = fp.plan(Y, G, 3, min_groups_per_class=2, training_samples=2, training_groups=1)
    a = fp.verify(path, Y, G, alternative=weak)
    assert (
        a.policy_valid
        and not a.valid
        and a.original_passes
        and a.differences["removed"]
        and a.assurance == "partial"
    )
    assert len(a.audit.metrics["requirements"]) == 5
    b = fp.verify(path, Y, G, alternative=strong)
    assert b.policy_valid and not b.valid and b.original_passes and not b.alternative.valid
    assert b.differences["added"] and b.differences["changed"]
    with pytest.raises(ValueError):
        fp.verify(path, Y, G, require_full=True)
    with pytest.raises(FileExistsError):
        sample().solve().save(path)


@pytest.mark.parametrize(
    "what",
    [
        "group",
        "labels",
        "missing",
        "added",
        "duplicated",
        "type",
        "swap",
        "interval",
        "record",
        "link",
        "column",
        "version",
        "group_link",
    ],
)
def test_identity(tmp_path, what):
    path = tmp_path / "s.json"
    ids = IDS.copy()
    y, g = Y.copy(), G.copy()
    meta = {
        "intervals": [("r", i, i + 1) for i in range(6)],
        "links": [(0, 1)],
        "group_links": [(2, 2)],
    }
    extra = {"sample_ids": ids, "dataset_version": "v", "identity_fields": {"site": list(range(6))}}
    fp.plan(y, g, 3, **meta).solve().save(path, **extra)
    assert fp.verify(path, y, g, **meta, **extra).valid
    if what == "group":
        g[0] = 8
    if what == "labels":
        y[0] = 0
    if what == "missing":
        ids.pop()
    if what == "added":
        ids.append(7)
    if what == "duplicated":
        ids[0] = True
    if what == "type":
        ids[-1] = "6"
    if what == "swap":
        ids[0], ids[1] = ids[1], ids[0]
    if what == "record":
        meta["intervals"][0] = ("s", 0, 1)
    if what == "interval":
        meta["intervals"][0] = ("r", 0, 0.75)
    if what == "link":
        meta["links"] = []
    if what == "column":
        extra["identity_fields"] = {}
    if what == "version":
        extra["dataset_version"] = 2
    if what == "group_link":
        meta["group_links"] = []
    with pytest.raises(ValueError):
        fp.verify(path, y, g, **meta, **extra)


@pytest.mark.parametrize("bad", [None, "", float("nan"), 2.1, {}, ["x"]])
def test_bad_id(tmp_path, bad):
    with pytest.raises((ValueError, TypeError)):
        sample().solve().save(tmp_path / "x.json", sample_ids=IDS[:-1] + [bad])


def test_untrusted(tmp_path):
    path = tmp_path / "file.json"
    a = fp.plan([1, 1, 0, 0], range(4), 2, min_groups_per_class=1)
    a.solve().save(path)
    obj = fp.load_evaluation(path)
    for key in ("schema", "requirements", "assignment", "original_rules", "n_splits"):
        with pytest.raises(ValueError):
            fp.load_evaluation({**obj, key: None})
    # Recompute checksum to isolate the independent saved-rule check.
    obj["assignment"] = [0, 0, 1, 1]
    del obj["sha256"]
    obj["sha256"] = digest(obj)
    check = fp.verify(obj, [1, 1, 0, 0], range(4), alternative=fp.plan([1, 1, 0, 0], range(4), 2))
    assert not check.valid and not check.original_passes and check.alternative.valid
    with pytest.raises(ValueError):
        list(check.split())
    with pytest.raises(TypeError):
        a.solve().save(path, identity_fields={"meta": [object()] * 4})


@settings(max_examples=24, deadline=None, derandomize=True)
@given(st.permutations(range(6)), st.permutations(range(3)))
def test_reorder(order, folds):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as td:
        a = fp.audit(
            [([j for j in range(6) if j // 2 != i], [2 * i, 2 * i + 1]) for i in folds],
            Y,
            G,
            links=[(0, 1)],
            min_groups_per_class=1,
        )
        path = Path(td) / "a.json"
        a.save(path, sample_ids=IDS)

        def take(v):
            return [v[i] for i in order]

        v = fp.verify(
            path, take(Y), take(G), sample_ids=take(IDS), links=[(order.index(1), order.index(0))]
        )
        assert (
            v.valid
            and v.assurance == "full"
            and list(v.assignment) == take(fp.load_evaluation(path)["assignment"])
        )
        fp.audit(v.split(), take(Y), take(G), min_groups_per_class=1).save(
            Path(td) / "b.json", sample_ids=take(IDS)
        )
        assert fp.verify(Path(td) / "b.json", Y, G, sample_ids=IDS).assignment == tuple(
            fp.load_evaluation(path)["assignment"]
        )


def test_legacy(tmp_path):
    legacy = {"schema": "foldplanner/1", "assignment": [0, 0, 1, 1, 2, 2], "n_splits": 3}
    v = fp.verify(legacy, Y, G)
    assert v.audit.valid and not v.valid and v.original_passes is None
    new = tmp_path / "new.json"
    fp.migrate(legacy, new, sample(), sample_ids=IDS)
    v = fp.verify(new, Y, G, sample_ids=IDS)
    assert v.valid and v.history["legacy"]
    with pytest.raises(ValueError):
        fp.migrate({**legacy, "assignment": [0] * 6}, new, sample())


def test_repaired(tmp_path):
    p = fp.plan(Y, G, 4, min_groups_per_class=1)
    r = p.analyze(allowed_folds=[3, 2], mode="weighted")
    assert r.status == "INFEASIBLE" and r.select(0).audit.valid
    path = tmp_path / "selected.json"
    r.select(0).save(path, sample_ids=IDS)
    v = fp.verify(path, Y, G, sample_ids=IDS)
    assert v.valid and v.original_passes is False and v.history["original_k"] == 4
    assert v.history["menu"] == {"n_splits": [3, 2]} and v.history["minimum"]
    with pytest.raises(ValueError):
        p.analyze(allowed_folds=[3], protected=["n_splits"])
    with pytest.raises(ValueError):
        p.analyze(relax={p.rules[0]: [0]}, protected=[p.rules[0]])


def test_cli_identity(tmp_path, capsys):
    data = tmp_path / "data.csv"
    head = "id,y,g\n"
    rows = [f"{i},{y},{g}\n" for i, (y, g) in enumerate(zip(Y, G))]
    data.write_text(head + "".join(rows))
    path = tmp_path / "folds.json"
    assert (
        main(
            [
                "solve",
                str(data),
                "--target",
                "y",
                "--group",
                "g",
                "--sample-id",
                "id",
                "--folds",
                "3",
                "--min-groups-per-class",
                "1",
                "--output",
                str(path),
                "-q",
            ]
        )
        == 0
    )
    data.write_text(head + "".join(reversed(rows)))
    args = ["audit", str(data), "--splits", str(path), "--format", "json", "--require-full"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["original_passes"]
    assert main([*args, "--min-groups-per-class", "2"]) == 5
    assert json.loads(capsys.readouterr().out)["metrics"]["differences"]["changed"]
    assert main([*args, "--overwrite", "--output", str(path)]) == 2


def test_oneshot():
    class CV:
        calls = 0

        def split(self, X, y, groups):
            self.calls += 1
            for i in range(3):
                yield (
                    np.flatnonzero(np.array(groups) != i + 1),
                    np.flatnonzero(np.array(groups) == i + 1),
                )

    cv = CV()
    a = fp.audit(cv, Y, G, min_groups_per_class={1: 1})
    a.show()
    assert a.valid and len(list(a.split())) == 3 and a.diagnose().audit.valid and cv.calls == 1
    assert a.audit.folds[0]["validation"]["effective_contributors"] == [1, 1]
    b = fp.audit(a.split(), Y, G, required_metadata=["intervals"])
    assert b.status == "UNAVAILABLE"
    with pytest.raises(ValueError):
        b.diagnose()
    with pytest.raises(ValueError):
        list(b.split())


@pytest.mark.parametrize(
    "limit,minimum,status", [(0, 1, "UNKNOWN"), (2, 1, "FEASIBLE"), (2, 2, "INFEASIBLE")]
)
def test_invalid_assignment(limit, minimum, status):
    a = fp.audit(
        [([1], [0]), ([0], [1]), ([1], [0])], Y, G, min_groups_per_class=minimum, time_limit=limit
    )
    assert a.status == "INVALID_ASSIGNMENT" and a.diagnose().status == status


def test_incumbent(monkeypatch):
    from ortools.sat.python import cp_model as cp

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cp.CpSolver, "solve", stop)
    r = sample().solve(optimize=True)
    assert r.status == "FEASIBLE" and r.audit.valid and r.limit
    assert sample().solve(strategy="exact").status == "UNKNOWN"
    monkeypatch.setitem(sys.modules, "ortools.sat.python", None)
    assert sample().solve(strategy="constructive").audit.valid
    with pytest.raises(ImportError, match="solver"):
        sample().solve(strategy="exact")


def test_multilabel(tmp_path):
    y = [[1, 0], [0, 1]] * 3
    path = tmp_path / "folds.json"
    fp.plan(y, G, 3, classes=["a", "b"]).solve().save(path)
    with pytest.raises(ValueError):
        fp.verify(path, y, G, classes=["b", "a"])
    with pytest.raises(ValueError):
        fp.verify(path, ["a", "b"] * 3, G)
