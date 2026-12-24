"""Check the HARTH claims offline without pinning a solver or splitter in the test suite."""

import csv
import runpy
import sys
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "examples" / "harth"


def read_table(name):
    with (STUDY / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_harth_reference():
    rows = read_table("counts.csv")
    folds = read_table("folds.csv")
    assert [r["wearer"] for r in rows] == [r["wearer"] for r in folds]
    assert len({r["wearer"] for r in rows}) == len(rows) == 22
    codes = [c for c in rows[0] if c != "wearer"]
    counts = np.array([[int(row[c]) for c in codes] for row in rows])
    assert counts.shape == (22, 12) and counts.sum() == 24717
    seated = counts[:, codes.index("130")]
    assert seated.sum() == 142 and np.count_nonzero(seated) == 11
    standing = counts[:, codes.index("140")]
    assert sorted(standing[standing > 0]) == [1, 1, 3, 11, 15]
    limits = np.array([1 if c == "140" else 2 for c in codes])
    for method, expected in [
        ("GroupKFold", (2, 5, 2)),
        ("StratifiedGroupKFold", (3, 3, 2)),
        ("FoldPlanner", (5, 0, 0)),
    ]:
        labels = np.array([int(row[method]) for row in folds])
        masks = np.arange(1, 6)[:, None] == labels
        assert np.all(masks.sum(axis=0) == 1)
        assert sorted(masks.sum(axis=1)) == [4, 4, 4, 5, 5]
        totals = masks @ counts
        assert np.all(abs(5 * totals.sum(axis=1) - 24717) * 10 <= 24717)
        assert np.all((~masks) @ (counts > 0).astype(int) >= 2)
        support = masks @ (counts > 0).astype(int)
        below = support < limits
        assert ((~below.any(axis=1)).sum(), below.sum(), (support == 0).sum()) == expected
        if method == "StratifiedGroupKFold":
            assert seated[masks[0]].sum() == 22
            assert np.count_nonzero(seated[masks[0]]) == 1
        if method == "FoldPlanner":
            assert sorted(masks @ standing) == [1, 1, 3, 11, 15]


def test_harth_offline(tmp_path, monkeypatch, capsys):
    # A new version can pick another valid solution. Only the pinned study checks exact IDs.
    script = STUDY / "study.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--out", str(tmp_path)])
    runpy.run_path(str(script), run_name="__main__")
    assert "140" in capsys.readouterr().out
    for k in [5, 2]:
        with (tmp_path / f"native{k}_summary.csv").open(encoding="utf-8") as file:
            report = {r["method"]: r for r in csv.DictReader(file)}
        assert set(report) == {"FoldPlanner", "GroupKFold", "StratifiedGroupKFold"}
        assert report["FoldPlanner"]["passed"] == "True"
        assert int(report["FoldPlanner"]["folds_meeting_minima"]) == k
