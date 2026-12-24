"""Offline checks for the published decision examples and their count tables."""

import re
import runpy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "examples" / "coverage"


def test_coverage_support_counts():
    counts = np.loadtxt(COVERAGE / "counts.csv", delimiter=",", skiprows=1, dtype=int)
    assert (counts[:, 3] > 0).all()
    assert len(np.unique(counts[:, :3], axis=0)) == len(counts)
    summary = {}
    for dataset in np.unique(counts[:, 0]):
        _, group, label, count = counts[counts[:, 0] == dataset].T
        summary[dataset] = (count.sum(), len(np.unique(group)), np.bincount(label).min())
    assert summary == {
        152: (990, 15, 15),
        174: (195, 32, 8),
        240: (10299, 30, 30),
        342: (1080, 72, 7),
        406: (7195, 60, 3),
        427: (75128, 87, 73),
        470: (756, 252, 64),
    }


def test_smartphone_necessary_condition():
    counts = np.loadtxt(COVERAGE / "train.csv", delimiter=",", skiprows=1, dtype=int)
    assert counts.shape == (21, 6) and counts.sum() == 7352 and counts.min() > 0
    # Independent integer comparison with the unrounded percentage limits.
    subsets = np.array(list(combinations(range(21), 5)))
    assert len(subsets) == 20349
    total = counts.sum(axis=0)
    deviation = abs(5 * counts[subsets].sum(axis=1) - total)
    for pct, expected in [(5, 0), (10, 18), (15, 504), (25, 7717)]:
        assert np.all(100 * deviation <= pct * total, axis=1).sum() == expected


def test_harth_repairs(monkeypatch):
    directory = ROOT / "examples" / "harth"
    monkeypatch.syspath_prepend(str(directory))
    script = runpy.run_path(str(directory / "alternatives.py"))
    counts = script["load_counts"]()
    folds = pd.read_csv(directory / "folds.csv", index_col="wearer")
    assert folds.index.equals(counts.index)
    minimum = {int(code): 1 if code == 140 else 2 for code in counts.columns}
    for name in ("GroupKFold", "StratifiedGroupKFold"):
        repaired, trace, swaps = script["repair"](counts, folds[name], minimum)
        assert len(swaps) == 3 and trace[-1] == 0
        assert script["assess"](counts, repaired, minimum)["passed"]


def test_published_workflows(tmp_path):
    for filename in ("README.md", "docs/pypi.md", "docs/choosing.md"):
        source = (ROOT / filename).read_text(encoding="utf-8")
        blocks = re.findall(r"```python\n(.*?)```", source, re.DOTALL)
        assert blocks
        script = tmp_path / "walkthrough.py"
        script.write_text("\n".join(blocks), encoding="utf-8")
        namespace = runpy.run_path(str(script))
        if filename == "docs/choosing.md":
            people = np.repeat(np.arange(10), 2)
            assert len(namespace["reviewed_folds"]([0, 1] * 10, people)) == 5
        else:
            assert namespace["check"].status == "INVALID_ASSIGNMENT"
            assert len(namespace["cv"]) == 3
