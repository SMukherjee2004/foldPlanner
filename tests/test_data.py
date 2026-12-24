import numpy as np
import pytest

from foldplanner.audit import audit_splits
from foldplanner.constraints import Rule, prechecks
from foldplanner.dataset import Dataset


def test_aggregation():
    d = Dataset.make([0, 1, 1, 1], [4, 4, 6, 8], group_links=[(4, 6)])
    assert sorted(d.table.tolist()) == [[1, 1, 0, 1, 0, 1], [3, 2, 1, 2, 1, 2]]
    assert prechecks(d, 2, (Rule("validation_groups", 2, 1),))
    assert not d.table.flags.writeable


@pytest.mark.parametrize(
    "y,g",
    [
        ([], []),
        ([np.nan], [2]),
        ([2], [None]),
        ([""], [1]),
        ([1, 2], [2]),
        ([[1, 2]], [1]),
        ([1], [[1]]),
    ],
)
def test_invalid(y, g):
    with pytest.raises(ValueError):
        Dataset.make(y, g)


def test_independent():
    y = [0, 1, 0, 1]
    folds = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
    assert audit_splits(folds, y, [1, 1, 2, 2]).valid
    assert not audit_splits(folds, y, [1, 2, 2, 1]).valid
    assert not audit_splits(folds, y, range(4), required_metadata=["intervals"]).valid
    assert not audit_splits(folds, y, range(4), intervals=[("a", i, i + 2) for i in range(4)]).valid
    assert not audit_splits([([0, 2, 9], [1, 1]), ([], [1])], y, range(4)).valid
