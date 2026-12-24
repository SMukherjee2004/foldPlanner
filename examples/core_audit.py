"""Requires only the core distribution."""

from pathlib import Path
from tempfile import TemporaryDirectory

import foldplanner as fp

y = [0, 1, 0, 1]
g = ["a", "a", "b", "b"]
pairs = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
checked = fp.audit(iter(pairs), y, g, min_groups_per_class=1)
checked.show()
assert checked.valid and not checked.plan.precheck()
with TemporaryDirectory() as root:
    path = Path(root) / "checked.json"
    checked.save(path, sample_ids=range(4))
    assert fp.verify(path, y, g, sample_ids=range(4)).valid
    legacy = {"schema": "foldplanner/1", "assignment": [0, 0, 1, 1], "n_splits": 2}
    assert not fp.verify(legacy, y, g).valid
    migrated = Path(root) / "migrated.json"
    fp.migrate(legacy, migrated, checked.plan)
    assert fp.verify(migrated, y, g).assurance == "partial"
