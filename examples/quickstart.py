"""A failing sklearn assignment, an explicit change of K and stable replay."""

from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.model_selection import GroupKFold

import foldplanner as fp

y = [0, 1] * 6
groups = [i // 2 for i in range(12)]
ids = list(range(12))
check = fp.audit(GroupKFold(4), y, groups, min_groups_per_class=2)
print(check.status, check.audit.metrics["min_groups"])
report = check.diagnose(allowed_folds=[3, 2], mode="weighted")
print(report.status, report.recommendations[0].minimum)
selected = report.select(0)
print(selected.n_splits, selected.audit.valid)
with TemporaryDirectory() as folder:
    path = Path(folder) / "folds.json"
    selected.save(path, sample_ids=ids)
    saved = fp.load_evaluation(path)
    replay = fp.verify(saved, y[::-1], groups[::-1], sample_ids=ids[::-1])
    assert replay.assignment == selected.assignment[::-1]
    print(replay.assurance, replay.valid, replay.original_passes)
    cv = list(replay.split())
