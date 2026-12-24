"""Illustrative synthetic windows only."""

from foldplanner import EvaluationPlan

patients = [i // 40 for i in range(1960)]
labels = [
    "seizure" if i % 40 == 39 and i < 280 else "artifact" if i % 17 == 0 else "baseline"
    for i in range(1960)
]
windows = [(i // 20, i % 20, i % 20 + 3) for i in range(1960)]
p = EvaluationPlan.from_arrays(labels, patients, 5, intervals=windows)
p.require_min_groups("seizure", 2).require_class_coverage()
p.analyze(relax={"n_splits": [4, 3], "validation_groups:'seizure'": [1]}, mode="weighted").show()
