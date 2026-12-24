"""Short grouped classification entry points."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np

from .api import EvaluationPlan
from .artifacts import Verification, verify
from .audit import Audit, measure
from .dataset import integer
from .solver import Result


def plan(
    y: Any,
    groups: Any,
    n_splits: int = 5,
    *,
    min_groups_per_class: Any = 0,
    min_samples_per_class: Any = 0,
    training_groups: Any = 0,
    training_samples: Any = 0,
    size_tolerance: float | None = None,
    **options: Any,
) -> EvaluationPlan:
    """Minima accept an integer or a mapping from typed class names to integers."""
    p = EvaluationPlan.from_arrays(y, groups, n_splits, **options)
    for fn, values, side in (
        (p.require_min_groups, min_groups_per_class, "validation"),
        (p.require_min_samples, min_samples_per_class, "validation"),
        (p.require_min_groups, training_groups, "training"),
        (p.require_min_samples, training_samples, "training"),
    ):
        for label, n in values.items() if isinstance(values, dict) else [(None, values)]:
            if integer(n):
                fn(label, n, side)
    if size_tolerance is not None:
        p.limit_fold_size_deviation(size_tolerance)
    return p


@dataclass(frozen=True)
class Checked:
    audit: Audit
    plan: EvaluationPlan
    _pairs: tuple
    _rules: tuple

    @property
    def valid(self) -> bool:
        return self.audit.valid

    @property
    def status(self) -> str:
        if self.audit.violations:
            return "INVALID_ASSIGNMENT"
        return "PASS" if self.valid else "UNAVAILABLE"

    def show(self) -> None:
        print(self.status)
        self.audit.show()

    def split(self) -> Any:
        if not self.valid:
            raise ValueError("Cannot reuse an invalid or incomplete audit")
        return ((t.copy(), v.copy()) for t, v in self._pairs)

    def _verified(self) -> Result:
        d = self.plan.dataset
        assignment = np.full(d.n, -1)
        for f, (_, val) in enumerate(self.split()):
            assignment[val] = f
        return Result(
            "FEASIBLE",
            self.plan.n_splits,
            self._rules,
            {"samples": d.n, "groups": len(d.ids), "classes": d.classes, "units": len(d.table)},
            self.plan.settings,
            0,
            "external",
            audit=self.audit,
            assignment=tuple(assignment.tolist()),
            dataset=d,
        )

    def save(self, path: Any, **identity: Any) -> None:
        self._verified().save(path, **identity)

    def diagnose(self, **options: Any) -> Result:
        if self.audit.unavailable:
            raise ValueError("Supply the missing metadata before diagnosis")
        if self.plan.rules != self._rules:
            raise ValueError("Requirements changed. Audit again.")
        return self._verified() if self.valid else self.plan.analyze(**options)


def audit(
    splits: Any,
    y: Any,
    groups: Any,
    *,
    X: Any = None,
    n_splits: int | None = None,
    required_metadata: tuple = (),
    **options: Any,
) -> Checked | Verification:
    """Verify saved JSON, or freeze a splitter's train/validation pairs exactly once."""
    if isinstance(splits, (PathLike, str, dict)):
        if n_splits is not None or required_metadata or X is not None:
            raise ValueError("Use an alternative plan to add requirements to a saved evaluation")
        return verify(splits, y, groups, **options)
    if hasattr(splits, "split"):
        splits = splits.split(X if X is not None else np.arange(len(y)), y, groups)
    frozen = []
    for t, v in splits:
        for idx in (t, v):
            if isinstance(idx, (list, tuple)) and any(isinstance(i, (bool, np.bool_)) for i in idx):
                raise ValueError("Boolean masks are not positional indices")
        a, b = np.array(t, copy=True), np.array(v, copy=True)
        a.flags.writeable = b.flags.writeable = False
        frozen.append((a, b))
    p = plan(y, groups, len(frozen) if n_splits is None else n_splits, **options)
    checked = measure(p.dataset, frozen, p.n_splits, p.rules, required=required_metadata)
    return Checked(checked, p, tuple(frozen), p.rules)
