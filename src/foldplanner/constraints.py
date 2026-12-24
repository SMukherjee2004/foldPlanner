"""Canonical rule keys, decimal bounds and necessary conditions."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor
from typing import Any

from .dataset import Dataset, integer, key


def fraction(v: Any) -> Fraction:
    if isinstance(v, bool) or not isinstance(v, (float, int)):
        raise ValueError("Expected a numeric tolerance")  # noqa: TRY004 - configuration errors use ValueError
    f = Fraction(str(v))
    if f < 0 or max(f.numerator, f.denominator) > 10**9:
        raise ValueError("Negative or excessively precise tolerance")
    return f


@dataclass(frozen=True)
class Rule:
    kind: str
    value: Any
    label: str | int | None = None

    @property
    def id(self) -> str:
        return self.kind if self.label is None else f"{self.kind}:{self.label!r}"

    def validate(self, d: Dataset) -> Rule:
        label = key(self.label) if self.label is not None else None
        if self.kind == "size_tolerance":
            fraction(self.value)
        elif self.kind in ("size", "groups", "counts", "proportions"):
            a, b = self.value
            if self.kind == "proportions":
                if fraction(a) > fraction(b) or b > 1:
                    raise ValueError("Invalid proportion bounds")
            elif integer(a) > integer(b):
                raise ValueError("Contradictory bounds")
            return Rule(
                self.kind, (a, b) if self.kind == "proportions" else (int(a), int(b)), label
            )
        elif self.kind in (
            "validation_samples",
            "validation_groups",
            "training_samples",
            "training_groups",
        ):
            return Rule(self.kind, integer(self.value), label)
        else:
            raise ValueError(f"Unknown requirement {self.kind}")
        return self

    def column(self, d: Dataset) -> int:
        if self.kind in ("size", "size_tolerance", "groups"):
            if self.label is not None:
                raise ValueError("Unexpected class")
            return int(self.kind == "groups")
        if key(self.label) not in d.classes:
            raise ValueError(f"Unknown class {self.label!r}")
        return 2 + d.classes.index(self.label) + len(d.classes) * int(self.kind.endswith("_groups"))

    def bounds(self, n: int, k: int, total: int) -> tuple[int, int]:
        if self.kind == "size_tolerance":
            f = fraction(self.value)
            return ceil((1 - f) * n / k), floor((1 + f) * n / k)
        if self.kind.startswith("training"):
            return 0, total - self.value
        if self.kind.startswith("validation"):
            return self.value, total
        return self.value


def prechecks(d: Dataset, k: int, rules: tuple[Rule, ...]) -> tuple[str, ...]:
    errors = []
    u = len(d.table)
    if u < k:
        errors.append(
            f"Only {u} independent assignment units for {k} nonempty folds after linkage."
        )
    totals = d.totals
    lower = [0] * len(totals)
    lower[:2] = [1, 1]
    upper = totals.tolist()
    for r in rules:
        j = r.column(d)
        t = int(totals[j])
        if r.kind == "proportions":
            a, b = map(fraction, r.value)
            if not a * d.n <= t <= b * d.n:
                errors.append(f"{r.id} excludes the overall proportion {t}/{d.n}.")
            continue
        lo, hi = r.bounds(d.n, k, t)
        lower[j] = max(lower[j], lo)
        upper[j] = min(upper[j], hi)
        if k * lo > t:
            errors.append(
                f"{r.id} needs {lo} per fold x {k} = {lo * k}, available {t}, deficit {lo * k - t}."
                + (
                    f" This minimum alone bounds folds above by {t // lo}."
                    if r.kind.startswith("validation")
                    else ""
                )
            )
        if k * hi < t:
            errors.append(f"{r.id} allows at most {hi} per fold, capacity {k * hi} below {t}.")
        if lo > 0 and (d.table[:, j] > 0).sum() < k:
            errors.append(f"{r.id} has fewer positive assignment units than folds.")
        if d.table[:, j].max() > hi:
            errors.append(
                f"{r.id} cannot fit the largest indivisible contribution {d.table[:, j].max()} within {hi}."
            )
    for j, (l, h) in enumerate(zip(lower, upper)):
        if l > h:
            errors.append(f"Joint bounds on column {j} require at least {l} and at most {h}.")
    return tuple(errors)
