"""Measure external partitions on the original rows, independent of CP-SAT."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import log2
from typing import Any

import numpy as np

from .constraints import Rule, fraction
from .dataset import Dataset, integer


@dataclass(frozen=True)
class Audit:
    valid: bool
    violations: tuple[str, ...]
    unavailable: tuple[str, ...]
    affected_folds: tuple[int, ...]
    folds: tuple[dict, ...]
    metrics: dict

    def show(self) -> None:
        from .reporting import render

        print(render(self))


def _js(a: np.ndarray, b: np.ndarray) -> float:
    return sum(
        float(v) * log2(2 * float(v) / (x + y)) / 2 for x, y in zip(a, b) for v in (x, y) if v
    )


def measure(
    d: Dataset,
    splits: Iterable,
    k: int,
    rules: tuple[Rule, ...],
    private: bool = True,
    required: Iterable[str] = (),
) -> Audit:
    errors: list[str] = []
    affected: set[int] = set()
    missing = []
    for item in required:
        if item not in ("links", "group_links", "intervals"):
            raise ValueError("Unknown metadata check")
        if not getattr(d, item):
            missing.append(item)
    folds: list[dict] = []
    seen = np.zeros(d.n, dtype=int)
    owners = np.full(d.n, -1)
    global_rate = d.y.mean(axis=0)
    single = bool((d.y.sum(axis=1) == 1).all())
    drift: list[float] = []
    leaked = 0
    edges = [(i, j) for i, j in d.links]
    code = {v: i for i, v in enumerate(d.ids)}
    pairs = [(code[a], code[b]) for a, b in d.group_links]
    times = d.intervals
    order = sorted(range(len(times)), key=lambda i: times[i][1])

    def stats(idx: np.ndarray) -> dict:
        y = d.y[idx]
        g = d.groups[idx]
        counts = y.sum(axis=0)
        by_group = [np.bincount(g[y[:, j] > 0]) for j in range(len(d.classes))]
        support = [int(np.count_nonzero(b)) for b in by_group]
        return {
            "size": len(g),
            "groups": len(np.unique(g)),
            "counts": counts.tolist(),
            "positive_groups": support,
            "mean_per_contributor": [int(n) / s if s else None for n, s in zip(counts, support)],
            "max_share": [int(b.max()) / int(n) if n else None for n, b in zip(counts, by_group)],
            "effective_contributors": [
                int(n) ** 2 / float(b.astype(float) @ b) if n else None
                for n, b in zip(counts, by_group)
            ],
            "proportions": (counts / len(g)).tolist() if len(g) else None,
        }

    count = 0
    for f, (train, val) in enumerate(splits):
        count += 1

        def fail(message: str, f: int = f) -> None:
            errors.append(f"Fold {f}: {message}")
            affected.add(f)

        masks = []
        for part, idx in (("training", train), ("validation", val)):
            arr = np.asarray(idx)
            mask = np.zeros(d.n, dtype=bool)
            if (
                arr.ndim != 1
                or (
                    isinstance(idx, (list, tuple))
                    and any(isinstance(i, (bool, np.bool_)) for i in idx)
                )
                or (arr.size and arr.dtype.kind not in "iu")
                or (arr.size and (arr.min() < 0 or arr.max() >= d.n))
            ):
                fail(f"{part} invalid or out-of-range indices")
            elif not arr.size:
                fail(f"empty {part}")
            else:
                mask[arr] = True
                if mask.sum() != len(arr):
                    fail(f"duplicate {part} indices")
            masks.append(mask)
        t, v = masks
        if (t & v).any():
            fail("sample overlap")
        if not (t | v).all():
            fail("missing rows")
        previous = owners[v]
        if (previous >= 0).any():
            fail("repeated validation rows")
            affected.update(np.unique(previous[previous >= 0]).tolist())
        owners[v] = f
        seen += v
        gt, gv = (set(np.unique(d.groups[m]).tolist()) for m in masks)
        common = gt & gv
        if common:
            leaked += len(common)
            fail(
                f"{len(common)} overlapping groups"
                + ("" if private else repr([d.ids[j] for j in sorted(common)]))
            )
        if any(v[i] != v[j] or t[i] != t[j] for i, j in edges):
            fail("linked observations separated")
        if any((i in gv) != (j in gv) or (i in gt) != (j in gt) for i, j in pairs):
            fail("linked groups separated")
        ends: dict[Any, dict[int, Any]] = {}
        for i in order:
            rec, a, b = times[i]
            scope = ends.setdefault(rec, {})
            side = int(v[i])
            if scope.get(1 - side, a) > a:
                fail("overlapping windows separated")
                break
            scope[side] = max(b, scope.get(side, b))
        ts, vs = stats(t), stats(v)
        detail: dict[str, Any] = {"training": ts, "validation": vs, "js": None}
        folds.append(detail)
        if vs["size"]:
            p = np.asarray(vs["proportions"])
            drift.extend(abs(p - global_rate))
            if single:
                detail["js"] = _js(p, global_rate)
        for r in rules:
            selected = ts if r.kind.startswith("training") else vs
            j = d.classes.index(r.label) if r.label is not None else 0
            if r.kind == "proportions":
                lo, hi = map(fraction, r.value)
                observed = vs["counts"][j]
                ok = lo * vs["size"] <= observed <= hi * vs["size"] and vs["size"] > 0
            elif "_" in r.kind and r.kind != "size_tolerance":
                observed = selected["positive_groups" if r.kind.endswith("groups") else "counts"][j]
                ok = observed >= r.value
            else:
                observed = (
                    vs["counts"][j]
                    if r.kind == "counts"
                    else vs["groups" if r.kind == "groups" else "size"]
                )
                if r.kind == "size_tolerance":
                    ok = abs(k * observed - d.n) <= fraction(r.value) * d.n
                else:
                    low, high = r.value
                    ok = low <= observed <= high
            if not ok:
                fail(f"{r.id} observed {observed}, required {r.value}")
    if count != k:
        errors.append(f"Expected {k} folds, received {count}")
    if (seen != 1).any():
        errors.append(f"{int((seen != 1).sum())} rows without exactly one validation assignment")
        if (seen == 0).any():
            affected.update(range(count))
    warnings = []
    for i, row in enumerate(folds):
        val = row["validation"]
        if abs(k * val["size"] - d.n) > 0.35 * d.n:
            warnings.append(f"Fold {i} row count deviates by over 35%")
        if abs(k * val["groups"] - len(d.ids)) > 0.35 * len(d.ids):
            warnings.append(f"Fold {i} group count deviates by over 35%")
        for part in ("training", "validation"):
            for j, label in enumerate(d.classes):
                support = row[part]["positive_groups"][j]
                share = row[part]["max_share"][j]
                if not support:
                    warnings.append(f"Fold {i} {part} missing class {label!r}")
                elif support == 1 or share > 0.5:
                    warnings.append(
                        f"Fold {i} {part} class {label!r} has {support} contributing groups, largest share {share:.1%}"
                    )
    metrics = {
        "warnings": warnings,
        "units": len(d.table),
        "unchecked": [x for x in ("links", "group_links", "intervals") if not getattr(d, x)],
        "classes": d.classes,
        "expected_folds": k,
        "samples": d.n,
        "groups": len(d.ids),
        "requirements": {rule.id: rule.value for rule in rules},
        "violations": len(errors),
        "affected": len(affected),
        "group_overlap": leaked,
        "max_size_deviation": max(
            (abs(k * r["validation"]["size"] - d.n) / d.n for r in folds), default=None
        ),
        "mean_proportion_error": float(np.mean(drift)) if drift else None,
        "min_groups": [
            min(r["validation"]["positive_groups"][j] for r in folds) for j in range(len(d.classes))
        ]
        if folds
        else None,
    }
    return Audit(
        not errors and not missing,
        tuple(errors),
        tuple(missing),
        tuple(sorted(affected)),
        tuple(folds),
        metrics,
    )


def audit_splits(
    splits: Iterable,
    y: Any,
    groups: Any,
    requirements: Any = None,
    *,
    n_splits: int | None = None,
    private: bool = True,
    required_metadata: Iterable[str] = (),
    **metadata: Any,
) -> Audit:
    """Audit positional K-fold indices. Pass a plan or an iterable of Rule objects."""
    pairs = list(splits)
    if hasattr(requirements, "dataset"):
        plan = requirements
        old = plan.dataset
        if n_splits is not None and n_splits != plan.n_splits:
            raise ValueError("Conflicting fold counts")
        n_splits = plan.n_splits
        rules = plan.rules
        if metadata:
            raise ValueError("Plan already specifies linkage")
        metadata = {
            "classes": old.classes,
            "links": old.links,
            "group_links": old.group_links,
            "intervals": old.intervals or None,
        }
    else:
        rules = tuple(requirements or ())
    d = Dataset.make(y, groups, **metadata)
    if hasattr(requirements, "dataset") and (
        d.multilabel != old.multilabel
        or d.ids != old.ids
        or not np.array_equal(d.groups, old.groups)
        or not np.array_equal(d.y, old.y)
    ):
        raise ValueError("Rows differ from plan")
    rules = tuple(rule.validate(d) for rule in rules)
    for rule in rules:
        rule.column(d)
    return measure(
        d,
        pairs,
        integer(len(pairs) if n_splits is None else n_splits, 2),
        rules,
        private,
        required_metadata,
    )
