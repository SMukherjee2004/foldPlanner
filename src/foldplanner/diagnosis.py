"""Deletion conflicts and explicit finite repair policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from math import prod
from time import perf_counter
from typing import Any

from .constraints import Rule, fraction
from .dataset import Dataset, integer
from .solver import Result, run


@dataclass(frozen=True)
class Change:
    requirement: str
    original: Any
    modified: Any
    magnitude: str
    weight: int
    reason: str


@dataclass(frozen=True)
class Recommendation:
    changes: tuple[Change, ...]
    cost: tuple
    minimum: bool
    solution: Result
    verified: bool = True
    caveat: str = "Changed scientific requirements need review. Other data may behave differently."


def diagnose(d: Dataset, base: Result, shrink: bool, budget: float) -> Result:
    if base.status != "INFEASIBLE":
        return base
    core = list(base.requirements)
    end = perf_counter() + budget

    def check(sub: tuple) -> str:
        nonlocal end
        left = end - perf_counter()
        if left <= 0:
            return "UNKNOWN"
        out = run(
            d,
            base.n_splits,
            sub,
            replace(base.settings, time_limit=min(left, base.settings.time_limit)),
        )
        end += out.stats.get("import_seconds", 0.0)
        return out.status

    grade = "sufficient"
    if shrink:
        for r in tuple(core):
            if check(tuple(q for q in core if q != r)) == "INFEASIBLE":
                core.remove(r)
            if perf_counter() >= end:
                break
        if check(tuple(core)) == "INFEASIBLE" and all(
            check(tuple(q for q in core if q != r)) == "FEASIBLE" for r in core
        ):
            grade = "inclusion-minimal"
        else:
            grade = "sufficient (shrinking incomplete)"
    ids = tuple(r.id for r in core)
    return replace(
        base,
        conflicts=ids,
        diagnosis=f"{grade} relative to fixed K, whole groups, links and nonempty folds. These requirements cannot hold together. Other conflicts may exist.",
    )


def modifications(r: Rule, new: Any, d: Dataset) -> tuple[Any, Fraction]:
    updated = replace(r, value=new).validate(d).value
    if isinstance(updated, tuple):
        a, b = map(fraction, updated) if r.kind == "proportions" else map(Fraction, updated)
        l, h = (Fraction(str(x)) for x in r.value)
        if a > l or b < h:
            raise ValueError("New interval must contain original bounds")
        return updated, l - a + b - h
    diff = Fraction(str(updated)) - Fraction(str(r.value))
    return updated, diff if r.kind == "size_tolerance" else -diff


def recommend(
    d: Dataset,
    base: Result,
    menu: dict,
    mode: str,
    costs: dict,
    limit: int,
    budget: float,
    weights: dict | None,
) -> Result:
    """Evaluate only explicitly permitted replacements, including combinations."""
    if mode not in ("count", "weighted", "lex"):
        raise ValueError("Unknown repair mode")
    if costs.keys() - menu.keys():
        raise ValueError("Priority for unlisted requirement")
    rules = {r.id: r for r in base.requirements}
    options: list[list] = []
    normalized: dict[str, list] = {}
    for name, choices in menu.items():
        weight = integer(costs.get(name, 1), 1)
        choices_for_rule: list[Any] = [None]
        if name != "n_splits" and name not in rules:
            raise ValueError(f"Protected or unknown requirement {name}")
        if not isinstance(choices, (list, tuple, range)):
            raise TypeError("Expected a list of permitted replacements")
        if len(choices) > 50000:
            raise ValueError("Too many alternatives")
        seen: set[Any] = set()
        normalized[name] = []
        for value in choices:
            if name == "n_splits":
                original = base.n_splits
                val = integer(value, 2)
                delta = Fraction(original - val)
                reason = "Fewer folds share the available groups. Training coverage can decrease."
            else:
                original = rules[name].value
                val, delta = modifications(rules[name], value, d)
                reason = (
                    "Widen the permitted range."
                    if isinstance(val, tuple) or name == "size_tolerance"
                    else "Lower the required minimum. Coverage may weaken."
                )
            if delta <= 0:
                raise ValueError("Only strict relaxations are allowed")
            if val in seen:
                continue
            seen.add(val)
            normalized[name].append(list(val) if isinstance(val, tuple) else val)
            choices_for_rule.append(Change(name, original, val, str(delta), weight, reason))
        options.append(choices_for_rule)
    if base.status != "INFEASIBLE":
        return base
    start = perf_counter()
    total = prod(map(len, options)) - 1
    if total > 50000:
        raise ValueError("Repair menu exceeds 50000 combinations. Narrow the menu.")
    variants = []
    for combo in product(*options):
        changes = tuple(e for e in combo if e)
        if not changes:
            continue
        cost = sum((Fraction(e.magnitude) * e.weight for e in changes), Fraction(0))
        rank = (
            (len(changes),)
            if mode == "count"
            else (cost,)
            if mode == "weighted"
            else (len(changes), cost)
        )
        variants.append((rank, changes, cost))
    found: list[tuple] = []
    attempts = unknown = 0
    import_seconds = 0.0
    unresolved = []
    for rank, edits, cost in sorted(variants, key=lambda v: v[0]):
        left = budget - (perf_counter() - start - import_seconds)
        if attempts >= limit or left <= 0:
            unresolved.append(rank)
            break
        changeset = {e.requirement: e.modified for e in edits}
        k = changeset.pop("n_splits", base.n_splits)
        updated = tuple(replace(r, value=changeset.get(r.id, r.value)) for r in rules.values())
        result = run(
            d,
            k,
            updated,
            replace(base.settings, time_limit=min(base.settings.time_limit, left)),
            mode == "lex",
            weights,
        )
        import_seconds += result.stats.get("import_seconds", 0.0)
        attempts += 1
        if result.status == "INFEASIBLE":
            continue
        if result.audit is None or (mode == "lex" and result.status != "OPTIMAL"):
            unknown += 1
            unresolved.append(rank)
        if result.audit is None:
            continue
        full = rank + ((result.objective,) if mode == "lex" else ())
        point = (len(edits), cost)
        if any(
            p[1][0] <= point[0] and p[1][1] <= point[1] and p[1] != point and p[0] < full
            for p in found
        ):
            continue
        found.append((full, point, edits, result))
        found.sort(key=lambda item: item[0])
        del found[8:]
    answers = []
    for full, point, edits, res in found:
        proven = full == found[0][0] and all(
            (v > full[:2] if mode == "lex" else v >= full) for v in unresolved
        )
        answers.append(
            Recommendation(
                edits,
                tuple(str(i) if isinstance(i, Fraction) else i for i in full),
                proven,
                replace(
                    res,
                    history={
                        "original_k": base.n_splits,
                        "original_rules": [vars(r).copy() for r in base.requirements],
                        "original_status": base.status,
                        "proof": base.prechecks or base.conflicts or (base.diagnosis,),
                        "mode": mode,
                        "menu": normalized,
                        "cost": [str(x) for x in full],
                        "priorities": dict(costs),
                        "minimum": proven,
                        "changes": [vars(e).copy() for e in edits],
                    },
                ),
            )
        )
    return replace(
        base,
        recommendations=tuple(answers),
        search={
            "mode": mode,
            "attempted": attempts,
            "total": total,
            "unresolved": unknown,
            "remaining": total - attempts,
            "seconds": perf_counter() - start,
            "import_seconds": import_seconds,
            "scope": "explicit finite menu only",
            "menu": normalized,
            "priorities": costs,
        },
    )
