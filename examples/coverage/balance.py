"""Exploratory check of activity count bounds on the official smartphone HAR training set."""

from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

import foldplanner as fp


def load():
    counts = np.loadtxt(Path(__file__).with_name("train.csv"), delimiter=",", skiprows=1, dtype=int)
    groups = np.repeat(np.arange(len(counts)), counts.sum(axis=1))
    y = np.repeat(np.tile(np.arange(1, 7), len(counts)), counts.ravel())
    return counts, y, groups


def bounds(counts, pct):
    total = counts.sum(axis=0)
    return ((100 - pct) * total + 499) // 500, ((100 + pct) * total) // 500


def loss(counts, assignment, lo, hi):
    mask = np.arange(5)[:, None] == assignment
    if sorted(mask.sum(axis=1)) != [4, 4, 4, 4, 5]:
        raise ValueError("Unexpected participant counts")
    actual = mask @ counts
    return int((np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)).sum())


def mapping(pairs, groups):
    fold = np.full(groups.max() + 1, -1)
    for i, (_, valid) in enumerate(pairs):
        fold[groups[valid]] = i
    return fold


def swaps(counts, start, lo, hi):
    """Steepest decrease in total count violations. Strict improvement only."""
    assignment = start.copy()
    score = loss(counts, assignment, lo, hi)
    while score:
        best = score
        move = None
        for i, j in combinations(range(len(counts)), 2):
            if assignment[i] == assignment[j]:
                continue
            trial = assignment.copy()
            trial[i], trial[j] = assignment[j], assignment[i]
            value = loss(counts, trial, lo, hi)
            if value < best:
                best = value
                move = trial
        if move is None:
            break
        score, assignment = best, move
    return score


def main():
    counts, y, groups = load()
    # One validation fold must have five participants. This is a necessary test only.
    candidates = np.array(list(combinations(range(len(counts)), 5)))
    totals = counts[candidates].sum(axis=1)
    defaults = [
        mapping(cls(5).split(y, y, groups), groups) for cls in (GroupKFold, StratifiedGroupKFold)
    ]
    for pct in (5, 10, 15, 25):
        lo, hi = bounds(counts, pct)
        eligible = np.all((totals >= lo) & (totals <= hi), axis=1).sum()
        plan = fp.plan(y, groups, 5, time_limit=60, random_state=0, workers=1)
        plan.require("groups", [4, 5])
        for i, (a, b) in enumerate(zip(lo, hi, strict=True), 1):
            plan.require("counts", [int(a), int(b)], i)
        res = plan.solve()
        print(f"{pct}%: {eligible}/{len(totals)} five-person subsets meet all six bounds.")
        for name, assignment in zip(("GroupKFold", "StratifiedGroupKFold"), defaults, strict=True):
            print(
                name,
                "total violation",
                loss(counts, assignment, lo, hi),
                "after swaps",
                swaps(counts, assignment, lo, hi),
            )
        print("FoldPlanner", res.status, res.backend)
        if res.assignment:
            pairs = list(res.split())
            if not fp.audit_splits(pairs, y, groups, plan).valid or loss(
                counts, mapping(pairs, groups), lo, hi
            ):
                raise ValueError("Returned assignment failed independent count verification")
            print([np.unique(groups[val]).tolist() for _, val in pairs])
        if not eligible and res.status != "INFEASIBLE":
            raise ValueError("Compare with the five-person impossibility certificate")


if __name__ == "__main__":
    main()
