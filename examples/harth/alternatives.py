"""Compare saved HARTH partitions with a post-hoc swap heuristic and optional packages."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from study import HERE, assignments, expand, load_counts, measure, plan_for

import foldplanner as fp


def assess(counts, folds, minimum):
    metrics, _, _, training = measure(counts, folds, 5, minimum)
    metrics["min_training"] = int(training.min())
    return metrics


def repair(counts, initial, minimum):
    """Take the first best improving pair, preserving size and training coverage."""
    current = initial.copy()
    trace = [assess(counts, current, minimum)["below_minimum"]]
    swaps = []
    while trace[-1]:
        best = trace[-1]
        chosen = None
        for a, b in combinations(sorted(counts.index), 2):
            if current[a] == current[b]:
                continue
            candidate = current.copy()
            candidate[a], candidate[b] = current[b], current[a]
            score = assess(counts, candidate, minimum)
            if score["max_size_gap_pct"] > 10 or score["min_training"] < 2:
                continue
            if score["below_minimum"] < best:
                best = score["below_minimum"]
                chosen = (a, b)
        if chosen is None:
            break
        a, b = chosen
        current[a], current[b] = current[b], current[a]
        trace.append(best)
        swaps.append(chosen)
    return current, trace, swaps


def pairs_for(groups, assignment):
    folds = assignment.loc[groups].to_numpy()
    return [(np.flatnonzero(folds != i), np.flatnonzero(folds == i)) for i in range(1, 6)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", action="store_true", help="Also run foldaudit and splitkit")
    args = parser.parse_args()
    counts = load_counts()
    rows = expand(counts)
    y, g = rows.native.to_numpy(), rows.wearer.to_numpy()
    minimum = {int(c): 1 if c == 140 else 2 for c in sorted(counts.columns)}
    plan = plan_for(y, g, 5, minimum)
    original = pd.read_csv(HERE / "folds.csv", index_col="wearer")
    results = {}
    for name in ("GroupKFold", "StratifiedGroupKFold"):
        results[name] = original[name]
        repaired, trace, swaps = repair(counts, original[name], minimum)
        print(name, "violations", trace, "swaps", swaps)
        results[name + " + swaps"] = repaired
    results["FoldPlanner"] = original.FoldPlanner
    if args.packages:
        import foldaudit
        import splitkit

        for name in original:
            report = foldaudit.audit(pairs_for(g, original[name]), y=y, groups=g)
            print("foldaudit", name, report.verdict, flush=True)
            print(report.text)
        for strategy, limits in [
            ("annealing", {"max_evals": 100000}),
            ("exact", {"time_budget": 60}),
        ]:
            split = splitkit.split(
                groups=g, y=y, ratios=[0.2] * 5, strategy=strategy, seed=0, **limits
            )
            parts = list(split.to_indices().values())
            if len(parts) != 5 or not np.array_equal(
                np.sort(np.concatenate(parts)), np.arange(len(y))
            ):
                raise ValueError("Incomplete partition")
            results["splitkit " + strategy] = assignments(
                ((None, v) for v in parts), g, counts.index
            )
            print(strategy, "proved optimal:", split.proved_optimal, flush=True)

    for name, folds in results.items():
        metrics = assess(counts, folds, minimum)
        audit = fp.audit_splits(pairs_for(g, folds), y, g, plan)
        if audit.valid != metrics["passed"]:
            raise ValueError(f"Audit disagrees with direct counts for {name}")
        _, windows, _, _ = measure(counts, folds, 5, minimum)
        target = counts.sum(axis=0).to_numpy() / 5
        metrics["mean_class_gap_pct"] = round(float(100 * np.mean(abs(windows / target - 1))), 2)
        print(name, metrics, flush=True)


if __name__ == "__main__":
    main()
