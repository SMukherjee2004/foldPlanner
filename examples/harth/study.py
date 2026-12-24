"""Compare grouped validation on HARTH. The default run uses only the bundled counts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

import foldplanner as fp

HERE = Path(__file__).resolve().parent
BASELINES = (GroupKFold, StratifiedGroupKFold)


def load_counts():
    counts = pd.read_csv(HERE / "counts.csv", index_col="wearer")
    counts.columns = counts.columns.astype(int)
    return counts


def expand(counts):
    """Recover group/label frequencies only. These row indices cannot address sensor data."""
    keys = np.repeat(counts.index.to_numpy(), counts.sum(axis=1).to_numpy())
    labels = np.repeat(np.tile(counts.columns, len(counts)), counts.to_numpy().ravel())
    return pd.DataFrame({"wearer": keys, "native": labels})


def plan_for(y, groups, k, minima):
    plan = fp.plan(
        y,
        groups,
        k,
        min_groups_per_class=minima,
        training_groups=2,
        size_tolerance=0.10,
        random_state=0,
        workers=1,
        time_limit=60,
    )
    n = len(np.unique(groups))
    return plan.require("groups", [n // k, (n + k - 1) // k])


def assignments(pairs, groups, index):
    """Map each wearer to a one-based validation fold."""
    label = np.zeros(len(groups), dtype=int)
    for fold, (_, val) in enumerate(pairs, 1):
        label[val] = fold
    people, first = np.unique(groups, return_index=True)
    result = pd.Series(label[first], index=people).loc[index]
    if (label == 0).any() or not np.array_equal(result.loc[groups].to_numpy(), label):
        raise ValueError("Incomplete or split wearer")
    return result


def measure(counts, folds, k, minima):
    """Recount each split from the wearer table, independently of the solver."""
    mask = np.arange(1, k + 1)[:, None] == folds.to_numpy()
    windows = mask @ counts.to_numpy()
    support = mask @ (counts.to_numpy() > 0).astype(int)
    train = (counts.to_numpy() > 0).sum(axis=0) - support
    n = len(counts)
    sizes = windows.sum(axis=1)
    gap = np.abs(k * sizes - sizes.sum())
    people = mask.sum(axis=1)
    below = support < [minima[c] for c in counts.columns]
    valid = (
        not below.any()
        and train.min() >= 2
        and 10 * gap.max() <= sizes.sum()
        and people.min() >= n // k
        and people.max() <= (n + k - 1) // k
    )
    metrics = {
        "folds_meeting_minima": int((~below.any(axis=1)).sum()),
        "below_minimum": int(below.sum()),
        "missing": int((support == 0).sum()),
        "max_size_gap_pct": round(100 * float(gap.max()) / sizes.sum(), 5),
        "passed": bool(valid),
    }
    return metrics, windows, support, train


def shuffle_trials(y, groups, counts, minima):
    for cls in BASELINES:
        seen = {}
        for seed in range(100):
            cv = cls(5, shuffle=True, random_state=seed)
            folds = assignments(cv.split(y, y, groups), groups, counts.index)
            key = tuple(sorted(tuple(folds.index[folds == i]) for i in range(1, 6)))
            metrics, *_ = measure(counts, folds, 5, minima)
            yield {
                "method": cls.__name__,
                "seed": seed,
                "partition": seen.setdefault(key, len(seen) + 1),
                **metrics,
                "wearers_by_fold": "|".join("+".join(ids) for ids in key),
            }


def predict(x, y, pairs):
    pred = np.empty_like(y)
    for train, val in pairs:
        tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=0)
        tree.fit(x[train], y[train])
        pred[val] = tree.predict(x[val])
    return pred


def compare(rows, column, k, counts, features, check, seeds, output):
    y = rows[column].to_numpy()
    groups = rows.wearer.to_numpy()
    scenario = f"{column}{k}"
    # Add the rules in numeric order, as in the original experiment.
    minima = dict.fromkeys(sorted(counts.columns), 2)
    if scenario == "native5":
        strict = plan_for(y, groups, k, minima)
        print("Two wearers for every activity:", *strict.precheck())
        if strict.solve().status != "INFEASIBLE":
            raise ValueError("Unexpected strict result")
        # Explicit study decision. Only five wearers have any class-140 windows.
        minima[140] = 1

    plan = plan_for(y, groups, k, minima)
    methods = {cls.__name__: list(cls(k).split(y, y, groups)) for cls in BASELINES}
    result = plan.solve()
    if not result.assignment:
        raise RuntimeError(f"No verified assignment: {result.status}")
    methods["FoldPlanner"] = list(result.split())
    mapping = pd.DataFrame(index=counts.index)
    summary, cells = [], []
    for method, pairs in methods.items():
        mapping[method] = assignments(pairs, groups, counts.index)
        metrics, windows, support, train = measure(counts, mapping[method], k, minima)
        audit = fp.audit_splits(pairs, y, groups, plan)
        if audit.valid != metrics["passed"] or (method == "FoldPlanner" and not audit.valid):
            raise ValueError(f"Audit mismatch for {method}")

        pred = None
        if features is not None:
            pred = predict(features, y, pairs)
            metrics["pooled_macro_f1"] = round(
                f1_score(y, pred, average="macro", zero_division=0), 6
            )
        summary.append({"method": method, **metrics})
        for f, (_, val) in enumerate(pairs):
            for j, code in enumerate(counts.columns):
                cell = {
                    "method": method,
                    "fold": f + 1,
                    "code": code,
                    "windows": windows[f, j],
                    "wearers": support[f, j],
                    "train_wearers": train[f, j],
                    "minimum": minima[code],
                }
                if pred is not None:
                    selected = val[y[val] == code]
                    tp = int((pred[selected] == code).sum())
                    cell.update(
                        true_positives=tp, recall=tp / len(selected) if len(selected) else None
                    )
                cells.append(cell)
    totals = pd.DataFrame(summary)
    detail = pd.DataFrame(cells)
    print(f"\n{scenario} ({len(y):,} windows, {len(counts)} wearers)")
    print(totals.to_string(index=False))
    if output:
        totals.to_csv(output / f"{scenario}_summary.csv", index=False)
        mapping.to_csv(output / f"{scenario}_folds.csv")
        detail.to_csv(output / f"{scenario}_cells.csv", index=False)
    if scenario == "native5":
        print("\nSeated, inactive cycling (130)")
        print(
            detail.loc[detail.code == 130, ["method", "fold", "windows", "wearers"]].to_string(
                index=False
            )
        )
        if check:
            reference = pd.read_csv(HERE / "folds.csv", index_col="wearer")
            pd.testing.assert_frame_equal(mapping, reference, check_dtype=False)
            print("All 66 wearer assignments match folds.csv.")
        if seeds:
            trials = pd.DataFrame(shuffle_trials(y, groups, counts, minima))
            if output:
                trials.to_csv(output / "seeds.csv", index=False)
            for name, runs in trials.groupby("method"):
                print(
                    name,
                    runs.partition.nunique(),
                    "distinct partitions,",
                    (runs.missing == 0).sum(),
                    "covered every activity,",
                    runs.passed.sum(),
                    "passed out of",
                    len(runs),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--archive", type=Path, help="Use an existing UCI HARTH ZIP for the full study"
    )
    source.add_argument(
        "--download", action="store_true", help="Fetch the UCI ZIP for the full study"
    )
    parser.add_argument("--seeds", action="store_true", help="Try shuffled seeds 0 through 99")
    parser.add_argument("--check", action="store_true", help="Check exact five-fold assignments")
    parser.add_argument("--out", type=Path, help="Write detailed CSVs into this directory")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    counts = load_counts()
    features = None
    if args.archive or args.download:
        from prepare import FEATURES, build

        archive = args.archive or Path("outputs/harth/harth.zip")
        rows, stats = build(archive, args.download)
        observed = pd.crosstab(rows.wearer, rows.native).loc[:, counts.columns]
        pd.testing.assert_frame_equal(counts, observed, check_names=False, check_dtype=False)
        features = rows[FEATURES].to_numpy()
        if args.out:
            stats.to_csv(args.out / "processing.csv", index=False)
    else:
        rows = expand(counts)
    compare(rows, "native", 5, counts, features, args.check, args.seeds, args.out)
    compare(rows, "native", 2, counts, features, False, False, args.out)
    if features is not None:
        pooled = pd.crosstab(rows.wearer, rows.activity)
        compare(rows, "activity", 5, pooled, features, False, False, args.out)


if __name__ == "__main__":
    main()
