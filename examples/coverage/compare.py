"""Compare simple support checks with FoldPlanner on aggregate UCI group counts."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import foldplanner as fp

HERE = Path(__file__).resolve().parent


def simple(y, groups, minimum):
    labels = np.unique(y)
    if any(len(np.unique(groups[y == c])) < 5 * minimum for c in labels):
        return "INFEASIBLE"
    for train, valid in StratifiedGroupKFold(5).split(y, y, groups):
        if minimum == 2 and abs(5 * len(valid) - len(y)) * 5 > len(y):
            return "UNRESOLVED"
        for idx in (valid, train):
            for c in labels:
                if len(np.unique(groups[idx][y[idx] == c])) < minimum:
                    return "UNRESOLVED"
    return "PASS"


def compare(path):
    table = np.loadtxt(path, delimiter=",", skiprows=1, dtype=int)
    for dataset in np.unique(table[:, 0]):
        _, group, label, count = table[table[:, 0] == dataset].T
        groups = np.repeat(group, count)
        y = np.repeat(label, count)
        for m in (2, 1):
            baseline = simple(y, groups, m)
            plan = fp.plan(
                y,
                groups,
                5,
                min_groups_per_class=m,
                training_groups=m,
                size_tolerance=0.2 if m == 2 else None,
                time_limit=60,
                workers=1,
                random_state=0,
            )
            result = plan.solve()
            status = result.status
            if result.assignment:
                if not fp.audit_splits(result.split(), y, groups, plan).valid:
                    raise ValueError("Assignment failed verification")
                status = "PASS"
            yield int(dataset), m, baseline, status


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Require agreement on all 14 cases")
    args = ap.parse_args()
    rows = list(compare(HERE / "counts.csv"))
    print("UCI ID  minimum  count + default  FoldPlanner")
    for number, minimum, simple_result, planner_result in rows:
        print(f"{number:6}  {minimum:7}  {simple_result:15}  {planner_result}")
    if args.check and (
        len(rows) != 14 or any(a != b or a not in ("PASS", "INFEASIBLE") for _, _, a, b in rows)
    ):
        raise SystemExit("Results differ from the study. Check versions and inspect the policies.")
