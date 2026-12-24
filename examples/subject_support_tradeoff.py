"""Eight subjects, equal total observations, two conflicting requirements."""

from itertools import combinations

import numpy as np

import foldplanner as fp


def fixture():
    counts = [30, 10, 10, 10, 0, 0, 0, 0]
    groups = np.repeat(np.arange(8), 30)
    y = np.array([int(i < n) for n in counts for i in range(30)])
    return y, groups


def frontier():
    points = {}
    for extra in combinations(range(1, 8), 3):
        left = {0, *extra}
        contributors = len(left & {0, 1, 2, 3})
        observations = 30 + 10 * (contributors - 1)
        key = (abs(2 * observations - 60), abs(2 * contributors - 4))
        points[key] = points.get(key, 0) + 1
    assert sum(points.values()) == 35 and points == {
        (0, 2): 4,
        (20, 0): 18,
        (40, 2): 12,
        (60, 4): 1,
    }
    return points


def run():
    y, g = fixture()
    first = np.isin(g, [0, 4, 5, 6])
    pairs = [(np.flatnonzero(~m), np.flatnonzero(m)) for m in (first, ~first)]
    p = fp.plan(
        y,
        g,
        2,
        min_groups_per_class=2,
        training_samples=1,
        min_samples_per_class=1,
        size_tolerance=0,
    )
    p.require("counts", [30, 30], 1)
    a = fp.audit_splits(pairs, y, g, p)
    assert not a.valid
    print(
        "Existing validation counts",
        [(f["validation"]["counts"][0], f["validation"]["positive_groups"][0]) for f in a.folds],
    )
    r = p.analyze(relax={p.rules[-1]: [[25, 35], [20, 40], [15, 45]]}, mode="weighted")
    assert r.status == "INFEASIBLE" and not r.prechecks
    print(r.status, r.conflicts)
    rec = r.recommendations[0]
    assert rec.minimum and rec.changes[0].modified == (20, 40)
    chosen = r.select(0)
    print("Selected", rec.changes[0].modified, "verified", chosen.audit.valid)
    print(
        "Repaired validation counts",
        [(int(y[v].sum()), len(set(g[v][y[v] == 1]))) for _, v in chosen.split()],
    )
    print("All partitions by absolute gaps", frontier())
    return chosen


if __name__ == "__main__":
    run()
