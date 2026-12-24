# FoldPlanner

[![Tests](https://github.com/SMukherjee2004/foldPlanner/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/SMukherjee2004/foldPlanner/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

**Check who contributes to each class in grouped cross-validation.**

In a wearable activity study, one validation fold contained 22 windows of seated,
inactive cycling. All 22 came from **one person**. Keeping people out of their
own training folds prevented subject overlap, but the recall for this activity
still described a single wearer.

FoldPlanner audits grouped classification splits before training. You can set
minimum numbers of distinct contributors for each class, check both sides of
every split, and look for a different assignment when the current one fails.

## When to use it

| Your situation | Start here |
| --- | --- |
| Repeated measurements from the same person, animal or recording | [Audit your existing splitter](docs/audit.md). Keep it if it passes. |
| Class coverage and fold size requirements conflict | [Specify the rules](docs/constraints.md) and check whether any assignment satisfies them. |
| A collaborator needs to reproduce a reviewed split after rows move | [Save and verify the assignment](docs/saved_evaluations.md) with stable row IDs. |

For ordinary group separation, start with scikit-learn. Across
[seven public datasets](examples/coverage/README.md), a count check and
default StratifiedGroupKFold reached the same 14 decisions as FoldPlanner.
[Compare the options](docs/choosing.md) before adding a dependency.

## Install from source

Use Python 3.10 or newer in a virtual environment. From the project root,
install the extras you need.

| Task | Command |
| --- | --- |
| Audit index pairs and replay saved folds with NumPy | `python -m pip install .` |
| Audit a scikit-learn splitter | `python -m pip install ".[sklearn]"` |
| Run exact search or optimization with OR-Tools | `python -m pip install ".[solver]"` |
| Work with pandas DataFrames | `python -m pip install ".[data]"` |
| Run the walkthrough and offline studies below | `python -m pip install ".[all]"` |

## Audit before training

In this example, six subjects contribute one observation of each class. We want at least
two subjects per class in every validation fold. Replace the synthetic labels
and subject IDs with your own aligned arrays.

```python
import foldplanner as fp
from sklearn.model_selection import GroupKFold

y = [0, 1] * 6
groups = [i // 2 for i in range(12)]
check = fp.audit(GroupKFold(4), y, groups, min_groups_per_class=2)

if check.valid:
    cv = list(check.split())  # Pass cv to cross_validate on these same rows.
else:
    print(check.status)  # INVALID_ASSIGNMENT
    print(check.audit.violations)
```

A failed audit only describes those indices. Here four folds would require
at least eight subjects, so changing the seed cannot help. If the study
allows fewer folds, give the diagnostic search an explicit menu.

```python
report = check.diagnose(allowed_folds=[3, 2], mode="weighted")
print(report.status)  # INFEASIBLE for the original four-fold request
print(report.recommendations[0].changes)

# After reviewing the proposed change on this example
selected = report.select(0)
assert selected.n_splits == 3 and selected.audit.valid
cv = list(selected.split())
```

For real data, inspect the status and available recommendations before selecting
one. A timeout can leave feasibility unresolved. For the complete save and
replay example, run `python examples/quickstart.py`.

## Evidence from real recordings

### Can every activity be evaluated in every fold?

We evaluated five folds on 24,717 five-second windows, 22 wearers and 12
activities from [UCI HARTH](https://archive.ics.uci.edu/dataset/779/harth).
We required two validation wearers per activity, except for standing, inactive
cycling. Only five people contributed that activity, so we explicitly accepted
one per fold. Each training fold still needed two wearers per activity.

| Assignment | Folds meeting every validation minimum | Activity–fold pairs below minimum | Pairs with no examples |
| --- | ---: | ---: | ---: |
| GroupKFold | 2/5 | 5/60 | 2/60 |
| StratifiedGroupKFold | 3/5 | 3/60 | 2/60 |
| FoldPlanner | 5/5 | 0/60 | 0/60 |

All three kept wearers separate and fold sizes within 10% of target.
A custom three-swap repair also succeeded from either default split.
Two FoldPlanner folds contained just one window of the rarest activity.
Coverage makes recall computable. It cannot guarantee a reliable estimate
or higher accuracy.

[Inspect the counts, competing methods and classifier results](examples/harth/README.md).

### Is it worth trying more seeds?

In a separate [smartphone activity example](examples/coverage/README.md),
every participant performed every activity. Even so, no five-fold split
could keep all six activity counts within 5% of their targets while holding
out four or five people per fold. FoldPlanner proved infeasibility.
Checking all 20,349 possible five-person groups independently confirmed it.
At 10%, FoldPlanner and a custom swap search both found solutions.

Run the studies offline from the source tree with the `all` extra.

```sh
python examples/harth/study.py
python examples/coverage/compare.py
python examples/coverage/balance.py
```

## Why observation counts can conflict with subject counts

In this synthetic example, eight subjects contribute 30 observations each.
Their positive counts are 30, 10, 10, 10, 0, 0, 0 and 0. Two equal-size
folds allow 35 distinct partitions after ignoring fold names.

| Requirement | Positives per fold | Subjects contributing positives per fold |
| --- | --- | --- |
| Equal positive counts | 30 and 30 | 1 and 3 |
| Two positive subjects in each fold | 40 and 20 | 2 and 2 |

The person with 30 positives must share a fold with someone contributing at
least 10 more. The [enumeration](examples/subject_support_tradeoff.py)
checks every partition and verifies the smallest feasible change among
three proposed count ranges.

```sh
python examples/subject_support_tradeoff.py
```

## Guides and limits

Start with the [examples](docs/quickstart.md), [Python audit guide](docs/audit.md)
or [CSV command line](docs/cli.md). For a NumPy-only check, run
`python examples/core_audit.py`.

FoldPlanner checks complementary grouped K-fold splits. Distinct IDs cannot
establish statistical independence. The audit cannot detect preprocessing
leakage or unknown relationships. Keep saved evaluations private because
they may reveal labels and row identities. See [limitations](docs/limitations.md).

## License

FoldPlanner is distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The [HARTH](examples/harth/README.md) and [coverage](examples/coverage/README.md)
guides credit the public datasets and describe the separate
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms for derived data.
