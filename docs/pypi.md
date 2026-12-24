# FoldPlanner

FoldPlanner checks grouped classification splits before you fit a model.
It counts the people, animals or recordings contributing to each class on
both sides of every split. If an assignment fails, you can ask whether
another assignment meets the same rules.

For example, a validation fold can contain many positive observations from
a single person. If you need recall to reflect at least two people, check
the number of contributors as well as the number of observations.

## Install

Python 3.10 or newer is required. The base package uses NumPy.

```sh
python -m pip install foldplanner
```

Use the `sklearn` extra to check scikit-learn splitters, `solver` for
exact search with OR-Tools, or `data` for pandas. For the example below,
install all three.

```sh
python -m pip install "foldplanner[all]"
```

## Check a split

This synthetic dataset contains six people. Each contributes both outcomes.

```python
from sklearn.model_selection import GroupKFold
import foldplanner as fp

y = [0, 1] * 6
groups = [person for person in range(6) for _ in range(2)]
check = fp.audit(GroupKFold(4), y, groups, min_groups_per_class=2)

if check.valid:
    cv = list(check.split())
else:
    print(check.status)
    print(check.audit.violations)
```

Four validation folds would require at least eight people. If three folds
are acceptable, you can test that policy directly.

```python
plan = fp.plan(y, groups, 3, min_groups_per_class=2)
result = plan.solve()
if result.assignment and result.audit.valid:
    cv = list(result.split())
    print(len(cv))  # 3
```

Pass the verified indices as `cv` on the same rows. For a reviewed split
that must survive row reordering, use stable IDs when saving and verifying it.

## Scope

If your existing grouped splitter meets your requirements, keep it.
A failed assignment alone cannot establish infeasibility, and a search
timeout can leave the answer unknown. Contributor counts do not establish
independence or rule out preprocessing leakage.

The source distribution includes the guides and reproducible studies in
`examples/harth/` and `examples/coverage/`. The studies use data from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
FoldPlanner is distributed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
