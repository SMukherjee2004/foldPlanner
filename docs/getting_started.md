# First plan

Install locally with `python -m pip install ".[all]"`. In the
[basic example](../examples/basic_usage.py), each patient supplies both classes.
Requiring two positive patients per class in each of two folds forces each
validation set to contain two patients. Call solve for indices or analyze to
explain an impossible plan. A bare plan enforces only group integrity, explicit
linkage and nonempty partitions. Add balance constraints as needed.

For a DataFrame use `EvaluationPlan(df, "label", "patient", n_splits=5)`.
For arrays use `EvaluationPlan.from_arrays(y, groups, 5)`. For a uniform floor
use `analyze_split(y, groups, 5, min_groups_per_class=2)`. Plans are mutable
builders. Results refer to the specification at solve time. Read the
[constraint reference](constraints.md), [status guide](feasibility.md) and
[repair policy](relaxation_engine.md) before applying an alternative.
