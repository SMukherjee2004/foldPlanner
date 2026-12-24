# Run the examples

Run these scripts from the repository root in an activated Python 3.10+
environment. The HARTH and coverage studies use public data. The remaining
examples use synthetic data.

## Audit with NumPy alone

```sh
python -m pip install .
python examples/core_audit.py
```

The [core example](../examples/core_audit.py) checks an iterator of train/test
indices, saves the assignment and verifies it against stable row IDs.
[Audit existing splits](../examples/audit_existing_splits.py) shows how
changing group membership can invalidate the same indices.

## Diagnose a split

```sh
python -m pip install ".[all]"
python examples/quickstart.py
```

The [walkthrough](../examples/quickstart.py) tries four folds, selects three
and replays the saved assignment after reversing the rows. The last line
is `full True False`. The IDs matched, the selected policy passed and the
original four-fold policy failed.

## Audit a real activity-recognition dataset

After installing `.[all]`, run `python examples/harth/study.py`. The bundled
counts let you compare both scikit-learn defaults with FoldPlanner offline.
See the [HARTH case study](../examples/harth/README.md) for the data source,
pinned dependencies and full experiment.

## Decide whether a solver helps

Follow the [selection guide](choosing.md) to audit an existing pipeline.
Use the [seven-dataset comparison](../examples/coverage/README.md) to see
where counting groups suffices and where tight class-count bounds require
a separate check.

```sh
python examples/harth/alternatives.py
python examples/coverage/compare.py
python examples/coverage/balance.py
```

## Choose an example

| Task | Script |
| --- | --- |
| Plan folds with class coverage | [basic_usage.py](../examples/basic_usage.py) |
| Count groups supporting a rare class | [rare_class_coverage.py](../examples/rare_class_coverage.py) |
| Diagnose too few groups for five folds | [infeasible_evaluation.py](../examples/infeasible_evaluation.py) |
| Compare the costs of permitted changes | [constraint_relaxation.py](../examples/constraint_relaxation.py) |
| Explore a conflict between class balance and group support | [subject_support_tradeoff.py](../examples/subject_support_tradeoff.py) |
| Use a pandas DataFrame | [multiclass_groups.py](../examples/multiclass_groups.py) |
| Specify a multilabel indicator matrix | [multilabel_groups.py](../examples/multilabel_groups.py) |
| Keep overlapping observations together | [overlapping_windows.py](../examples/overlapping_windows.py) |
| Group synthetic recordings by patient | [biomedical_groups.py](../examples/biomedical_groups.py) |
| Fit a pipeline within each fold | [sklearn_pipeline.py](../examples/sklearn_pipeline.py) |
| Write reports under `outputs/` | [generate_report.py](../examples/generate_report.py) |

For CSV files, try the [command line walkthrough](cli.md). To define
requirements for a new dataset, start with [your first plan](getting_started.md).
