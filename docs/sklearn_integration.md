# Using scikit-learn

Install the sklearn extra for audit, or all for solver-backed generation. See [the pipeline](../examples/sklearn_pipeline.py).
ConstrainedGroupKFold supports n_splits, min_groups_per_class,
min_samples_per_class, training_minimum (samples), fold_size_tolerance, optimize,
random_state and time_limit. Its get_n_splits returns the requested count.

Pass groups=groups to cross_val_score and cross_validate. When metadata routing is
enabled use params={"groups":groups} instead. For GridSearchCV and RandomizedSearchCV
pass groups to fit. No relaxed plan is automatically applied. SplitError.report contains the
diagnosis when available. For custom links and richer rules pass list(result.split())
as cv. Always fit imputation, scaling, feature selection and any augmentation inside
the training workflow. The splitter cannot inspect their provenance.
