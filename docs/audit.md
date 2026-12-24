# Audit once before training

Use `fp.audit(splits, y, groups)` with a cross-validator, a single-use iterator or a list of positional train/test pairs. Pass X explicitly when the splitter needs real features. A splitter is invoked once. The wrapper copies the resulting indices. A successful `list(check.split())` yields independent copies for sklearn. The older `audit_splits` function returns just the detailed Audit and accepts an existing plan. `fp.audit(path, y, groups, sample_ids=ids)` delegates to [verification](saved_evaluations.md).

The report distinguishes PASS, INVALID_ASSIGNMENT and UNAVAILABLE. Check `check.audit.violations`, `affected_folds`, `unavailable`, `metrics` and `folds`. Request mandatory auxiliary checks with required_metadata. The structural audit checks bounds, duplication, complete complementary partitions, each row used exactly once for validation, disjoint original groups, explicit links and half-open overlap windows. Missing required metadata blocks reuse. Data validation errors raise exceptions. A failed assignment leaves feasibility undetermined.

A uniform integer or a class-to-minimum dictionary works for min_groups_per_class, min_samples_per_class, training_groups and training_samples. Use size_tolerance for a hard relative bound. For binary ROC AUC require both outcomes in validation. Specify training class coverage for estimators that require it. For indicator matrices each column represents its positive label. Include negative indicators separately where needed.

## Reading each class

In training and validation, counts are observations and positive_groups are distinct original group IDs contributing those rows. mean_per_contributor divides the former by the latter. max_share is the largest contributor's fraction. effective_contributors is the reciprocal of the sum of squared subject shares. With 30 positives from one subject it is 1. With three subjects providing ten each it is 3. It is undefined for zero support. This is a concentration measure. It does not estimate statistical effective sample size.

Advisories cover missing labels, single contributing groups, largest shares above one half and row or group deviations over 35%. See the full warnings list in metrics. Only explicit policy and structural checks affect validity. Check the distinction between linked assignment units and original subjects. IDs alone cannot prove independence.
