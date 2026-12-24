# Specifying requirements

Pass 1D string or integer labels and group IDs. Rows align by position. Group IDs
may repeat. Labels can be noncontiguous. An N by C binary matrix explicitly
indicates multilabel targets. Use classes in column order, otherwise labels are
zero-based column numbers. With 1D labels, classes declares the universe including
absent labels. Without it, first-seen order applies. All-zero rows are retained.
Use a list of target column names with a DataFrame. Duplicate indices or column
names in that interface are rejected. Array inputs ignore any pandas indices.
Blank IDs, missing values, float identifiers, boolean IDs, nonbinary matrices,
undeclared classes, negative minima and empty data are invalid. Convert integral
float identifiers explicitly after checking missing values.

Plan creation accepts classes, links (pairs of zero-based row positions),
group_links (pairs of original IDs), intervals (one recording, start, end triple per
row), random_state, workers, deterministic, checks, symmetry and time_limit.
All links are mandatory. Times are finite numeric positions with start < end.
Give globally distinct recording keys when session IDs are reused. Transitive
overlap is binding. These rules do not establish chronology or biological independence.

|Call|Effect in every fold|
|---|---|
|require_class_coverage(partition="validation")|One sample of each class|
|require_min_samples(label=None, minimum=1, partition="validation")|Minimum rows for one or all labels|
|require_min_groups with the same arguments|Minimum original positive groups|
|limit_fold_size_deviation(0.1)|Inclusive relative sample bounds|
|require("size", [a,b])|Absolute validation rows|
|require("groups", [a,b])|Absolute validation groups|
|require("counts", [a,b], label)|Class row count|
|require("proportions", [a,b], label)|Within-fold prevalence in [0,1]|

Partition may also be "training". The two minimum helpers combine repeated
floors by maximum. Direct require rejects duplicate keys. Lower > upper is invalid.
Well-formed but jointly impossible intervals yield INFEASIBLE. Multiple different
requirements are conjunctive. Inspect plan.rules for IDs. Canonical rule kinds
for minima are validation_samples, validation_groups, training_samples and
training_groups. size_tolerance is the canonical relative rule.
