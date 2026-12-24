# Interpreting a result

precheck() returns contradictions. An empty tuple is inconclusive. Checks include
unit count, indivisible maxima, class totals (including zero), positive component
counts, joint admissible intervals, overall proportions and summed lower and
upper capacities. Training minima become upper limits on validation contributions.

solve() returns a Result with status, original rules, overview, backend, settings,
elapsed seconds, prechecks, optional limit, statistics, objective/bound, audit and
assignment. split() yields fresh NumPy arrays. It raises SplitError with .report
when there is no verified assignment. analyze() adds diagnosis and optional repairs.

|Status|Interpretation|
|---|---|
|FEASIBLE|Audited witness, possibly without a balance proof|
|OPTIMAL|Audited witness plus optimality of the chosen integer score|
|INFEASIBLE|Necessary condition failed or CP-SAT proved impossibility|
|UNKNOWN|Limit, interruption or guard without proof or witness|
|SOLVER_ERROR|Invalid backend model or unexpected solver status|

Malformed arguments raise input exceptions. Internal exceptions propagate.
A feasible assignment alone can be very unbalanced. Set hard limits before using
optimize=True. Integer weights in size, groups, counts and proportions default to
one each. Zero omits that term. The score has no scientific meaning by itself.

## Auditing

audit_splits accepts pairs of integer position vectors, labels, groups, and a plan
or tuple of Rule objects. When using rules, pass the expected n_splits and the
original metadata explicitly. Otherwise K is inferred. Supplying a plan checks row
consistency and reuses its linkage. With required_metadata=["intervals"] missing
metadata prevents a pass. Unrequested metadata is out of scope. Private mode omits
raw group IDs. Labels and row positions can still be sensitive.

Fold counts and positive groups are computed on unique selected rows. The auditor
flags duplicates separately. It checks train/test intersections, complements,
unit integrity and validation multiplicity. max_size_deviation is max |K S−N|/N.
mean_proportion_error is the mean absolute validation prevalence error across
nonempty folds and labels. min_groups is a per-class minimum across validation folds.
group_overlap sums shared group counts over folds. violations counts emitted issues,
affected counts localized folds. A global issue may have no local index.
For one-hot data JS is half the sum of KL divergences in bits from the fold and
global distributions to their midpoint. Zero mass contributes zero. Empty folds
and nonexclusive targets have null JS. Statistics from failed audits are diagnostic.
