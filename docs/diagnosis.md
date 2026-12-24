# From a failed assignment to a decision

`check.diagnose()` keeps passing folds intact. For a failed assignment it first attempts the same policy. A different FEASIBLE assignment may move many records. FoldPlanner has no minimum-movement objective. Missing required metadata must be provided before proceeding.

Use `fp.plan(y, groups, n_splits, ...)` with the convenience minima in [audit](audit.md) or build [advanced requirements](constraints.md). A plan precheck can prove a contradiction. Passing it is inconclusive. The following solve strategies are available.

| Strategy | Work |
|---|---|
| hybrid, default | Audit a cyclic assignment and a greedy candidate over indivisible units. Keep a verified candidate, falling back to exact search if necessary. |
| constructive | Same audited candidates, then UNKNOWN if neither works and no precheck proved impossibility |
| exact | Request the original CP-SAT feasibility search directly after prechecks. A witness can be poorly balanced. |
| hinted | Try construction and continue into exact search with a hint if available. Useful for comparison. |

The greedy order uses decreasing normalized vector length. Each placement minimizes the increase in squared relative loads over size, group, count and supporting-group columns. Default selection favors fewer classes missing from one or more folds, then lower rounded balance score. Zero score can short-circuit. No soft preference creates a hard constraint. `optimize=True` requests the existing [integer objective](mathematical_formulation.md) and ranks candidates by that objective alone. Valid incumbents survive exact-search timeouts. FEASIBLE leaves optimality open. OPTIMAL refers only to the declared rounded objective. UNKNOWN means neither a witness nor a contradiction was obtained. Errors are distinct.

The soft time limit starts after aggregation, funds construction, candidate checks and model creation, then sets remaining CP-SAT search time. A stage already in progress and mandatory final audit can finish after the budget. Diagnosis and repair have separate limits. Backend import is recorded as import_seconds and included in elapsed time, outside the search and menu budgets. Measure full wall time outside plan construction. Inspect stats for precheck, construction, audit, model and solver times where applicable. Construction can add overhead. The one-million-variable guard remains conservative.

For INFEASIBLE, read prechecks and conflicts. Inclusion-minimal means each rule is necessary within that conflict under fixed background assumptions. Interruption may leave only a sufficient conflict. See [how conflicts are identified](conflict_diagnosis.md) and [how to permit repairs](repairs.md).

If CP-SAT reports an invalid model or raises a runtime error after construction
found a verified assignment, the result retains that witness as `FEASIBLE`.
Inspect `limit` and `stats["solver_error"]` before relying on the search.
The elapsed time in the base result covers its solve. Time the entire
`analyze()` call separately to include conflict and repair work.
