# Explicit permission and cost

The default relax=None generates no changes. Supply a dictionary mapping exact
rule IDs or n_splits to lists of allowed replacements. For instance,
`{"n_splits":[4,3],"validation_groups:'seizure'":[1]}`. A bound moves outward
with both endpoints specified, such as `{"groups":[[2,6],[1,7]]}`. List
only scientifically acceptable alternatives. Structural keys cannot be edited.

Each unchanged rule costs zero. A change costs its absolute distance in native
units times its positive integer priority (costs, default 1). For intervals add
both endpoint movements. Tolerance and prevalence use fractions, so weight 100
prices each percentage point as one. A K reduction by two costs two at weight one.
Absolute values from different units require a deliberate choice of priorities.

- count minimizes the number of changed canonical requirements.
- weighted minimizes the exact rational sum of costs.
- lex minimizes count, then weighted cost, then the integer balance objective.

Candidates are ordered by the first applicable costs. Each is independently solved
and audited with the full modified specification. Only witnessed solutions are
returned. The original status remains INFEASIBLE. Inspect recommendation.solution
and explicitly select its split() to adopt a change. Recommendations include
original, modified, magnitude, weight, reason, cost and audit. A minimum flag is
relative to this finite menu. It requires ruling out cheaper candidates and, for
lex, proving the balance stage against cost ties. No monotonicity in K is assumed.

At most 50,000 combinations can be prepared. Default max_candidates=64 and
repair_seconds=10. The search reports attempted, unresolved and remaining. The
shortlist retains at most eight, pruning some dominated edits. It is not a complete
Pareto front. A verified alternative can lack a proof of minimality. Changing K
also changes training sizes and any K-dependent bounds. Review composition before
adoption.
