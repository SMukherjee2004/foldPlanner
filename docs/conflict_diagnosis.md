# Understanding a conflict

K, nonempty folds, all assignments, group identity and links form the fixed
background. The initial sufficient subset is all user rules. For each candidate
deletion, a new feasibility check must prove the remainder impossible to drop
that rule. The final set is tested again, then every one-rule deletion must have
an audited witness. This proves inclusion minimality by monotonicity under rule
deletion. It does not prove minimum cardinality. Another conflict can coexist.

For the three multilabel rows AB, BC, CA in separate groups and K=2,
each label appears twice. Coverage requires every pair of groups to be separated.
A triangle cannot be two-colored. The three coverage rules are inclusion-minimal.
With insufficient units the background alone can be inconsistent, giving an empty
conflict. Read diagnosis alongside conflicts, prechecks and requirements.

Set shrink=False for the full sufficient set. diagnostic_seconds defaults to 3.
Budgets are checked between solves and cap solver search, with model construction
and verification overhead. Unknown subproblems prevent unsupported claims.
Rule IDs identify expanded class-level constraints. Deficits quantify necessary
additional support only. Adding three positive groups cannot fix a second class
confined to one group in five-fold validation.
