# Permit only changes you can justify

Keep grouping, nonempty complements, links and row inclusion fixed. Every scientific rule is protected unless explicitly listed. Use `plan.analyze(allowed_folds=[4, 3], mode="weighted")` to permit only lower K. Use values strictly below the requested K. Lowering K can reduce training support. The solver checks each candidate afresh.

A relax menu can use a validated Rule from plan.rules as a key, or its string ID. The protected option rejects overlapping menu keys. Priorities are positive integers. The finite menu considers combinations, subject to the documented limits in [repair search](relaxation_engine.md). Enumerate a bounded range of permitted integer minima if all those choices are acceptable. There is no continuous repair optimizer.

Read changes, magnitude, reason, cost, minimum, solution status and solution audit before selecting. A widened count interval increases permissible imbalance. Lowering a group floor allows concentration. Neither decision is scientifically neutral. The original report stays INFEASIBLE. Explicitly select a zero-based candidate with `report.select(0)` only after reviewing it.

**Minimum cost among the explicitly permitted alternatives.** This description applies only when minimum is true. Count mode minimizes changed keys. Weighted mode minimizes weighted magnitude. Lexicographic mode compares count, weighted magnitude, then balance. Unresolved cheaper candidates prevent a minimum claim. A tie at a preceding lexicographic stage can also block proof. The retained shortlist is bounded. A recommendation is never silently applied to the original plan.

[Worked count conflict](../examples/subject_support_tradeoff.py) · [Selecting a K change](../examples/quickstart.py)
