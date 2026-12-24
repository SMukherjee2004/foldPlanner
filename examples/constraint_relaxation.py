from foldplanner import EvaluationPlan

p = EvaluationPlan.from_arrays([1] * 7, range(7), 5).require_min_groups(1, 2)
r = p.analyze(
    relax={"n_splits": [4, 3], "validation_groups:1": [1]}, costs={"validation_groups:1": 3}
)
for rec in r.recommendations:
    print(rec.changes, rec.cost, rec.minimum, rec.solution.audit.valid)
