from foldplanner import EvaluationPlan

plan = EvaluationPlan.from_arrays([0, 1] * 4, [10, 10, 20, 20, 30, 30, 40, 40], 2, random_state=42)
plan.require_class_coverage().require_min_groups(minimum=2)
result = plan.solve(optimize=True)
result.show()
for train, test in result.split():
    print(train.tolist(), test.tolist())
