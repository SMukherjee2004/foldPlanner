from foldplanner import EvaluationPlan

plan = EvaluationPlan.from_arrays(["seizure"] * 7 + ["other"] * 5, range(12), 5)
plan.require_min_groups("seizure", 2)
plan.analyze(relax={"n_splits": [4, 3]}).show()
