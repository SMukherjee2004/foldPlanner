from foldplanner import EvaluationPlan

windows = [("a", 0, 2), ("a", 1, 3), ("a", 3, 4), ("b", 0, 1)]
p = EvaluationPlan.from_arrays([1, 0, 1, 0], range(4), 2, intervals=windows)
r = p.require_class_coverage().solve()
assert r.assignment[0] == r.assignment[1]
r.show()
