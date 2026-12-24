from foldplanner import EvaluationPlan

p = EvaluationPlan.from_arrays(
    [[1, 0], [0, 1], [1, 1], [0, 0]], range(4), 2, classes=["red", "blue"]
)
p.require_class_coverage().require("proportions", [0.5, 0.5], "red").solve().show()
