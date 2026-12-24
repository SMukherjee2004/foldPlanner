import pandas as pd

from foldplanner import EvaluationPlan

df = pd.DataFrame({"patient": [1, 1, 2, 2, 3, 3], "label": ["A", "B", "B", "C", "C", "A"]})
EvaluationPlan(df, "label", "patient", 2).require_class_coverage().analyze().show()
