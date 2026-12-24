import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from foldplanner import ConstrainedGroupKFold

X = np.arange(24).reshape(12, 2)
y = np.tile([0, 1], 6)
groups = np.repeat(np.arange(6), 2)
cv = ConstrainedGroupKFold(3, min_groups_per_class=2, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression())
print(cross_val_score(model, X, y, groups=groups, cv=cv))
