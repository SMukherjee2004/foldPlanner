"""Optional scikit-learn compatibility."""

from collections.abc import Iterator
from typing import Any, ClassVar

from sklearn.model_selection import BaseCrossValidator

from .api import EvaluationPlan
from .dataset import integer
from .solver import SplitError


class ConstrainedGroupKFold(BaseCrossValidator):
    """Pass groups explicitly or through params when metadata routing is enabled."""

    __metadata_request__split: ClassVar[dict[str, bool]] = {"groups": True}

    def __init__(
        self,
        n_splits: int = 5,
        min_groups_per_class: int = 0,
        fold_size_tolerance: float | None = None,
        random_state: int = 0,
        *,
        min_samples_per_class: int = 0,
        training_minimum: int = 0,
        time_limit: float = 10,
        optimize: bool = False,
    ):
        self.n_splits = integer(n_splits, 2)
        self.min_groups_per_class = integer(min_groups_per_class)
        self.fold_size_tolerance = fold_size_tolerance
        self.random_state = random_state
        self.min_samples_per_class = integer(min_samples_per_class)
        self.training_minimum = integer(training_minimum)
        self.time_limit = time_limit
        self.optimize = optimize

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Iterator:
        if groups is None or y is None:
            raise ValueError("y and groups required")
        if X is not None and (X.shape[0] if hasattr(X, "shape") else len(X)) != len(y):
            raise ValueError("X length differs")
        plan = EvaluationPlan.from_arrays(
            y, groups, self.n_splits, random_state=self.random_state, time_limit=self.time_limit
        )
        if self.min_groups_per_class:
            plan.require_min_groups(minimum=self.min_groups_per_class)
        if self.min_samples_per_class:
            plan.require_min_samples(minimum=self.min_samples_per_class)
        if self.training_minimum:
            plan.require_min_samples(minimum=self.training_minimum, partition="training")
        if self.fold_size_tolerance is not None:
            plan.limit_fold_size_deviation(self.fold_size_tolerance)
        result = plan.solve(optimize=self.optimize)
        if not result.assignment:
            if result.status == "INFEASIBLE":
                from .diagnosis import diagnose

                result = diagnose(plan.dataset, result, True, 3)
            raise SplitError(result)
        yield from result.split()
