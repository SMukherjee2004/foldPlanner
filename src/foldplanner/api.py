"""Public plan builder. Methods mutate the plan and return self for chaining."""

from __future__ import annotations

from typing import Any

from .constraints import Rule, prechecks
from .dataset import Dataset, integer, key
from .diagnosis import diagnose, recommend
from .solver import Result, Settings, run


class EvaluationPlan:
    """Grouped classification plan with protected assignment integrity."""

    def __init__(self, data: Any, target: Any, groups: Any, n_splits: int = 5, **options: Any):
        if not data.index.is_unique or not data.columns.is_unique:
            raise ValueError("Duplicate DataFrame index or column")
        if isinstance(target, list):
            options.setdefault("classes", target)
        self._init(data[target].to_numpy(), data[groups].to_numpy(), n_splits, **options)

    @classmethod
    def from_arrays(cls, y: Any, groups: Any, n_splits: int = 5, **options: Any) -> EvaluationPlan:
        """Accept 1D labels or an explicit N by C binary matrix."""
        plan = cls.__new__(cls)
        plan._init(y, groups, n_splits, **options)
        return plan

    def _init(
        self,
        y: Any,
        groups: Any,
        n_splits: int,
        *,
        classes: Any = None,
        links: Any = (),
        group_links: Any = (),
        intervals: Any = None,
        **settings: Any,
    ) -> None:
        self._n_splits = integer(n_splits, 2)
        self.settings = Settings(**settings)
        self.dataset = Dataset.make(
            y, groups, classes=classes, links=links, group_links=group_links, intervals=intervals
        )
        self._rules: dict[str, Rule] = {}

    @property
    def n_splits(self) -> int:
        return self._n_splits

    @property
    def rules(self) -> tuple[Rule, ...]:
        return tuple(self._rules.values())

    def require(self, kind: str, value: Any, label: Any = None) -> EvaluationPlan:
        """Add one canonical hard rule. Duplicate identifiers are rejected."""
        r = Rule(kind, value, label).validate(self.dataset)
        r.column(self.dataset)
        if r.id in self._rules:
            raise ValueError(f"Duplicate rule {r.id}")
        self._rules[r.id] = r
        return self

    def _minimum(self, kind: str, label: Any, minimum: int, partition: str) -> EvaluationPlan:
        if partition not in ("training", "validation"):
            raise ValueError("Use training or validation")
        for c in self.dataset.classes if label is None else (key(label),):
            name = f"{partition}_{kind}"
            r = Rule(name, integer(minimum), c)
            if r.id in self._rules:
                self._rules[r.id] = Rule(name, max(int(minimum), self._rules[r.id].value), c)
            else:
                self.require(name, minimum, c)
        return self

    def require_min_groups(
        self, label: Any = None, minimum: int = 1, partition: str = "validation"
    ) -> EvaluationPlan:
        """Require distinct original positive groups in each indicated partition."""
        return self._minimum("groups", label, minimum, partition)

    def require_min_samples(
        self, label: Any = None, minimum: int = 1, partition: str = "validation"
    ) -> EvaluationPlan:
        """Require positive rows. Repeated minima take their maximum."""
        return self._minimum("samples", label, minimum, partition)

    def require_class_coverage(self, partition: str = "validation") -> EvaluationPlan:
        return self.require_min_samples(partition=partition)

    def limit_fold_size_deviation(self, tolerance: float) -> EvaluationPlan:
        return self.require("size_tolerance", tolerance)

    def precheck(self) -> tuple[str, ...]:
        return prechecks(self.dataset, self.n_splits, self.rules)

    def solve(
        self, *, optimize: bool = False, weights: dict | None = None, strategy: str = "hybrid"
    ) -> Result:
        """Solve this exact specification without changing requirements."""
        return run(
            self.dataset, self.n_splits, self.rules, self.settings, optimize, weights, strategy
        )

    def analyze(
        self,
        *,
        shrink: bool = True,
        diagnostic_seconds: float = 3,
        relax: dict | None = None,
        allowed_folds: Any = None,
        protected: tuple = (),
        mode: str = "lex",
        costs: dict | None = None,
        max_candidates: int = 64,
        repair_seconds: float = 10,
        weights: dict | None = None,
    ) -> Result:
        """Diagnose and optionally solve a finite user-supplied repair menu."""
        if relax is not None and not isinstance(relax, dict):
            raise ValueError("Expected a repair menu mapping")
        if allowed_folds is not None:
            if relax and "n_splits" in relax:
                raise ValueError("Duplicate fold menu")
            relax = {**(relax or {}), "n_splits": allowed_folds}

        def rule_id(item: Any) -> str:
            if isinstance(item, Rule):
                if item not in self.rules:
                    raise ValueError("Unknown rule")
                return item.id
            if not isinstance(item, str) or item not in {*self._rules, "n_splits"}:
                raise ValueError(f"Unknown rule {item}")
            return item

        locked = {rule_id(r) for r in protected}
        if relax is not None:
            menu = {rule_id(r): v for r, v in relax.items()}
            if locked.intersection(menu) or len(menu) != len(relax):
                raise ValueError("Protected or duplicate repair target")
            relax = menu
        if costs is not None and not isinstance(costs, dict):
            raise ValueError("Expected a cost mapping")
        for t in (diagnostic_seconds, repair_seconds):
            Settings(time_limit=t)
        base = diagnose(self.dataset, self.solve(), shrink, diagnostic_seconds)
        if relax is None:
            return base
        return recommend(
            self.dataset,
            base,
            relax,
            mode,
            {rule_id(r): v for r, v in (costs or {}).items()},
            integer(max_candidates, 1),
            repair_seconds,
            weights,
        )


def analyze_split(
    y: Any,
    groups: Any,
    n_splits: int = 5,
    min_groups_per_class: int = 0,
    min_samples_per_class: int = 0,
    *,
    relax: dict | None = None,
    **options: Any,
) -> Result:
    """Convenience feasibility check with uniform validation minima."""
    plan = EvaluationPlan.from_arrays(y, groups, n_splits, **options)
    if min_groups_per_class:
        plan.require_min_groups(minimum=min_groups_per_class)
    if min_samples_per_class:
        plan.require_min_samples(minimum=min_samples_per_class)
    return plan.analyze(relax=relax)
