"""Audited grouped classification cross-validation."""

from .api import EvaluationPlan, analyze_split
from .artifacts import load_evaluation, migrate, save_evaluation, verify
from .audit import Audit, audit_splits
from .constraints import Rule
from .solver import Result, SplitError
from .workflow import audit, plan

__version__ = "0.2.0"
__all__ = [
    "Audit",
    "EvaluationPlan",
    "Result",
    "Rule",
    "SplitError",
    "analyze_split",
    "audit",
    "audit_splits",
    "load_evaluation",
    "migrate",
    "plan",
    "save_evaluation",
    "verify",
]


def __getattr__(name: str) -> type:
    if name == "ConstrainedGroupKFold":
        from .sklearn import ConstrainedGroupKFold

        return ConstrainedGroupKFold
    raise AttributeError(name)
