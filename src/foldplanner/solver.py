"""Construct symmetric hard models, solve and verify witnesses."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audit import Audit, measure
from .constraints import Rule, fraction, prechecks
from .dataset import Dataset, integer


@dataclass(frozen=True)
class Settings:
    time_limit: float = 10
    random_state: int = 0
    workers: int = 1
    deterministic: bool = True
    symmetry: bool = True
    checks: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.time_limit, (int, float))
            or isinstance(self.time_limit, bool)
            or not math.isfinite(self.time_limit)
            or self.time_limit < 0
        ):
            raise ValueError("Invalid time limit")
        object.__setattr__(self, "random_state", integer(self.random_state))
        object.__setattr__(self, "workers", integer(self.workers, 1))
        if self.workers > 64:
            raise ValueError("Use at most 64 workers")
        if not all(type(x) is bool for x in (self.deterministic, self.symmetry, self.checks)):
            raise ValueError("Expected boolean settings")
        if self.deterministic and self.workers != 1:
            raise ValueError("Deterministic mode requires one worker")


@dataclass(frozen=True)
class Result:
    status: str
    n_splits: int
    requirements: tuple[Rule, ...]
    overview: dict
    settings: Settings
    seconds: float
    backend: str
    prechecks: tuple[str, ...] = ()
    limit: str | None = None
    objective: int | None = None
    bound: float | None = None
    stats: dict = field(default_factory=dict)
    audit: Audit | None = None
    assignment: tuple[int, ...] = field(default=(), repr=False)
    conflicts: tuple = ()
    recommendations: tuple = ()
    diagnosis: str | None = None
    search: dict = field(default_factory=dict)

    dataset: Dataset | None = field(default=None, repr=False, compare=False)
    history: dict = field(default_factory=dict)

    def select(self, index: int) -> Result:
        """Select an independently verified recommendation by zero-based index."""
        return self.recommendations[integer(index)].solution

    def split(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield training and validation positions, in fold order."""
        if not self.assignment:
            raise SplitError(self)
        a = np.asarray(self.assignment)
        for f in range(self.n_splits):
            yield np.flatnonzero(a != f), np.flatnonzero(a == f)

    def show(self) -> None:
        from .reporting import render

        print(render(self, "text"))

    def save(self, path: Any, **identity: Any) -> None:
        from pathlib import Path

        if self.assignment and Path(path).suffix == ".json":
            from .artifacts import save_evaluation

            save_evaluation(self, path, **identity)
            return
        if identity:
            raise ValueError("Identity requires a feasible evaluation JSON")
        from .reporting import save

        save(self, path)


class SplitError(ValueError):
    """No verified split. See report for proof or limit details."""

    def __init__(self, report: Result):
        self.report = report
        super().__init__(f"{report.status}: {report.prechecks or report.conflicts or report.limit}")


def penalties(
    s: Any, h: Any, v: list, n: int, m: int, totals: list, k: int, weights: dict
) -> Iterator[tuple]:
    yield weights["size"], k * s - n, k * n
    yield weights["groups"], k * h - m, k * m
    for val, t in zip(v, totals):
        if t:
            yield weights["counts"], k * val - t, k * t
            yield weights["proportions"], n * val - t * s, n * n


def candidates(d: Dataset, k: int) -> Iterator[tuple[str, np.ndarray]]:
    """Cyclic control, then greedy squared relative load of rows, counts and support."""
    yield "cyclic", np.arange(len(d.table)) % k
    scaled = d.table / np.maximum(d.totals, 1)
    loads = np.zeros((k, scaled.shape[1]))
    chosen = np.empty(len(scaled), dtype=int)
    for i in np.argsort(-np.linalg.norm(scaled, axis=1), kind="stable"):
        # The squared norm of the incoming vector is common to all bins.
        j = int(np.argmin(loads @ scaled[i]))
        loads[j] += scaled[i]
        chosen[i] = j
    chosen = (chosen - chosen[0]) % k
    yield "greedy", chosen


def run(
    d: Dataset,
    k: int,
    rules: tuple[Rule, ...],
    settings: Settings,
    optimize: bool = False,
    weights: dict | None = None,
    strategy: str = "hybrid",
) -> Result:
    start = time.perf_counter()
    w = {"size": 1, "groups": 1, "counts": 1, "proportions": 1}
    for name, value in (weights or {}).items():
        if name not in w:
            raise ValueError("Unknown balance weight")
        w[name] = integer(value)
    c = len(d.classes)
    n = d.n
    m = len(d.ids)
    u = len(d.table)
    totals = d.totals.tolist()
    labels = totals[2 : 2 + c]
    overview = {
        "samples": n,
        "groups": m,
        "units": u,
        "classes": d.classes,
        "counts": labels,
        "positive_groups": totals[2 + c :],
        "weights": w if optimize else None,
    }
    if strategy not in ("hybrid", "exact", "constructive", "hinted"):
        raise ValueError("Unknown search strategy")
    if strategy == "constructive" and optimize:
        raise ValueError("Optimization needs hybrid or exact search")
    failures = prechecks(d, k, rules) if settings.checks else ()
    timings: dict[str, Any] = {
        "precheck_seconds": time.perf_counter() - start,
        "candidate_seconds": 0.0,
        "audit_seconds": 0.0,
    }
    incumbent: Result | None = None
    best: tuple | None = None
    hint = None

    def score_of(a: Audit) -> int:
        total = 0
        for fold in a.folds:
            v = fold["validation"]
            for weight, diff, den in penalties(
                v["size"], v["groups"], v["counts"], n, m, labels, k, w
            ):
                total += weight * ((1000 * abs(diff) + den - 1) // den)
        return total

    def result(status: str, backend: str, **kw: Any) -> Result:
        if status in ("UNKNOWN", "SOLVER_ERROR") and incumbent is not None:
            from dataclasses import replace

            if status == "SOLVER_ERROR":
                timings["solver_error"] = backend
            return replace(
                incumbent,
                seconds=time.perf_counter() - start,
                stats=dict(timings, **kw.get("stats", {})),
                limit=f"Verified incumbent only. {kw.get('limit')}",
            )
        kw["stats"] = {**timings, **kw.get("stats", {})}
        return Result(
            status,
            k,
            rules,
            overview,
            settings,
            time.perf_counter() - start,
            backend,
            failures,
            dataset=d,
            **kw,
        )

    if failures:
        return result("INFEASIBLE", "analytical")
    if settings.time_limit == 0:
        return result("UNKNOWN", "not started", limit="zero time budget")
    if u * k > 1_000_000:
        return result("UNKNOWN", "not started", limit="assignment variable cap")
    if optimize and (10000 * n * n >= 2**62 or k * 1000 * (sum(w.values()) * (1 + c)) >= 2**52):
        raise ValueError("Unsafe objective scale")
    if strategy != "exact" and k <= u:
        previous = time.perf_counter()
        for source, units in candidates(d, k):
            indices = tuple(units[d.units].tolist())
            now = time.perf_counter()
            timings["candidate_seconds"] += now - previous
            trial = result("FEASIBLE", source, assignment=indices)
            checked = measure(d, trial.split(), k, rules)
            previous = time.perf_counter()
            timings["audit_seconds"] += previous - now
            timings[source] = checked.valid
            if checked.valid:
                cost = score_of(checked)
                rank = (
                    (cost,)
                    if optimize
                    else (sum(x == 0 for x in checked.metrics["min_groups"]), cost)
                )
                if best is None or rank < best:
                    best = rank
                    hint = units
                    incumbent = result(
                        "FEASIBLE",
                        source,
                        assignment=indices,
                        audit=checked,
                        objective=cost if optimize else None,
                    )
                if cost == 0 and (optimize or rank[0] == 0):
                    break
            if previous - start >= settings.time_limit:
                break
        if incumbent is not None and not optimize and strategy != "hinted":
            return result(
                "FEASIBLE",
                incumbent.backend,
                assignment=incumbent.assignment,
                audit=incumbent.audit,
            )
    if strategy == "constructive":
        return result("UNKNOWN", "constructive", limit="No verified candidate")
    if time.perf_counter() - start >= settings.time_limit:
        return result("UNKNOWN", "budget", limit="Budget exhausted before exact search")
    built = time.perf_counter()
    try:
        from ortools.sat.python import cp_model as cp
    except ImportError as error:
        raise ImportError(
            "Exact search requires foldplanner[solver]. Install with pip install '.[solver]' locally."
        ) from error
    timings["import_seconds"] = time.perf_counter() - built
    built = time.perf_counter()
    model = cp.CpModel()
    x = [[model.new_bool_var("") for _ in range(k)] for _ in range(u)]
    for row in x:
        model.add_exactly_one(row)
    if hint is not None:
        for row, f in zip(x, hint):
            for i, var in enumerate(row):
                model.add_hint(var, int(i == f))
    if settings.symmetry:
        model.add(x[0][0] == 1)
    terms = []
    cols = {r.column(d) for r in rules} | {0}
    if optimize:
        cols.update(range(2 + c))
    coeff = {j: d.table[:, j].tolist() for j in cols}
    for xs in zip(*x):
        values = {j: cp.LinearExpr.weighted_sum(xs, coeff[j]) for j in cols}
        s = values[0]
        model.add(s >= 1)
        for r in rules:
            j = r.column(d)
            if r.kind == "proportions":
                a, b = map(fraction, r.value)
                model.add(a.denominator * values[j] >= a.numerator * s)
                model.add(b.denominator * values[j] <= b.numerator * s)
            else:
                low, high = r.bounds(n, k, totals[j])
                model.add(values[j] >= low)
                model.add(values[j] <= high)
        if optimize:
            for weight, delta, den in penalties(
                s, values[1], [values[j + 2] for j in range(c)], n, m, labels, k, w
            ):
                if weight:
                    z = model.new_int_var(0, 1000, "")
                    model.add(z * den >= 1000 * delta)
                    model.add(z * den >= -1000 * delta)
                    terms.append(z * weight)
    if optimize:
        model.minimize(sum(terms))
    invalid = model.validate()
    if invalid:
        return result("SOLVER_ERROR", "MODEL_INVALID", limit=invalid)
    solver = cp.CpSolver()
    timings["model_seconds"] = time.perf_counter() - built
    remaining = settings.time_limit - (time.perf_counter() - start - timings["import_seconds"])
    if remaining <= 0:
        return result("UNKNOWN", "budget", limit="Budget exhausted during model construction")
    solver.parameters.max_time_in_seconds = remaining
    solver.parameters.num_search_workers = settings.workers
    solver.parameters.random_seed = settings.random_state
    try:
        status = solver.solve(model)
    except KeyboardInterrupt:
        return result("UNKNOWN", "interrupted", limit="interrupt")
    except RuntimeError as exc:
        if incumbent is None:
            raise
        return result("SOLVER_ERROR", "backend exception", limit=str(exc))
    name = solver.status_name(status)
    stats = {
        "solver_seconds": solver.wall_time,
        "branches": solver.num_branches,
        "conflicts": solver.num_conflicts,
    }
    if status == cp.INFEASIBLE and incumbent is not None:
        raise RuntimeError("Solver contradicts an audited incumbent")
    if status == cp.INFEASIBLE:
        return result("INFEASIBLE", name, stats=stats)
    if status == cp.UNKNOWN:
        return result("UNKNOWN", name, limit="search stopped without proof", stats=stats)
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return result("SOLVER_ERROR", name, limit=solver.response_stats(), stats=stats)

    def selected_fold(row: list) -> int:
        values = [solver.value(v) for v in row]
        if values.count(1) != 1 or values.count(0) != k - 1:
            raise RuntimeError("Expected exactly one fold per assignment unit")
        return values.index(1)

    chosen = np.array([selected_fold(row) for row in x])
    assignment = tuple(chosen[d.units].tolist())
    candidate = result("FEASIBLE", name, assignment=assignment)
    before_audit = time.perf_counter()
    audit = measure(d, candidate.split(), k, rules)
    timings["audit_seconds"] += time.perf_counter() - before_audit
    if not audit.valid:
        raise RuntimeError(f"Rejected solver assignment: {audit.violations}")
    score = None
    if optimize:
        score = score_of(audit)
        if best is not None and best[0] < score:
            if status == cp.OPTIMAL:
                raise RuntimeError("Solver optimum worse than known witness")
            return result("UNKNOWN", name, stats=stats, limit="No better objective proved")
        if status == cp.OPTIMAL and score != round(solver.objective_value):
            raise RuntimeError("Objective mismatch")
    return result(
        "OPTIMAL" if optimize and status == cp.OPTIMAL else "FEASIBLE",
        name,
        assignment=assignment,
        audit=audit,
        stats=stats,
        objective=score,
        bound=solver.best_objective_bound if optimize else None,
        limit="incumbent without proof" if optimize and status == cp.FEASIBLE else None,
    )
