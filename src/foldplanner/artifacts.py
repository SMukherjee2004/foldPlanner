"""Local replay bundles. SHA-256 detects inconsistency, not authorship."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .audit import Audit, measure
from .constraints import Rule
from .dataset import Dataset, integer, key, vector
from .diagnosis import modifications
from .solver import Result, Settings

SCHEMA = "foldplanner/evaluation/2"
STRUCTURAL = ("whole groups", "links", "one validation fold", "nonempty complements")


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, range):
        return list(value)
    if type(value) in (int, float, str, bool):
        return value
    raise TypeError(f"Unsupported serialization type {type(value).__name__}")


def canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=_scalar,
    ).encode("utf8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _unique(items: list) -> dict:
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("Duplicate JSON keys")
    return obj


def load_evaluation(path: Any) -> dict:
    obj = (
        json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=_unique)
        if not isinstance(path, dict)
        else path
    )
    if not isinstance(obj, dict) or obj.get("schema") not in (SCHEMA, "foldplanner/1"):
        raise ValueError("Unknown evaluation schema")
    if obj["schema"] == SCHEMA:
        if digest({k: v for k, v in obj.items() if k != "sha256"}) != obj.get("sha256"):
            raise ValueError("Evaluation integrity mismatch")
        fields = {
            "package": str,
            "type": str,
            "encoding": str,
            "classes": list,
            "groups": int,
            "samples": int,
            "multilabel": bool,
            "identity": dict,
            "protected": list,
            "original_k": int,
            "original_rules": list,
            "history": dict,
            "requirements": list,
            "n_splits": int,
            "assignment": list,
            "settings": dict,
            "backend": str,
        }
        if any(type(obj.get(name)) is not kind for name, kind in fields.items()):
            raise ValueError("Missing or invalid evaluation metadata")
        if (
            obj.get("verified") is not True
            or obj.get("status") not in ("FEASIBLE", "OPTIMAL")
            or not {"columns", "objective", "weights"} <= obj.keys()
            or not {
                "mode",
                "assurance",
                "ids",
                "version",
                "labels",
                "groups",
                "links",
                "group_links",
                "intervals",
                "fields",
            }
            <= obj["identity"].keys()
            or set(obj["settings"]) != set(Settings.__dataclass_fields__)
        ):
            raise ValueError("Incomplete verification evidence")
        Settings(**obj["settings"])
        if (
            obj["type"] != "complementary-group-kfold"
            or obj["encoding"] != "validation-fold-per-row"
        ):
            raise ValueError("Unsupported evaluation semantics")
    return obj


def _identity(
    d: Dataset, sample_ids: Any = None, identity_fields: Any = None, dataset_version: Any = None
) -> dict:
    ids = None
    if sample_ids is not None:
        if isinstance(sample_ids, (str, bytes, dict, set)):
            raise ValueError("Expected a vector of stable sample IDs")
        ids = [digest(bool(x) if isinstance(x, (bool, np.bool_)) else key(x)) for x in sample_ids]
        if len(ids) != d.n or len(set(ids)) != d.n:
            raise ValueError("Expected one unique nonmissing sample ID per row")
    extra = {}
    if identity_fields is not None:
        if not isinstance(identity_fields, dict):
            raise ValueError("Identity fields must be named columns")
        for name, values in identity_fields.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or isinstance(values, (str, bytes, dict, set))
            ):
                raise ValueError("Invalid identity column")
            column = [_scalar(x) for x in values]
            if len(column) != d.n or any(
                isinstance(x, float) and not math.isfinite(x) for x in column
            ):
                raise ValueError("Invalid identity values")
            extra[name] = column
    order = range(d.n) if ids is None else sorted(range(d.n), key=ids.__getitem__)

    def fingerprint(values: Any) -> str:
        h = hashlib.sha256()
        for i in order:
            h.update(canonical(values[i]))
            h.update(b"\n")
        return h.hexdigest()

    def edges(pairs: Any) -> str:
        return digest(sorted([sorted((digest(a), digest(b))) for a, b in pairs]))

    links = d.links if ids is None else [(ids[i], ids[j]) for i, j in d.links]
    # Include typed class names separately. Rows use a fixed column order.
    return {
        "mode": "stable" if ids else "positional",
        "assurance": "full" if ids else "partial",
        "ids": ids,
        "version": digest(key(dataset_version)) if dataset_version is not None else None,
        "labels": fingerprint(d.y.tolist()),
        "groups": fingerprint([d.ids[g] for g in d.groups]),
        "links": edges(links),
        "group_links": edges(d.group_links),
        "intervals": fingerprint(d.intervals) if d.intervals else None,
        "fields": {name: fingerprint(v) for name, v in extra.items()},
    }


def pairs(assignment: Any, k: int, n: int) -> Any:
    k = integer(k, 2)
    if k > n or len(assignment) != n:
        raise ValueError("Wrong assignment dimensions")
    a = np.array([integer(i) for i in assignment])
    if a.max() >= k:
        raise ValueError("Invalid fold number")
    for j in range(k):
        yield np.flatnonzero(a != j), np.flatnonzero(a == j)


def save_evaluation(
    result: Result,
    path: Any,
    *,
    sample_ids: Any = None,
    identity_fields: Any = None,
    dataset_version: Any = None,
    columns: dict | None = None,
    overwrite: bool = False,
) -> None:
    from . import __version__

    d = result.dataset
    if (
        d is None
        or not result.assignment
        or not measure(d, result.split(), result.n_splits, result.requirements).valid
    ):
        raise ValueError("Cannot save an invalid evaluation")
    history = result.history
    rules = [asdict(r) for r in result.requirements]
    obj = {
        "schema": SCHEMA,
        "package": __version__,
        "type": "complementary-group-kfold",
        "encoding": "validation-fold-per-row",
        "samples": d.n,
        "groups": len(d.ids),
        "classes": d.classes,
        "multilabel": d.multilabel,
        "columns": columns,
        "identity": _identity(d, sample_ids, identity_fields, dataset_version),
        "protected": list(STRUCTURAL)
        + [r.id for r in result.requirements if r.id not in history.get("menu", {})],
        "original_k": history.get("original_k", result.n_splits),
        "original_rules": history.get("original_rules", rules),
        "history": history,
        "requirements": rules,
        "n_splits": result.n_splits,
        "assignment": result.assignment,
        "verified": True,
        "status": result.status,
        "backend": result.backend,
        "settings": asdict(result.settings),
        "objective": result.objective,
        "weights": result.overview.get("weights"),
    }
    obj["sha256"] = digest(obj)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w" if overwrite else "x", encoding="utf8") as stream:
        stream.write(canonical(obj).decode())


@dataclass(frozen=True)
class Verification:
    assurance: str
    audit: Audit
    original_passes: bool | None
    assignment: tuple
    alternative: Audit | None
    differences: dict
    history: dict

    @property
    def valid(self) -> bool:
        """Full stable identity and a passing selected policy."""
        return self.audit.valid and self.assurance == "full"

    @property
    def policy_valid(self) -> bool:
        """The saved policy passed, possibly with only positional identity."""
        return self.audit.valid and self.assurance != "unverified"

    def show(self) -> None:
        self.report().show()

    def report(self) -> Audit:
        """Summarize identity and all requested checks for report formats."""
        return replace(
            self.audit,
            valid=self.valid and (self.alternative is None or self.alternative.valid),
            metrics=dict(
                self.audit.metrics,
                selected_policy_valid=self.audit.valid,
                assurance=self.assurance,
                original_passes=self.original_passes,
                differences=self.differences,
                alternative=self.alternative,
                history=self.history,
            ),
        )

    def split(self) -> Any:
        if not self.policy_valid:
            raise ValueError("Unverified assignment")
        return pairs(self.assignment, self.audit.metrics["expected_folds"], len(self.assignment))


def _rules(items: list, d: Dataset) -> tuple:
    rules = tuple(Rule(**x).validate(d) for x in items)
    for r in rules:
        r.column(d)
    if len({r.id for r in rules}) != len(rules):
        raise ValueError("Duplicate policy rule")
    return rules


def _check_policy(obj: dict, d: Dataset, original: tuple, effective: tuple) -> None:
    """Cross-check the saved history against both policies without solving again."""
    history = obj["history"]
    before = {r.id: r for r in original}
    after = {r.id: r for r in effective}
    menu = history.get("menu", {})
    if not isinstance(menu, dict) or before.keys() != after.keys():
        raise ValueError("Inconsistent policy rules")
    protected = list(STRUCTURAL) + [r.id for r in effective if r.id not in menu]
    if obj["protected"] != protected:
        raise ValueError("Inconsistent protected rules")
    k = integer(obj["original_k"], 2)
    if not history or history == {"legacy": "original identity unverified"}:
        if before != after or k != obj["n_splits"]:
            raise ValueError("Changed policy without repair history")
        return
    mode = history.get("mode")
    costs = history.get("priorities")
    edits = history.get("changes")
    if (
        history.get("original_status") != "INFEASIBLE"
        or history.get("original_k") != k
        or history.get("original_rules") != obj["original_rules"]
        or not history.get("proof")
        or type(history.get("minimum")) is not bool
        or mode not in ("count", "weighted", "lex")
        or not isinstance(costs, dict)
        or costs.keys() - menu.keys()
        or not isinstance(edits, list)
        or not edits
        or menu.keys() - (before.keys() | {"n_splits"})
    ):
        raise ValueError("Inconsistent original repair specification")
    changes = {
        e["requirement"]: e
        for e in edits
        if isinstance(e, dict) and isinstance(e.get("requirement"), str)
    }
    old = {"n_splits": k, **{name: r.value for name, r in before.items()}}
    new = {"n_splits": obj["n_splits"], **{name: r.value for name, r in after.items()}}
    if (
        len(changes) != len(edits)
        or changes.keys() != {n for n in old if old[n] != new[n]}
        or changes.keys() - menu.keys()
    ):
        raise ValueError("Unrecorded policy change")
    cost = Fraction(0)
    for name, choices in menu.items():
        weight = integer(costs.get(name, 1), 1)
        if not isinstance(choices, list):
            raise TypeError("Invalid saved alternatives")
        permitted = {}
        for choice in choices:
            if name == "n_splits":
                value = integer(choice, 2)
                delta = Fraction(k - value)
            else:
                value, delta = modifications(before[name], choice, d)
            if delta <= 0:
                raise ValueError("Invalid saved relaxation")
            permitted[value] = delta
        if name in changes:
            edit = changes[name]
            if (
                new[name] not in permitted
                or canonical(edit.get("original")) != canonical(old[name])
                or canonical(edit.get("modified")) != canonical(new[name])
                or edit.get("magnitude") != str(permitted[new[name]])
                or integer(edit.get("weight"), 1) != weight
            ):
                raise ValueError("Repair outside saved menu or inconsistent edit")
            cost += weight * permitted[new[name]]
    expected = [str(len(edits))] if mode == "count" else [str(cost)]
    if mode == "lex":
        if obj["objective"] is None or (history["minimum"] and obj["status"] != "OPTIMAL"):
            raise ValueError("Missing balance evidence")
        expected = [str(len(edits)), str(cost), str(obj["objective"])]
    if history.get("cost") != expected:
        raise ValueError("Inconsistent repair cost")


def verify(
    path: Any,
    y: Any,
    groups: Any,
    *,
    sample_ids: Any = None,
    identity_fields: Any = None,
    dataset_version: Any = None,
    require_full: bool = False,
    alternative: Any = None,
    classes: Any = None,
    **metadata: Any,
) -> Verification:
    """Verify the selected policy first. A supplied plan is an additional audit."""
    obj = load_evaluation(path)
    legacy = obj["schema"] == "foldplanner/1"
    k = integer(obj["n_splits"], 2)
    if not legacy:
        if classes is not None and vector(classes) != obj["classes"]:
            raise ValueError("Class column order changed")
        if (
            obj["multilabel"]
            and classes is None
            and obj["classes"] != list(range(len(obj["classes"])))
        ):
            raise ValueError("Supply named multilabel classes in column order")
        classes = obj["classes"]
    d = Dataset.make(y, groups, classes=classes, **metadata)
    effective: tuple[Rule, ...]
    assignment = tuple(obj["assignment"])
    if legacy:
        assurance = "unverified"
        effective = ()
    else:
        if d.multilabel != obj["multilabel"]:
            raise ValueError("Changed label representation")
        old = obj["identity"]
        new = _identity(d, sample_ids, identity_fields, dataset_version)
        assurance = new["assurance"]
        if new["ids"] is not None and old["ids"] is not None:
            mapping = dict(zip(old["ids"], assignment, strict=True))
            missing = set(mapping) - set(new["ids"])
            unexpected = set(new["ids"]) - set(mapping)
            if missing or unexpected:
                raise ValueError(f"Sample IDs missing {len(missing)}, unexpected {len(unexpected)}")
            assignment = tuple(mapping[x] for x in new["ids"])
            new["ids"] = old["ids"]
        changes = [key for key in new if new[key] != old[key]]
        if changes or d.n != obj["samples"] or len(d.ids) != obj["groups"]:
            raise ValueError(f"Dataset identity mismatch {changes}")
        effective = _rules(obj["requirements"], d)
        original_rules = _rules(obj["original_rules"], d)
        _check_policy(obj, d, original_rules, effective)
    if require_full and assurance != "full":
        raise ValueError("Full assurance requires stable sample IDs")

    def check(rules: tuple) -> Audit:
        return measure(d, pairs(assignment, k, d.n), k, rules)

    audit = check(effective)
    original = None if legacy else (obj["original_k"] == k and check(original_rules).valid)
    alt = None
    diff = {}
    if alternative is not None:
        from .audit import audit_splits

        a = alternative.dataset
        if d.multilabel and a.classes != d.classes:
            raise ValueError("Alternative changes class columns")
        if a.links != d.links or a.group_links != d.group_links or a.intervals != d.intervals:
            raise ValueError("Alternative cannot replace structural linkage")
        alt = audit_splits(pairs(assignment, k, d.n), y, groups, alternative)
        before = {"n_splits": k, **{r.id: r.value for r in effective}}
        after = {"n_splits": alternative.n_splits, **{r.id: r.value for r in alternative.rules}}
        diff = {
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "changed": {
                x: [before[x], after[x]]
                for x in before.keys() & after.keys()
                if before[x] != after[x]
            },
        }
    return Verification(assurance, audit, original, assignment, alt, diff, obj.get("history", {}))


def migrate(path: Any, destination: Any, plan: Any, **identity: Any) -> None:
    """Re-attest supplied rows and full policy today. Historical identity stays unknown."""
    obj = load_evaluation(path)
    if obj["schema"] != "foldplanner/1" or plan.n_splits != obj["n_splits"]:
        raise ValueError("Expected matching legacy assignment")
    d = plan.dataset
    a = measure(d, pairs(obj["assignment"], plan.n_splits, d.n), plan.n_splits, plan.rules)
    if not a.valid:
        raise ValueError("Legacy assignment fails supplied policy")
    result = Result(
        "FEASIBLE",
        plan.n_splits,
        plan.rules,
        {},
        Settings(),
        0,
        "legacy re-attestation",
        assignment=tuple(obj["assignment"]),
        audit=a,
        dataset=d,
        history={"legacy": "original identity unverified"},
    )
    save_evaluation(result, destination, **identity)
