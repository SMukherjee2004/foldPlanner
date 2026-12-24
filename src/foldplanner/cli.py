"""Local-only CSV and declarative JSON interface."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from . import EvaluationPlan, __version__
from .artifacts import _unique, load_evaluation, save_evaluation, verify
from .audit import measure
from .reporting import render, save


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="foldplanner")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("command", choices=["analyze", "solve", "audit", "recommend"])
    p.add_argument("data", type=Path)
    for name in ("target", "group", "config", "output", "splits", "output-dir"):
        p.add_argument("--" + name)
    for name in ("folds", "min-groups-per-class", "seed", "workers"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--time-limit", type=float)
    p.add_argument("--sample-id")
    p.add_argument("--dataset-version")
    p.add_argument("--identity-columns", nargs="+")
    p.add_argument("--require-full", action="store_true")
    p.add_argument("--select", type=int, help="Explicit zero-based recommendation index")
    p.add_argument("--overwrite", action="store_true")
    for flag in ("optimize", "deterministic", "private"):
        p.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--format", choices=["text", "md", "json", "html"], default="text")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    try:
        cfg = (
            json.loads(Path(a.config).read_text(encoding="utf-8"), object_pairs_hook=_unique)
            if a.config
            else {}
        )
        if not isinstance(cfg, dict) or cfg.pop("schema", "foldplanner/1") != "foldplanner/1":
            raise ValueError("Invalid config schema")

        def option(key: str, default: object = None):
            value = getattr(a, key, None)
            configured = cfg.pop(key, default)
            return configured if value is None else value

        obj = None
        columns: dict = {}
        if a.command == "audit":
            if not a.splits:
                raise ValueError("Provide --splits")
            obj = json.loads(Path(a.splits).read_text(encoding="utf-8"))
            if not isinstance(obj, list):
                obj = load_evaluation(a.splits)
                columns = obj.get("columns") or {}
        alternate = bool(a.config or a.min_groups_per_class is not None or a.folds is not None)
        target = option("target", columns.get("target"))
        group = option("group", columns.get("group"))
        sample = option("sample_id", columns.get("sample_id"))
        identity = option("identity_columns", columns.get("identity_columns", []))
        version = option("dataset_version")
        if not target or not group:
            raise ValueError("Provide target and group columns")
        with a.data.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("Invalid CSV header")
            rows = list(reader)
        opts = {
            name: option(name, default)
            for name, default in [
                ("workers", 1),
                ("deterministic", True),
                ("time_limit", 10),
                ("links", []),
                ("group_links", []),
            ]
        }
        cols = option("interval_columns", columns.get("interval_columns"))
        identity_options = {
            "sample_ids": [r[sample] for r in rows] if sample else None,
            "identity_fields": {name: [r[name] for r in rows] for name in identity},
            "dataset_version": version,
        }
        fields = {
            "target": target,
            "group": group,
            "sample_id": sample,
            "identity_columns": identity,
            "interval_columns": cols,
        }
        if columns and fields != columns:
            raise ValueError("Cannot substitute identity or target columns during replay")
        if a.require_full and not sample:
            raise ValueError("Full identity requires a sample ID column")
        if cols:
            rec, start, end = cols
            opts["intervals"] = [(r[rec], float(r[start]), float(r[end])) for r in rows]
        labels: list[Any]
        result: Any
        if isinstance(target, list):
            labels = [[int(r[c]) for c in target] for r in rows]
            opts["classes"] = target
        else:
            labels = [r[target] for r in rows]
        plan = EvaluationPlan.from_arrays(
            labels,
            [r[group] for r in rows],
            option("folds", obj["n_splits"] if isinstance(obj, dict) else 5),
            random_state=option("seed", 0),
            **opts,
        )
        minimum = option("min_groups_per_class", 0)
        if minimum:
            plan.require_min_groups(minimum=minimum)
        for rule in option("rules", []):
            plan.require(**rule)
        analysis = option("analysis", {})
        opt = option("optimize", False)
        weights = option("weights")
        private = option("private", True)
        if cfg:
            raise ValueError(f"Unknown settings {list(cfg)}")
        if not isinstance(analysis, dict) or (
            weights is not None and not isinstance(weights, dict)
        ):
            raise ValueError("Analysis and weights must be JSON objects")
        if type(private) is not bool or type(opt) is not bool:
            raise ValueError("Expected Boolean privacy and optimization flags")
        if a.command == "audit":
            if isinstance(obj, list):
                if a.require_full:
                    raise ValueError("External pairs have no saved identity")
                result = measure(plan.dataset, obj, plan.n_splits, plan.rules, private)
                code = 0 if result.valid else 5
            else:
                verification = verify(
                    obj,
                    labels,
                    [r[group] for r in rows],
                    **identity_options,
                    require_full=a.require_full,
                    alternative=plan if alternate else None,
                    **{
                        key: opts[key]
                        for key in ("classes", "links", "group_links", "intervals")
                        if key in opts
                    },
                )
                extra_passes = verification.alternative is None or verification.alternative.valid
                result = verification.report()
                code = 0 if verification.policy_valid and extra_passes else 5
        else:
            if a.command == "recommend" and not (
                analysis.get("relax") or analysis.get("allowed_folds")
            ):
                raise ValueError("Specify analysis.relax in config")
            result = (
                plan.solve(optimize=opt, weights=weights)
                if a.command == "solve"
                else plan.analyze(weights=weights, **analysis)
            )
            code = {"INFEASIBLE": 1, "UNKNOWN": 3, "SOLVER_ERROR": 4}.get(result.status, 0)
            if a.command == "recommend" and result.recommendations:
                code = 0
            elif a.command == "recommend" and (
                result.search.get("remaining") or result.search.get("unresolved")
            ):
                code = 3
        if a.select is not None:
            if a.command != "recommend" or not 0 <= a.select < len(result.recommendations):
                raise ValueError("Choose a listed recommendation index")
            result = result.select(a.select)

        def write(path: Path) -> None:
            if path.exists() and (
                not a.overwrite
                or (a.splits and path.resolve() == Path(a.splits).resolve())
                or path.resolve() == a.data.resolve()
                or (a.config and path.resolve() == Path(a.config).resolve())
            ):
                raise ValueError("Refusing to overwrite an existing file")
            if path.suffix == ".json" and bool(getattr(result, "assignment", None)):
                save_evaluation(
                    result, path, **identity_options, columns=fields, overwrite=a.overwrite
                )
            else:
                save(result, path)

        if a.output:
            write(Path(a.output))
        if a.output_dir:
            for ext in ("html", "json", "md"):
                write(Path(a.output_dir) / (a.command + "." + ext))
            if getattr(result, "assignment", ()):
                write(Path(a.output_dir) / "folds.csv")
        if not a.quiet:
            print(render(result, a.format, a.verbose))
        return code
    except (ValueError, TypeError, KeyError, OSError, ImportError, csv.Error) as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - map unexpected failures at the CLI boundary
        print(f"Internal failure: {exc!r}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
