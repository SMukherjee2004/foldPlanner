"""Portable versioned JSON, escaped offline HTML and text."""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from html import escape
from pathlib import Path
from typing import Any

from .audit import Audit
from .solver import Result

NOTE = "Only supplied metadata is checked. Preprocessing leakage and forecasting validity are outside scope."


def payload(result: Result | Audit) -> dict:
    def encode(item: Any) -> Any:
        if is_dataclass(item) and not isinstance(item, type):
            return {
                f.name: encode(getattr(item, f.name)) for f in fields(item) if f.name != "dataset"
            }
        if isinstance(item, (list, tuple, range)):
            return [encode(x) for x in item]
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        return item

    return dict(schema="foldplanner/report/2", limitations=NOTE, **encode(result))


def render(result: Result | Audit, fmt: str = "text", verbose: bool = False) -> str:
    obj = payload(result) if fmt in ("json", "html") or verbose else {}
    if fmt == "json":
        return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    lines = []
    audit = result if isinstance(result, Audit) else result.audit
    if isinstance(result, Result):
        info = result.overview
        lines.append(
            f"{result.status} | {result.n_splits} folds | {info['samples']} rows | {info['groups']} groups | {info['units']} units"
        )
        lines.append(f"Classes in order {info['classes']!r}")
        lines.extend(f"{r.id} = {r.value}" for r in result.requirements)
        for rule in result.requirements:
            if rule.id in result.conflicts and rule.kind.startswith(("validation_", "training_")):
                partition, unit = rule.kind.split("_")
                noun = "distinct groups containing" if unit == "groups" else "samples of"
                lines.append(
                    f"Each {partition} partition needs at least {rule.value} {noun} class {rule.label!r}."
                )
        lines.extend(result.prechecks)
        if result.diagnosis:
            lines.append(
                f"Conflict {', '.join(result.conflicts) or 'background'} | {result.diagnosis}"
            )
        lines.append(f"Backend {result.backend} | elapsed {result.seconds:.4f} s")
        if result.limit:
            lines.append(result.limit)
        if result.objective is not None:
            lines.append(f"Balance score {result.objective}, bound {result.bound}")
        for rec in result.recommendations:
            edits = ", ".join(f"{e.requirement} {e.original} -> {e.modified}" for e in rec.changes)
            lines.append(
                f"Verified {rec.solution.status} | {edits} | cost {rec.cost} | minimum in menu {rec.minimum}"
            )
            lines.extend(f"Change {e.magnitude} | {e.reason}" for e in rec.changes)
            lines.append(rec.caveat)
            if rec.minimum:
                lines.append("Minimum cost among the explicitly permitted alternatives.")
            lines.append(
                f"Validation sizes {[fold['validation']['size'] for fold in rec.solution.audit.folds]}"
            )
        if result.search:
            lines.append(f"Repair search {result.search}")
    if isinstance(result, Audit):
        lines.append(
            f"{result.metrics['samples']} rows | {result.metrics['groups']} groups | classes {result.metrics['classes']}"
        )
        lines.append(f"Requirements {result.metrics['requirements']}")
        if "assurance" in result.metrics:
            m = result.metrics
            lines.append(
                f"Identity {m['assurance']} | original policy passed {m['original_passes']} | policy changes {m['differences']}"
            )
            if m["alternative"]:
                lines.append(
                    f"Additional policy passed {m['alternative'].valid} | {m['alternative'].violations}"
                )
            if m["assurance"] == "unverified":
                lines.append(
                    "Legacy structural check only. Original policy and identity unverified."
                )
            elif m["assurance"] == "partial":
                lines.append(
                    "Positional identity only. Identical metadata can hide a row exchange."
                )
    if audit is not None:
        status = "PASS" if audit.valid else "FAIL"
        if audit.unavailable and not audit.violations:
            status = "UNAVAILABLE"
        if "selected_policy_valid" in audit.metrics:
            m = audit.metrics
            lines.append(f"Structural and supplied rule checks passed {m['selected_policy_valid']}")
            if m["selected_policy_valid"] and (not m["alternative"] or m["alternative"].valid):
                status = {"partial": "PARTIAL", "unverified": "UNVERIFIED"}.get(
                    m["assurance"], status
                )
        lines.append(f"Audit {status} | violations {len(audit.violations)}")
        lines.append(
            f"Affected {audit.affected_folds} | max size deviation {audit.metrics['max_size_deviation']} | unchecked {audit.metrics['unchecked']}"
        )
        lines.extend(audit.violations)
        lines.extend("Warning " + s for s in audit.metrics["warnings"][:8])
        if len(audit.metrics["warnings"]) > 8:
            lines.append("Additional warnings in metrics")
        if isinstance(result, Audit) and status not in ("PARTIAL", "UNVERIFIED"):
            lines.append(
                "Reuse the checked indices."
                if result.valid
                else "Feasibility untested. Inspect metadata or run diagnosis."
            )
        lines.extend("Unavailable " + s for s in audit.unavailable)
        for i, f in enumerate(audit.folds):
            v = f["validation"]
            t = f["training"]
            lines.append(
                f"Train {i} | counts {t['counts']} | positive groups {t['positive_groups']}"
            )
            lines.append(
                f"Fold {i} | rows {v['size']} | groups {v['groups']} | counts {v['counts']} | positive groups {v['positive_groups']}"
            )
    if verbose:
        lines.append(json.dumps(obj, indent=2, ensure_ascii=False))
    lines.append(NOTE)
    body = "\n".join(lines)
    if fmt == "text":
        return body
    if fmt == "md":
        return "# FoldPlanner\n\n" + "\n".join("    " + line for line in body.splitlines())
    if fmt != "html":
        raise ValueError("Use json, text, md or html")
    charts = ""
    pairs = [("Requested plan", audit)]
    if isinstance(result, Result):
        pairs.extend(
            (f"Repair {i + 1} · cost {r.cost}", r.solution.audit)
            for i, r in enumerate(result.recommendations)
        )
    for title, a in pairs:
        if not a or not a.folds:
            continue
        peak = max(1, max(f["validation"]["size"] for f in a.folds))
        charts += f"<h2>{escape(title)}</h2><table><tr><th>Fold</th><th>Rows</th><th>Class prevalence</th><th>Positive groups</th><th>Issues</th></tr>"
        for i, f in enumerate(a.folds):
            v = f["validation"]
            bars = " ".join(
                f'<span style="border-bottom:5px solid rgba(0,133,129,{p})">{p:.1%}</span>'
                for p in v["proportions"] or ()
            )
            charts += f"""<tr><td>{i}</td><td><meter max="{peak}" value="{v["size"]}"></meter> {v["size"]}</td><td>{bars}</td><td>{v["positive_groups"]}</td><td>{"review" if i in a.affected_folds else "none localized"}</td></tr>"""
        charts += "</table>"
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>FoldPlanner</title><style>body{font:16px system-ui;color:#133046;margin:4% auto;max-width:960px;padding:1em}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef5f8;padding:1em}td,th{text-align:left;padding:.65em;border-bottom:1px solid #acc}h1{color:#075c60}</style><h1>FoldPlanner</h1><pre>'
        + escape(body)
        + "</pre>"
        + charts
        + "<details><summary>Full specification and evidence</summary><pre>"
        + escape(json.dumps(obj, indent=2, ensure_ascii=False))
        + "</pre></details></html>"
    )


def save(result: Result | Audit, path: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = p.suffix[1:]
    if fmt == "csv":
        if not isinstance(result, Result) or not result.assignment:
            raise ValueError("CSV requires a verified assignment")
        data = "row,fold\n" + "".join(f"{i},{f}\n" for i, f in enumerate(result.assignment))
    else:
        data = render(result, "text" if fmt == "txt" else fmt)
    p.write_text(data, encoding="utf-8")
