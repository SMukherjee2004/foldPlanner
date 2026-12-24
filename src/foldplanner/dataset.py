"""Validate row metadata and aggregate independent groups into assignment units."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np


def integer(value: Any, lower: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not lower <= int(value) <= 2**31 - 1
    ):
        raise ValueError(f"Expected an integer in [{lower}, 2147483647], got {value!r}")
    return int(value)


def key(v: Any) -> str | int:
    if isinstance(v, str) and v.strip():
        return str(v)
    if isinstance(v, Integral) and not isinstance(v, bool):
        return int(v)
    raise ValueError("Labels, recordings and groups must be nonmissing strings or integers")


def vector(a: Any) -> list:
    if isinstance(a, (str, bytes, dict)) or getattr(a, "ndim", 1) != 1:
        raise ValueError("Expected a 1D sequence")
    return [key(x) for x in a]


def windows(rows: Any, n: int) -> tuple:
    if rows is None:
        return ()
    out = []
    for rec, start, end in rows:
        if (
            any(
                isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t)
                for t in (start, end)
            )
            or start >= end
        ):
            raise ValueError("Expected finite half-open windows with start < end")
        out.append((key(rec), start, end))
    if len(out) != n:
        raise ValueError("One window per row is required")
    return tuple(out)


@dataclass(frozen=True)
class Dataset:
    classes: tuple
    y: np.ndarray
    groups: np.ndarray
    ids: tuple
    units: np.ndarray
    table: np.ndarray
    links: tuple
    group_links: tuple
    intervals: tuple
    multilabel: bool

    @property
    def n(self) -> int:
        return len(self.groups)

    @property
    def totals(self) -> np.ndarray:
        return self.table.sum(axis=0)

    @classmethod
    def make(
        cls,
        y: Any,
        groups: Any,
        *,
        classes: Any = None,
        links: Any = (),
        group_links: Any = (),
        intervals: Any = None,
    ) -> Dataset:
        gs = vector(groups)
        n = len(gs)
        if not n:
            raise ValueError("Empty dataset")
        codes: dict[Any, int] = {}
        g = np.fromiter((codes.setdefault(i, len(codes)) for i in gs), dtype=np.int64, count=n)
        m = len(codes)
        names = vector(classes) if classes is not None else None
        multilabel = getattr(y, "ndim", None) == 2 or (
            isinstance(y, (list, tuple)) and len(y) and isinstance(y[0], (tuple, list, np.ndarray))
        )
        if multilabel:
            mat = np.asarray(y, dtype=object) if not isinstance(y, np.ndarray) else y
            if (
                mat.ndim != 2
                or mat.shape[0] != n
                or not mat.shape[1]
                or not np.isin(mat, [0, 1]).all()
            ):
                raise ValueError("Expected an N by C binary indicator matrix")
            if names is None:
                names = list(range(mat.shape[1]))
            if len(names) != mat.shape[1]:
                raise ValueError("Wrong number of class names")
            mat = mat.astype(np.int8)
        else:
            labels = vector(y)
            if len(labels) != n:
                raise ValueError("Row counts differ")
            if names is None:
                names = list(dict.fromkeys(labels))
            index = {c: i for i, c in enumerate(names)}
            if not set(labels) <= index.keys():
                raise ValueError("Undeclared label")
            mat = np.zeros((n, len(names)), dtype=np.int8)
            mat[np.arange(n), [index[v] for v in labels]] = 1
        if len(set(names)) != len(names):
            raise ValueError("Duplicate class name")
        parents = list(range(m))

        def root(i: int) -> int:
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        def union(i: int, j: int) -> None:
            parents[root(i)] = root(j)

        edges = tuple((integer(i), integer(j)) for i, j in links)
        for i, j in edges:
            if max(i, j) >= n:
                raise ValueError("Link outside row range")
            union(g[i], g[j])
        pairs = tuple((key(i), key(j)) for i, j in group_links)
        for a, b in pairs:
            if a not in codes or b not in codes:
                raise ValueError("Unknown linked group")
            union(codes[a], codes[b])
        times = windows(intervals, n)
        active: dict[Any, tuple] = {}
        for i in sorted(range(len(times)), key=lambda r: times[r][1]):
            rec, start, end = times[i]
            if rec in active and active[rec][0] > start:
                last, j = active[rec]
                union(g[i], g[j])
                if last >= end:
                    continue
            active[rec] = (end, i)
        _, inv = np.unique([root(i) for i in range(m)], return_inverse=True)
        units = inv[g]
        counts = np.zeros((m, len(names)), dtype=np.int64)
        np.add.at(counts, g, mat)
        columns = np.column_stack((np.bincount(g), np.ones(m, dtype=int), counts, counts > 0))
        table = np.zeros((int(inv.max()) + 1, columns.shape[1]), dtype=np.int64)
        np.add.at(table, inv, columns)
        for arr in (mat, g, units, table):
            arr.flags.writeable = False
        return cls(
            tuple(names), mat, g, tuple(codes), units, table, edges, pairs, times, bool(multilabel)
        )
