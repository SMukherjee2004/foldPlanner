"""Build compact window-level features directly from the UCI HARTH ZIP."""

import hashlib
import io
import itertools
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/779/harth.zip"
SOURCE_HASH = "2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a"
AXES = [f"{sensor}_{axis}" for sensor in ["back", "thigh"] for axis in "xyz"]
FEATURES = [f"{axis}_{stat}" for stat in ["mean", "sd"] for axis in AXES]
NATIVE = [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 130, 140]
WINDOWS_SHA256 = "5afa1790d3fa40185690d2d86f2b70b6045b72f11a1105b7615b84c79abae12b"


def sha(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def source(path, download):
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / "source.zip"
            with (
                urllib.request.urlopen(URL, timeout=180) as response,
                temp.open("xb") as file,
            ):
                shutil.copyfileobj(response, file)
            if sha(temp) != SOURCE_HASH:
                raise ValueError("Unexpected UCI download. Check source before proceeding.")
            temp.rename(path)
    if sha(path) != SOURCE_HASH:
        raise ValueError("Unexpected HARTH archive SHA-256. Check the source version.")


def plurality(values, choices):
    counts = np.stack([(values == c).sum(axis=1) for c in choices], axis=1)
    maxima = counts.max(axis=1, keepdims=True)
    return np.array(choices)[counts.argmax(axis=1)], int(((counts == maxima).sum(axis=1) > 1).sum())


def extract(file, wearer):
    data = pd.read_csv(file, usecols=["timestamp", "label", *AXES])
    time = pd.to_datetime(data.timestamp, format="mixed", errors="raise")
    deltas = np.diff(time.to_numpy(dtype="datetime64[ns]")).astype(np.int64)
    step_ms = int(np.rint(np.median(deltas) / 1e6))
    if step_ms not in (10, 20) or data.isna().any().any() or not data.label.isin(NATIVE).all():
        raise ValueError(f"Unexpected data for {wearer}")
    # Treat differences over half a sample interval from nominal as discontinuities.
    step = step_ms * 1_000_000
    breaks = np.flatnonzero(np.abs(deltas - step) > step // 2) + 1
    edges = np.r_[0, breaks, len(data)]
    width = 5000 // step_ms
    starts = np.concatenate(
        [np.arange(a, b - width + 1, width) for a, b in itertools.pairwise(edges)]
    )
    idx = starts[:, None] + np.arange(width)
    x = data[AXES].to_numpy(dtype=np.float64)[idx]
    y = data.label.to_numpy()[idx]
    native, native_ties = plurality(y, NATIVE)
    merged, ties = plurality(np.minimum(y, 13), NATIVE[:9])
    out = pd.DataFrame(
        {"wearer": wearer, "start_row": starts, "native": native, "activity": merged}
    )
    out[FEATURES] = np.column_stack([x.mean(axis=1), x.std(axis=1, ddof=0)])
    details = {
        "wearer": wearer,
        "rows": len(data),
        "step_ms": step_ms,
        "breaks": len(breaks),
        "samples_per_window": width,
        "windows": len(out),
        "unused_rows": len(data) - len(out) * width,
        "native_ties": native_ties,
        "merged_ties": ties,
    }
    print(wearer, step_ms, "ms between samples,", len(out), "windows", flush=True)
    return out, details


def build(path, download):
    source(path, download)
    windows, summary = [], []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".csv"):
                continue
            with z.open(name) as file:
                rows, details = extract(file, Path(name).stem)
            windows.append(rows)
            summary.append(details)
    frame = pd.concat(windows, ignore_index=True)
    if frame.wearer.nunique() != 22 or frame.duplicated(["wearer", "start_row"]).any():
        raise ValueError("Unexpected subjects or duplicate rows")
    # Round before fitting, exactly as in the reference CSV.
    csv = frame.to_csv(index=False, float_format="%.6f", lineterminator="\n").encode()
    if hashlib.sha256(csv).hexdigest() != WINDOWS_SHA256:
        raise ValueError("Window table differs from the reference. Check the pinned environment.")
    print("Verified window CSV SHA-256", WINDOWS_SHA256)
    return pd.read_csv(io.BytesIO(csv)), pd.DataFrame(summary)
