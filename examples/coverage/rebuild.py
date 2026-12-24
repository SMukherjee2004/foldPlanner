"""Optional rebuild of the coverage counts from checksum-verified UCI source ZIPs."""

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    152: (
        "connectionist+bench+vowel+recognition+deterding+data",
        "65af0381f52f1805cd0e0c18e84652a95da6bd6e0288337e6642e4b6d5f51018",
    ),
    174: (
        "parkinsons",
        "9baccfbcdac15d6d9347b37c2a352fb31d65c52e367df5a47d7543a55c75b0ab",
    ),
    240: (
        "human+activity+recognition+using+smartphones",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    ),
    342: (
        "mice+protein+expression",
        "5b46e1f4e104506397db9c1968e7ea43adceec844a2f55ed5cb38a944057a26d",
    ),
    406: (
        "anuran+calls+mfccs",
        "f440702d581b8d7edf2cd7ed336abe3211fc686792eef3b2665a6f3008bbbc81",
    ),
    427: (
        "activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor",
        "b05fb0ddadffcb5ec70f1b340d57f5345a1150bd603e8c0299a67ccf3c4ac8dc",
    ),
    470: (
        "parkinson+s+disease+classification",
        "f161da296e4d6adbf8cc2f5d78c9b9c924f7dcd290b6f4c27424841df644e991",
    ),
}


def path_for(folder, number):
    slug, expected = SOURCES[number]
    path = folder / f"{number}.zip"
    if not path.exists():
        folder.mkdir(exist_ok=True, parents=True)
        url = f"https://archive.ics.uci.edu/static/public/{number}/{slug}.zip"
        with urllib.request.urlopen(url, timeout=300) as stream:
            content = stream.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Unexpected source digest for {number}")
        path.write_bytes(content)
    with path.open("rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != expected:
            raise ValueError(f"Source digest mismatch for {number}")
    return path


def labels(n, z, train_only=False):
    if n == 152:
        data = np.loadtxt(z.open("vowel-context.data"), dtype=int, usecols=(1, 13))
        return data[:, 0], data[:, 1]
    if n == 174:
        df = pd.read_csv(z.open("parkinsons.data"))
        return df.name.str.rsplit("_", n=1).str[0], df.status
    if n == 240:
        with zipfile.ZipFile(BytesIO(z.read("UCI HAR Dataset.zip"))) as sub:

            def both(prefix):
                return np.concatenate(
                    [
                        np.loadtxt(
                            sub.open(f"UCI HAR Dataset/{part}/{prefix}_{part}.txt"), dtype=int
                        )
                        for part in (("train",) if train_only else ("train", "test"))
                    ]
                )

            return both("subject"), both("y")
    if n == 342:
        import xlrd

        sheet = xlrd.open_workbook(file_contents=z.read("Data_Cortex_Nuclear.xls")).sheet_by_index(
            0
        )
        ids = [v.rsplit("_", 1)[0] for v in sheet.col_values(0, start_rowx=1)]
        return ids, sheet.col_values(sheet.ncols - 1, start_rowx=1)
    if n == 406:
        df = pd.read_csv(z.open("Frogs_MFCCs.csv"))
        return df.RecordID, df.Species
    if n == 427:
        # File names distinguish trials. They do not link people across trials.
        groups, activities = [], []
        for name in sorted(z.namelist()):
            if re.fullmatch(r"S[12]_Dataset/d[12]p\d+[MF]", name):
                df = pd.read_csv(z.open(name), header=None)
                groups.extend([name] * len(df))
                activities.extend(df[8].tolist())
        return groups, activities
    if n == 470:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "features.rar"
            path.write_bytes(z.read("pd_speech_features.rar"))
            raw = subprocess.check_output(
                [shutil.which("bsdtar") or "tar", "-xOf", str(path), "pd_speech_features.csv"]
            )
        df = pd.read_csv(BytesIO(raw), header=1)
        return df["id"], df["class"]
    raise ValueError(n)


def rebuild(cache, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["uci_id", "group", "class", "observations"])
        for number in SOURCES:
            with zipfile.ZipFile(path_for(cache, number)) as z:
                ids, values = labels(number, z)
                if number == 240:
                    people, classes = labels(number, z, train_only=True)
                    _, index = np.unique(people, return_inverse=True)
                    matrix = np.zeros((len(set(people)), 6), dtype=int)
                    np.add.at(matrix, (index, classes - 1), 1)
                    expected = np.loadtxt(
                        Path(__file__).with_name("train.csv"), delimiter=",", skiprows=1, dtype=int
                    )
                    np.testing.assert_array_equal(matrix, expected)
                    print("HAR training-only counts verified.")
            if pd.isna(ids).any() or pd.isna(values).any():
                raise ValueError(f"Missing group or label in dataset {number}")
            groups = np.unique(ids, return_inverse=True)[1]
            targets = np.unique(values, return_inverse=True)[1]
            counts = Counter(zip(groups, targets, strict=True))
            for (group, label), count in sorted(counts.items()):
                writer.writerow([number, group, label, count])
            print(number, len(ids), "rows", len(set(groups)), "groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/coverage/cache"))
    parser.add_argument("--out", type=Path, default=Path("outputs/coverage/counts.csv"))
    args = parser.parse_args()
    rebuild(args.cache, args.out)
    reference = Path(__file__).with_name("counts.csv")
    if reference.read_text(encoding="utf-8") != args.out.read_text(encoding="utf-8"):
        raise SystemExit("Counts differ from the bundled table")
    print("All counts match.")
