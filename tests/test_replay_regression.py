"""Exercise the actual solve -> saved JSON -> audit path on both releases."""

import json

from foldplanner.cli import main


def test_changed_order(tmp_path):
    csv, artifact = tmp_path / "d.csv", tmp_path / "saved.json"
    args = [str(csv), "--target", "label", "--group", "patient", "--folds", "2", "-q"]
    lines = [f"{i},{v}\n" for i in range(4) for v in "AB"]
    csv.write_text("patient,label\n" + "".join(lines))
    assert main(["solve", *args, "--output", str(artifact)]) == 0
    folds = json.loads(artifact.read_text())["assignment"]
    j = next(i for i in range(8) if folds[i] != folds[0])
    lines[:2], lines[j : j + 2] = lines[j : j + 2], lines[:2]
    csv.write_text("patient,label\n" + "".join(lines))
    assert main(["audit", *args, "--splits", str(artifact)]) != 0


def test_missing_policy(tmp_path):
    csv, artifact = tmp_path / "d.csv", tmp_path / "saved.json"
    args = [str(csv), "--target", "label", "--group", "patient", "--folds", "2", "-q"]
    csv.write_text("patient,label\n0,A\n1,A\n2,B\n3,B\n")
    rule = ["--min-groups-per-class", "1"]
    assert main(["solve", *args, *rule, "--output", str(artifact)]) == 0
    report = json.loads(artifact.read_text())
    report["assignment"] = [0, 0, 1, 1]
    artifact.write_text(json.dumps(report))
    assert main(["audit", *args, *rule, "--splits", str(artifact)]) != 0
    assert main(["audit", *args, "--splits", str(artifact)]) != 0
