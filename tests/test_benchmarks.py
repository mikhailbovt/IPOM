"""Offline regression checks for the public experiment drivers and reference tables."""

import csv
import hashlib
import json
import os
import runpy
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import torch

import ipom

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"


def rows(table):
    with (BENCH / "results" / f"{table}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def hashes(base):
    return {
        path.relative_to(base).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in base.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


@pytest.mark.parametrize("suite", ["comparison", "lifetime"])
def test_release_inputs_match_the_reference_inventory(suite):
    folder = BENCH / suite
    index = json.loads((folder / "CONTENTS.json").read_bytes())
    files = hashes(folder)
    del files["CONTENTS.json"]
    assert files == index["files"]
    assert hashes(ROOT / "src" / "ipom") == index["runtime"]


@pytest.mark.parametrize(
    ("script", "arguments"),
    [
        ("lifetime/review/cohort.py", ("lifetime/review", "lifetime/years", "4")),
        ("comparison/review/training.py", ("comparison/suite",)),
        (
            "comparison/review/evaluation.py",
            ("comparison/suite", "comparison/suite/reserved_reference.py"),
        ),
    ],
)
def test_independent_review_imports_outside_checkout(tmp_path, script, arguments):
    """Catch a missing or misordered isolated import before training a cohort."""
    site = Path(np.__file__).resolve().parents[1]
    args = [BENCH / arg if "/" in arg else arg for arg in arguments]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            "import sys,runpy; runpy.run_path(sys.argv.pop(1))",
            BENCH / script,
            site,
            *args,
        ],
        cwd=tmp_path,
        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        check=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    ("policy", "capacity", "answer"),
    [("first", 64, 6), ("first", 8192, 7), ("last", 8192, 8), ("off", 0, 0)],
)
def test_first_write_alias_and_revision(policy, capacity, answer):
    recall = runpy.run_path(str(BENCH / "mqar" / "recall.py"))
    # 65 aliases 1 only at the smaller capacity. The value of 1 is revised once.
    stream = torch.tensor([[65, 6, 1, 7, 1, 8, 1], [1, 1, 1, 1, 1, 1, 1]])
    output, _ = recall["step_through"](ipom, stream, policy, capacity)
    assert output[0, -1].item() == answer
    # A repetition can use the association only after seeing both earlier tokens.
    assert output[1, :2].tolist() == [0, 0]
    assert output[1, 2].item() == (0 if policy == "off" else 1)
    prefix, _ = recall["step_through"](ipom, stream[:, :5], policy, capacity)
    assert torch.equal(output[:, :5], prefix)


def test_scan_revise_only_one_of_two_identical_primitives(monkeypatch):
    folder = BENCH / "scan"
    for name in ("data", "induce"):
        spec = spec_from_file_location(name, folder / f"{name}.py")
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    revise = runpy.run_path(str(folder / "run.py"))["revise"]
    table = ipom.KeyMemory.empty(3, 16, writes=3, dtype=torch.float32)
    for address, kind in enumerate((1, 1, 2)):
        cell = torch.zeros(16)
        cell[:2] = torch.tensor([kind, 4]) / 16
        table = table.update(address, cell)
    snapshot = {"matrix": table.matrix, "present": table.present}
    before = table.matrix.clone()
    first = revise(snapshot, 0, 3)
    second = revise(first, 0, 6)
    assert torch.equal(snapshot["matrix"], before)
    assert torch.equal(second["matrix"][:, 1:], before[:, 1:])
    assert first["matrix"][1, 0].item() == 3 / 16
    assert second["matrix"][1, 0].item() == 6 / 16
    with pytest.raises(ValueError, match="primitive"):
        revise(snapshot, 2, 1)


def test_effects_recover_the_paired_counts():
    rates = {
        (r["budget"], r["memory"], r["operator"]): r
        for r in rows("operators")
        if r["memory"] in {"own", "common"}
    }
    assert len(rates) == 24
    seen = set()
    for c in rows("contrasts"):
        key = c["budget"], c["memory"], c["other"]
        assert key not in seen
        seen.add(key)
        left = rates[c["budget"], c["memory"], "ipom"]
        right = rates[key]
        assert left["cases"] == right["cases"] == "32768"
        for a, b in (
            ("complete", "difference"),
            ("family_a", "family_a"),
            ("family_b", "family_b"),
        ):
            assert int(left[a]) - int(right[a]) == int(c[b])
        assert int(c["family_a"]) + int(c["family_b"]) == int(c["difference"])
        assert int(c["low"]) <= int(c["difference"]) <= int(c["high"])
        if int(c["direction"]):
            assert int(c["sign_flips"]) * 400 <= 2**32
            assert int(c["family_a"]) * int(c["family_b"]) > 0
            assert int(c["low"]) > 0.05 * 32768 or int(c["high"]) < -0.05 * 32768
    assert len(seen) == 20


def test_history_counts_distinguish_evidence_from_active_state():
    ages = rows("ages")
    assert len(ages) == 9
    for row in ages:
        assert int(row["answerable"]) + int(row["require_refusal"]) == int(row["questions"])
        assert int(row["active_bytes"]) == 14 * 1024
        assert int(row["events_per_owner"]) == 32 + int(row["day"]) * 128
        assert int(row["evidence_bytes"]) == int(row["events_per_owner"]) * 36
        assert int(row["hot_only_exact"]) <= int(row["exact"]) <= int(row["questions"])
    assert sum(int(row["questions"]) for row in ages) == 110592
    assert sum(int(row["answerable"]) for row in ages) == 67072
    assert int(ages[-1]["events_per_owner"]) * 128 == 29904896
