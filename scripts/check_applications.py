"""Recreate three synthetic applications from an installed IPOM wheel and its sources."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import ipom

ROOT = Path(__file__).resolve().parents[1]


def require(ok, event):
    if not ok:
        raise RuntimeError(event)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree(path):
    return {p.relative_to(path).as_posix(): digest(p) for p in path.rglob("*") if p.is_file()}


def record(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


class Runs:
    def __init__(self, directory, application):
        self.home = directory / application
        self.script = ROOT / "examples" / application / "demo.py"
        self.steps = []

    def __call__(self, action, *, rejected=None):
        readonly = rejected is not None or action in {"show", "check", "inspect"}
        if readonly:
            before = tree(self.home)
        result = subprocess.run(
            [sys.executable, "-E", "-s", "-B", self.script, action, self.home],
            cwd=self.home.parent,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=600,
        )
        if readonly:
            require(tree(self.home) == before, f"{action} changed a read-only state")
        item = {"action": action, "exit": result.returncode}
        self.steps.append(item)
        if rejected is not None:
            require(
                result.returncode != 0 and not result.stdout and rejected.encode() in result.stderr,
                f"expected rejection of {action} ({rejected})",
            )
            item["rejected"] = rejected
            return None
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        item["output"] = json.loads(result.stdout)
        return item["output"]


def directory(run):
    start = run("start")
    require(start["imagined"] == dict(town=2, district=3, neighbor=2), "branch")
    run("clear", rejected="unexpected command")
    states = [start, run("move"), run("withdraw"), run("clear")]
    require(run("show") == states[-1], "lost withdrawal")
    answers = [(r["town"], r["district"], r["neighbor"]) for r in states]
    require(answers == [(1, 4, 2), (0, 0, 2), (2, 3, 2), (0, 0, 2)], "directory answers")
    require([r["generation"] for r in states] == [2, 3, 4, 5], "directory stamps")
    require(
        set(states[-1]["sources"]) == {"map", "start-query1", "outdated", "unknown"},
        "retired witnesses",
    )


def bench(run):
    first = run("start")
    order = ["red", "blue", "red"]
    require(first["order"] == first["relearned"] == order, "optical path")
    require(first["blue_unchanged"] and first["reset"] == ["red", "science"], "drive isolation")
    require(max(first["error_before"], first["error_after"]) < 0.01, "calibration")
    source = run.home
    run.home = source.with_name("restored")
    run.home.mkdir()
    for name in ("observations.db", "pending.json"):
        shutil.copyfile(source / name, run.home / name)
    pending = run("show")
    require(pending["remaining"] == 2 and pending["image"] == first["image"], "cold prefix")
    result = run("finish")
    require(result["lanes"] == 16 and result["remaining"] == 0, "incomplete exposure")
    require(result["generation"] == pending["generation"] + 1, "missing release")
    run("finish", rejected="Conflict")
    require(run("show")["remaining"] == 0, "stale clock")
    shutil.copyfile(source / "fixture.json", run.home / "fixture.json")
    require(run("check")["max_coordinate_error"] < 0.01, "wrong physical output")


def line(run):
    first = run("start")
    image = ipom.SystemImage.load(run.home / "system", expected=first["image"])
    manifest = image.manifest
    require(manifest.digest == digest(run.home / "system" / "manifest.ipom"), "manifest")
    saved = run("show")
    require(first["order"] == saved["order"] == ["south", "north", "north"], "first order")
    for i, last in enumerate(("north", "south")):
        route = run("route")
        scores = route["first_lane_scores"]
        require(len(scores) == 6 and all(math.isfinite(v) for v in scores), "scores")
        index = route["first_lane_index"]
        require(
            type(index) is int and 0 <= index < 6 and scores[index] == min(scores),
            "unfavorable route",
        )
        require(run("show")["remaining"] == route["remaining"] == 2, "line prefix")
        run("change", rejected="finish the current job")
        done = run("finish")
        require(done["job"] == route["job"] == f"order{i}", "job identity")
        require(done["producer"] == last, "wrong final machine")
        run("finish", rejected="no job in progress")
        if i == 0:
            proposal = run("inspect")
            change = run("change")
            require(change["proposed"] == proposal["proposed"], "unexpected intervention")
            require(change["proposed"]["discard"] == ["north", "path"], "edit scope")
            require(change["order"] == ["north", "south", "south"], "second order")
    final = run("show")
    require(final["image"] == saved["image"] == image.digest, "base system")
    require(
        final["remaining"] == 0 and final["meter_first_lane"] == saved["meter_first_lane"],
        "wrong final state",
    )
    names = set(saved["active"])
    require(names == set(final["active"]), "missing roles")
    changed = {k for k in names if saved["active"][k] != final["active"][k]}
    require(changed == {"north", "path"}, "versions")
    return ipom.decode(manifest.to_bytes())


def check(root):
    require(not root.is_relative_to(ROOT), "choose a fresh directory outside the source tree")
    spec = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    release = version("ipom")
    require(release == spec["project"]["version"], "install the matching distribution first")
    package = Path(ipom.__file__).resolve().parent

    def inventory(folder):
        return {k: v for k, v in tree(folder).items() if k.endswith((".py", ".cpp", ".typed"))}

    require(inventory(package) == inventory(ROOT / "src" / "ipom"), "different installed source")
    root.mkdir(exist_ok=False)
    counts = {}
    for name, inspect in (("registry", directory), ("optics", bench), ("line", line)):
        run = Runs(root, name)
        manifest = inspect(run)
        record(root / (name + ".json"), run.steps)
        counts[name] = len(run.steps)
        if manifest is not None:
            record(root / "manifest.json", manifest)
    summary = {
        "ipom": release,
        "processes": counts,
        "manifest": digest(root / "line" / "system" / "manifest.ipom"),
    }
    record(root / "result.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory outside the source tree")
    args = parser.parse_args()
    print(json.dumps(check(args.destination.resolve()), indent=2))
