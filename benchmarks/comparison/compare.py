"""Compare small learned operators across two resource conditions and two memory conditions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE, NETS, EXEC, REVIEW = (HERE / k for k in ("suite", "nets", "execution", "review"))
METHODS = ["ipom", "mono", "transformer", "moe_total", "moe_active", "ssm"]
VARIANTS = ["nocommon", "noreason", "state", "command", "wrong", "reverse", "nowrite", "foreign"]
FIXED = ["formula", "near", "mean", "empty"]
TRAINING = ["init", "start", "finish", "predict"]
EVALUATION = ["initial", "change", "replay", "acquire"]


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tree(root):
    check(root.is_dir(), f"Missing directory {root}")
    rows = {}
    for file in root.rglob("*"):
        check(not file.is_symlink(), f"Unexpected link {file}")
        if file.is_file() and "__pycache__" not in file.parts:
            rows[file.relative_to(root).as_posix()] = sha(file)
    return rows


def transfer(source, target, names):
    target.mkdir(parents=True, exist_ok=True)
    for file in names:
        original, new = source / file, target / file
        check(not new.exists(), f"Refuse to replace {new}")
        shutil.copyfile(original, new)
        check(sha(original) == sha(new), f"Transfer error for {new}")


def inspect_bundle():
    check(
        __debug__ and sys.flags.isolated and sys.dont_write_bytecode,
        "Run python -I -B compare.py. Do not enable optimization.",
    )
    check(
        sys.platform == "win32" and sys.version_info[:2] == (3, 13), "Windows CPython 3.13 required"
    )
    index = read(HERE / "CONTENTS.json")
    files = tree(HERE)
    del files["CONTENTS.json"]
    check(index["files"] == files, "Unexpected validation files")
    check(index["ipom"] == md.version("ipom") == "0.2.0", "Install the matching IPOM wheel")
    check(
        md.version("numpy") == "2.3.5" and md.version("torch") == "2.9.1+cpu",
        "This profile uses NumPy 2.3.5 and PyTorch 2.9.1",
    )
    site = Path(importlib.util.find_spec("ipom").origin).resolve().parent.parent
    check(site.is_relative_to(Path(sys.prefix).resolve()), "Use an environment-local wheel")
    check(tree(site / "ipom") == index["runtime"], "Runtime bytes differ from the release")
    for module in ("torch", "numpy"):
        check(
            Path(importlib.util.find_spec(module).origin).resolve().parent.parent == site,
            "Use one local site-packages directory",
        )
    return site


def specifications():
    labels = {"size": [24, 20, 18, 18, 18, 18], "work": [33, 37, 33, 42, 39, 32]}
    training = dict(
        methods=METHODS,
        series=labels,
        seeds=[210000001 + 11003 * j for j in range(32)],
        lessons=[220000003 + 13001 * j for j in range(32)],
        questions=[230000003 + 17011 * j for j in range(32)],
        control=128,
        trials=256,
        batch=16,
        steps=960,
        mid=480,
        interval=60,
        eta=0.85,
        l2=0.01,
        lr=0.003,
        balance=0.01,
    )
    design = dict(
        worlds=[
            [310000003 + 19001 * i for i in range(256)],
            [320000009 + 21001 * i for i in range(256)],
        ],
        mix=330000011,
        pairs=2,
        closed=True,
    )
    streams = (
        training["seeds"]
        + training["lessons"]
        + training["questions"]
        + [seed for family in design["worlds"] for seed in family]
        + [design["mix"]]
    )
    check(len(set(streams)) == len(streams) == 609, "Unexpected stream reuse")
    scheduled = {key: training[key] for key in ("seeds", "methods", "series", "l2", "eta")}
    order = {}
    for i, series in enumerate(("size", "work")):
        rows = []
        for j in range(32):
            for position in range(12):
                t = position + 5 * j + 7 * i
                rows.append([j, METHODS[t // 2 % 6], ("own", "common")[t % 2]])
            rows.extend([j, "ipom", key] for key in VARIANTS)
        order[series] = rows
    order["size"].extend([-1, key, "fixed"] for key in FIXED)
    check(sum(len(v) for v in order.values()) == 1284, "Unexpected roster")
    scheduled["roster"] = order
    design["actor"] = scheduled
    return training, design


class Run:
    def __init__(self, directory, site):
        self.root, self.site = directory, site
        self.ticks = time.perf_counter()
        self.env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            self.env.pop(key, None)
        scratch = directory / "scratch"
        scratch.mkdir()
        for key in ("TEMP", "TMP", "TMPDIR"):
            self.env[key] = str(scratch)
        for key in (
            "XDG_CACHE_HOME",
            "TORCH_HOME",
            "TORCH_EXTENSIONS_DIR",
            "CUDA_CACHE_PATH",
            "MPLCONFIGDIR",
            "PYTHONPYCACHEPREFIX",
            "TRITON_CACHE_DIR",
            "PIP_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "NUMBA_CACHE_DIR",
            "HF_HOME",
        ):
            self.env[key] = str(scratch / key)
        self.env.update(
            CUDA_VISIBLE_DEVICES="",
            CUDA_CACHE_DISABLE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
        )
        self.logs = directory / "logs"
        self.logs.mkdir()
        save(
            directory / "spec.json",
            dict(
                cohorts=32,
                examples=1024,
                runtime=md.version("ipom"),
                torch=md.version("torch"),
                numpy=md.version("numpy"),
                python=sys.version,
                proof=sha(HERE / "CONTENTS.json"),
            ),
        )

    def task(self, name, work, script, *args, installed=False, report=None):
        work.mkdir(exist_ok=True, parents=True)
        path = report or (self.logs / (name + ".out"))
        error = self.logs / (name + ".err")
        command = [sys.executable, "-I", "-B", "-S", "-u", script, self.site]
        if installed:
            command.append(self.site)
        command.extend(args)
        start = time.perf_counter()
        print(f"{start - self.ticks:8.1f}s  {name}", flush=True)
        with path.open("xb") as out, error.open("xb") as err:
            rc = subprocess.run(
                list(map(str, command)),
                cwd=work,
                env=self.env,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            ).returncode
        save(
            self.logs / (name + ".json"),
            dict(
                exit=rc,
                seconds=time.perf_counter() - start,
                out=sha(path),
                error=sha(error),
                code=sha(script),
            ),
        )
        check(rc == 0, f"{name} failed. Inspect {error}")
        return path

    def budget(self):
        work = self.root / "resources"
        self.task(
            "measure",
            work,
            SUITE / "geometry.py",
            NETS,
            installed=True,
            report=work / "geometry.out",
        )
        check(read(self.task("budget", work, REVIEW / "resources.py"))["passed"], "Budget mismatch")

    def train(self, config):
        work = self.root / "training"
        work.mkdir()
        save(work / "config.json", config)
        actor = {k: v for k, v in config.items() if k not in ("lessons", "questions")}
        for label in TRAINING:
            for series in config["series"]:
                (work / label / series).mkdir(parents=True)
            save(work / label / "config.json", actor)
        self.task("material", work, SUITE / "material.py")
        records = {}
        for i, label in enumerate(TRAINING):
            stage = work / label
            if i:
                previous = work / TRAINING[i - 1]
                for series in config["series"]:
                    for j in range(32):
                        for kind in METHODS:
                            item = f"{j}-{kind}.pt"
                            src = previous / series / (item if i == 1 else "next-" + item)
                            dst = stage / series / item
                            check(not dst.exists(), "Repeated checkpoint")
                            shutil.copyfile(src, dst)
                            check(sha(src) == sha(dst), "Weights changed during handoff")
            before = tree(stage)
            self.task(label, stage, SUITE / "fit.py", NETS, label, installed=True)
            records[label] = tree(stage)
            check(
                all(records[label].get(k) == h for k, h in before.items()), "Changed training input"
            )
        proof = self.task(
            "readout", work, REVIEW / "training.py", SUITE, report=work / "recount.out"
        )
        check(
            all(tree(work / k) == v for k, v in records.items()),
            "Training review modified evidence",
        )
        result = read(proof)
        save(work / "receipt.json", dict(result=result))
        check(
            result["denied"] and result["analytic"] and result["error"] <= 1.0e-7,
            "Numerical review",
        )
        check(len(result["rows"]) == 384 and len(result["controls"]) == 32, "Missing training")
        return work, result

    def evaluate(self, training, fit, config):
        work = self.root / "evaluation"
        work.mkdir()
        for label in EVALUATION:
            (work / label).mkdir()
        save(work / "config.json", config)
        self.task("population", work, SUITE / "reserved.py")
        records = {}
        for i, label in enumerate(EVALUATION):
            stage = work / label
            save(stage / "actor.json", config["actor"])
            for series, roster in config["actor"]["roster"].items():
                target = stage / series
                target.mkdir()
                if i:
                    base = work / EVALUATION[i - 1] / series
                    for identity in roster:
                        tag = "-".join(map(str, identity)) + ".bin"
                        src, dst = base / ("out-" + tag), target / ("in-" + tag)
                        check(not dst.exists(), "Duplicate memory")
                        shutil.copyfile(src, dst)
                        check(sha(src) == sha(dst), "Memory transfer changed")
            for row in fit["rows"]:
                key = row["series"]
                item = str(row["group"]) + "-" + row["method"] + ".pt"
                transfer(training / "predict" / key, stage / key, [item])
                check(sha(stage / key / item) == row["sha"], "Stale trained model")
            before = tree(stage)
            self.task(label, stage, SUITE / "four.py", NETS, EXEC, label, installed=True)
            records[label] = tree(stage)
            check(
                all(records[label].get(k) == h for k, h in before.items()),
                "Evaluation input changed",
            )
        proof = self.task(
            "physics",
            work,
            REVIEW / "evaluation.py",
            SUITE,
            SUITE / "reserved_reference.py",
            report=work / "recount.out",
        )
        check(
            all(tree(work / k) == v for k, v in records.items()),
            "Evaluation review modified evidence",
        )
        result = read(proof)
        check(result["checked"] == 1284, "Missing trajectories")
        save(work / "receipt.json", dict(result=result))
        return work, result

    def report(self, training, evaluation, fit, responses):
        work = self.root / "statistics"
        args = [evaluation, training]
        split = read(
            self.task(
                "separation", work, REVIEW / "separation.py", *args, SUITE / "reserved_reference.py"
            )
        )
        check(split["overlap"] == 0, "Exact overlap with lessons")
        self.task("bootstrap", work, SUITE / "paired.py", *args)
        artifacts = tree(work)
        final = read(self.task("statistics", work, REVIEW / "statistics.py", *args))
        check(tree(work) == artifacts, "Statistical review modified evidence")
        check(len(final["contrasts"]) == 20, "Comparison count")
        check(inspect_bundle() == self.site, "Validation material changed")
        summary = dict(
            models=len(fit["rows"]),
            controls=fit["eligible"],
            measurements=responses["checked"] * 1024,
            separation=split,
            **final,
        )
        save(self.root / "RESULT.json", summary)
        print(json.dumps({k: v["direction"] for k, v in final["contrasts"].items()}, indent=2))

    def run(self):
        self.budget()
        self.task("mock_split", self.root / "mock", REVIEW / "separation.py")
        self.task("mock_bootstrap", self.root / "mock", SUITE / "paired.py")
        self.task("mock_check", self.root / "mock", REVIEW / "statistics.py")
        train, exam = specifications()
        prepared, fit = self.train(train)
        held, responses = self.evaluate(prepared, fit, exam)
        self.report(prepared, held, fit, responses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["check", "full"])
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    site = inspect_bundle()
    specifications()
    if args.profile == "check":
        check(args.output is None, "No output directory needed")
        print("Verified comparison files and IPOM 0.2.0")
        return
    check(args.output is not None, "Specify a new folder on a data drive")
    destination = args.output.resolve()
    check(
        not destination.exists() and not destination.is_relative_to(HERE),
        "Use an empty sibling folder",
    )
    check(destination.parent.is_dir() and destination.drive.upper() != "C:", "Choose a data drive")
    check(
        shutil.disk_usage(destination.parent).free > 36 * 2**30, "Reserve 36 GiB on the data drive"
    )
    destination.mkdir()
    Run(destination, site).run()


if __name__ == "__main__":
    main()
