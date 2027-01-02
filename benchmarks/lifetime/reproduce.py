"""Reproduce IPOM learning, five years of events and a new workcell in a fresh folder."""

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
YEARS, CELL, REVIEW = (HERE / k for k in ("years", "workcell", "review"))
DAYS = [0, 1, 30, 180, 365, 730, 1095, 1460, 1825]
ACCOUNT = ("owner.db", "model.npz", "active.json")
REMEMBER = ("questions1825.npy", "tests1825.npz", "evidence.bin")
STEPS = ("open", "link", "run", "detect", "update", "resume", "cold", "further", "last")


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
        "Run python -I -B reproduce.py. Do not enable optimization.",
    )
    index = read(HERE / "CONTENTS.json")
    files = tree(HERE)
    del files["CONTENTS.json"]
    check(index["files"] == files, "Unexpected validation files")
    check(index["ipom"] == md.version("ipom") == "0.2.0", "Install the matching IPOM wheel")
    check(
        md.version("numpy") == "2.3.5" and md.version("torch").split("+")[0] == "2.9.1",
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


def seeds(full):
    return [49000009 + 1297 * j for j in range(32)] if full else [46200001]


def owners(full):
    group = []
    for j in range(len(seeds(full))):
        for d in range(2):
            for b in range(2):
                stem = "owner" if full else "life"
                name = f"{stem}{j:02d}{d}{b}"
                s = (
                    51000011 + 19997 * j + 631 * d + 107 * b
                    if full
                    else 47000003 + 701 * d + 109 * b
                )
                pair = 52000013 + 19891 * j + 449 * d if full else 48000017 + 503 * d
                group.append(
                    dict(
                        name=name,
                        seed=s,
                        pair=pair,
                        model=j,
                        domain=d,
                        twin=b,
                        days=DAYS,
                        rate=128,
                        related=True,
                        clock=1,
                    )
                )
    return group


class Run:
    def __init__(self, directory, full, site):
        self.root, self.full, self.site = directory, full, site
        self.items = owners(full)
        self.names = [v["name"] for v in self.items]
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
                full=full,
                owners=self.items,
                kernels=seeds(full),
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

    def train(self):
        output = self.root / "learning"
        output.mkdir()
        starts = seeds(self.full)
        save(output / "seeds.json", starts)
        stages = ["init", "start", "finish", "practice"]
        for label in stages:
            transfer(output, output / label, ["seeds.json"])
        self.task("course", output, YEARS / "school.py")
        for i, label in enumerate(stages):
            role = output / label
            if i:
                prior = output / stages[i - 1]
                for j in range(len(starts)):
                    if label == "practice":
                        transfer(prior, role, [f"kernel{j}.npz"])
                    else:
                        for prefix in ("", "check"):
                            src = prior / f"next{prefix}{j}.pt"
                            dst = role / f"{prefix}{j}.pt"
                            shutil.copyfile(src, dst)
                            check(sha(src) == sha(dst), "Optimizer transfer")
            before = tree(role)
            self.task(label, role, YEARS / "fit.py", YEARS, label, installed=True)
            check(all(sha(role / k) == h for k, h in before.items()), "Practice input changed")
        proof = self.task("readout", output, REVIEW / "curriculum.py", YEARS)
        result = read(proof)
        save(output / "receipt.json", dict(result=result))
        check(result["passed"] and len(result["rows"]) == len(starts), "Shared basis failed")
        return output / "practice"

    def age(self, kernels):
        output = self.root / "lifetimes"
        public = output / "public"
        collection = output / "passage"
        public.mkdir(parents=True)
        save(public / "spec.json", self.items)
        self.task("streams", public, YEARS / "open_life.py", YEARS)
        specification = tree(public)
        previous = None
        for day in DAYS:
            live, cold = output / f"advance{day}", output / f"cold{day}"
            for item in self.items:
                name = item["name"]
                if previous is not None:
                    transfer(previous / name, live / name, (*ACCOUNT, "evidence.bin"))
                else:
                    seed = kernels / f"kernel{item['model']}.npz"
                    target = live / name / "model.npz"
                    target.parent.mkdir(parents=True)
                    shutil.copyfile(seed, target)
                    check(sha(target) == sha(seed), "Wrong kernel")
                feed = [f"events{day}.npy", f"questions{day}.npy", f"lesson{day}.npz"]
                feed.extend(p.name for p in (public / name).glob(f"response{day}_*.npy"))
                transfer(public / name, live / name, feed)
            self.task(
                f"live{day}",
                live,
                YEARS / "launch.py",
                YEARS,
                "advance",
                day,
                *self.names,
                installed=True,
                report=output / f"advance{day}.out",
            )
            for name in self.names:
                check(not list((live / name).glob("owner.db-*")), "Unfinished writer")
                transfer(live / name, cold / name, (*ACCOUNT, "evidence.bin"))
                transfer(public / name, cold / name, [f"questions{day}.npy", f"tests{day}.npz"])
                transfer(
                    live / name,
                    collection / name,
                    [f"routed{day}.npy", f"advance{day}.npz", f"result{day}.npz"],
                )
            before = tree(cold)
            check(len(before) == 6 * len(self.names), "Unexpected restart input")
            self.task(
                f"cold{day}",
                cold,
                YEARS / "launch.py",
                YEARS,
                "restart",
                day,
                *self.names,
                installed=True,
                report=output / f"restart{day}.out",
            )
            check(all(sha(cold / k) == v for k, v in before.items()), "Mutable examination")
            for name in self.names:
                transfer(
                    cold / name, collection / name, [f"restart{day}.npz", f"transfer{day}.npz"]
                )
            previous = live
        for name in self.names:
            transfer(previous / name, collection / name, (*ACCOUNT, "evidence.bin"))
        frozen = tree(collection)
        result = read(
            self.task(
                "lifetime", output, REVIEW / "cohort.py", REVIEW, YEARS, 128 if self.full else 4
            )
        )
        check(
            tree(collection) == frozen and tree(public) == specification, "Changed lifetime input"
        )
        save(output / "receipt.json", dict(result=result))
        check(
            result["passed"] and len(result["rows"]) == len(self.names), "Lifetime criterion failed"
        )
        return output

    def adapt(self, past):
        output = self.root / "workcell"
        reference = output / "private"
        reference.mkdir(parents=True)
        save(reference / "spec.json", self.items)
        train = output / "train"
        cold = output / "cold"
        source = past / "cold1825"
        for name in self.names:
            transfer(source / name, train / name, ACCOUNT + REMEMBER)
        previous = ""
        current = train
        snapshot = tree(current)
        world = "reserved.py" if self.full else "factory.py"
        for step in STEPS:
            history = tree(reference)
            self.task("input_" + step, reference, CELL / world, current, previous, step)
            secrets = tree(reference)
            check(all(secrets[k] == h for k, h in history.items()), "Changed setup")
            check(snapshot == tree(current), "Unexpected write by supplier")
            if step == "cold":
                for name in self.names:
                    transfer(train / name, cold / name, ACCOUNT)
                current = cold
                check(len(tree(cold)) == 3 * len(self.names), "Unplanned transfer at interruption")
            for name in self.names:
                if step == "last":
                    transfer(source / name, cold / name, REMEMBER)
                transfer(reference / name, current / name, [step + "In.npz"])
            initial = tree(current)
            save(self.logs / (step + "-before.json"), initial)
            actor = "finish.py" if step == "last" else "native.py"
            self.task(
                "action_" + step,
                current,
                CELL / actor,
                YEARS,
                CELL,
                step,
                *self.names,
                installed=True,
            )
            snapshot = tree(current)
            check(
                all(
                    snapshot[k] == v
                    for k, v in initial.items()
                    if Path(k).name not in {"owner.db", "active.json"}
                ),
                "Prior issuance changed",
            )
            check(tree(reference) == secrets, "Private data changed")
            for name in self.names:
                head = read(current / name / "active.json")
                trace = read(current / name / (step + "Trace.json"))
                check(
                    head["owner"] == name
                    and head["head"] == trace["head"]
                    and (current / name / (step + "Out.npz")).is_file(),
                    "Invalid transition",
                )
            save(self.logs / (step + "-after.json"), snapshot)
            previous = step
        check(tree(train) == read(self.logs / "resume-after.json"), "Modified prefix")
        result = read(self.task("physics", output, REVIEW / "instrument.py", YEARS, source))
        save(output / "receipt.json", dict(result=result))
        return output

    def review(self, past, dock):
        output = self.root / "analysis"
        replay = output / "replays"
        self.task("alternatives", replay, CELL / "controls.py", YEARS, dock, installed=True)
        before = tree(replay)
        measures = read(
            self.task(
                "outcomes",
                output,
                REVIEW / "interventions.py",
                YEARS,
                dock,
                report=output / "checks.out",
            )
        )
        check(tree(replay) == before and len(before) == len(self.names), "Changed controls")
        completed = read(dock / "receipt.json")["result"]
        rows = completed["rows"]
        check(len(rows) == len(measures) == len(self.names), "Incomplete cohort")
        scenes = [s for r in rows for s in r["scenes"]]
        common = dict(
            kernels=len(seeds(self.full)),
            lives=len(rows),
            days=1825,
            events=len(rows) * 233632,
            questions=len(rows) * 96 * 9,
            actions=len(scenes),
            minimum=sum(s["index"] == s["ideal"] for s in scenes),
            changed=sum(k["code_changed"] for k in measures),
            worst_forecast=max(s["forecast"] for s in scenes),
            max_bytes=max(v["bytes"] for v in rows),
        )
        if self.full:
            summary = read(
                self.task(
                    "primary",
                    output,
                    CELL / "outcome.py",
                    past,
                    dock,
                    report=output / "primary.out",
                )
            )
            check_result = read(
                self.task(
                    "independent",
                    output,
                    REVIEW / "outcomes.py",
                    past,
                    dock,
                    report=output / "independent.out",
                )
            )
            check(summary["passed"] == check_result["passed"], "Inconsistent verdict")
            common.update(
                profile="full",
                passed=summary["passed"],
                episodes=summary["count"],
                perfect=summary["starts"],
            )
        else:
            common.update(profile="demo", development_checks=completed["passed"])
        check(inspect_bundle() == self.site, "Validation material changed")
        save(self.root / "RESULT.json", common)
        print(json.dumps(common, indent=2, allow_nan=False), flush=True)

    def run(self):
        model = self.train()
        lifetime = self.age(model)
        workcell = self.adapt(lifetime)
        self.review(lifetime, workcell)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["check", "demo", "full"])
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    packages = inspect_bundle()
    if args.profile == "check":
        check(args.output is None, "No output directory needed for this check")
        print("Verified the companion and installed IPOM 0.2.0")
        return
    check(args.output is not None, "Specify a new output directory")
    destination = args.output.resolve()
    check(
        not destination.exists() and not destination.is_relative_to(HERE),
        "Select a new directory outside the validation kit",
    )
    check(destination.parent.is_dir(), "Create the parent directory first")
    check(os.name != "nt" or destination.drive.upper() != "C:", "Choose a data drive")
    full = args.profile == "full"
    check(
        shutil.disk_usage(destination.parent).free > (40 if full else 3) * 2**30,
        "Reserve 40 GiB for full or 3 GiB for demo on the data drive",
    )
    destination.mkdir()
    Run(destination, full, packages).run()


if __name__ == "__main__":
    main()
