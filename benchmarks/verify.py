"""Compare finished IPOM 0.2.0 runs with a frozen reference on the tested platform.

Run from this directory after the experiment finishes.
    python -I -B verify.py lifetime PATH_TO_FULL_OUTPUT [--example]
    python -I -B verify.py comparison PATH_TO_FULL_OUTPUT
    python -I -B verify.py self-test

Exact checks require Python 3.13 and the standard library. Optional --example
uses NumPy 2.3.5 to explain the first two owners' choices from their saved arrays.
A match covers the listed records. Timing, UUIDs, SQLite layout and OS diagnostics
vary between executions. A mismatch can result from platform or library changes.
This exact check complements the independent numerical tests inside each program.
It does not authenticate the author, audit a machine or establish generalization.
"""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile, ZipFile

REFERENCE = {
    "lifetime": {
        "kernel_arrays": "dac10fef8b39fa90cba1a58fbcd9860c453f770de6f95832eed1655190e0cf33",
        "evidence": "28cccebe2b7ade45086be357ea69283152f49c5a641d06cbaf52c9a3e3993a5b",
        "ages_and_learning": "a2f5729b56f088eff9d70569b1afe0bfb1bf12938387cec5817ed03acda047e7",
        "actions": "d944a6d8ec36f8071eb3d6064c363e8f96416ebb86e79f4fea9df168709462f1",
        "replay_arrays": "a6d28dc656439beb3982c9ca1593696672f76cbd35b2417c1ce60bf44028d167",
        "alternatives": "227c14ccb9a5a9dbcac8f5a64df23723063574e84ddf9c8a44b0d782a3c94fff",
        "episode_scores": "63cb34fc100dbf6a8afd0b4fe1b9e07581b09656e6e41da1edc027a3f55fc799",
        "independent_check": "c71868f9d14703125253bec8f5fb4027f953621d56c97eee6c491b9d8ee2a838",
        "summary": "a5de4d2006fdd4768bfb94d24b726d048977ef0f50d65da34656dcd99ece2cf6",
    },
    "comparison": {
        "learned_files": "a86f196334ef21a5b2958e3c7def87c58d052f8e4690f5ac10d5ec6cbb78e489",
        "learning": "fc8b6da06f0239e3f14a19aa36954c6462fbd2da1654bd9f98dcdc1471f9d926",
        "positive_controls": "a5dcd10c987faf135fa9ec16d2254d879669f9bd102d9e780c6eb887b68042dc",
        "paired_scores": "c9277b09c69e7d61ad6fcfa849205fbcc22c56ec3edc75975b0b4f1af086d35c",
        "resource_counts": "65ba8223ab372e516cc8e401ef7b12da7f05030a6439a5fcf509711d5be2cdd1",
        "summary": "5f8bb48f552edcd2b284702df164a03aca9f62725f9d470584d5b6342e93e2a9",
    },
}


def require(test, why):
    if not test:
        raise ValueError(why)


def unique(pairs):
    record = dict(pairs)
    require(len(pairs) == len(record), "Repeated key")
    return record


def read(p):
    return json.loads(p.read_bytes(), object_pairs_hook=unique)


def digest(value):
    block = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(block.encode("utf-8")).hexdigest()


def fields(row, keys):
    return {k: row[k] for k in keys.split()}


def files(root, pattern, n, *, members=False):
    paths = sorted(p for p in root.glob(pattern) if p.is_file())
    require(len(paths) == n, f"Expected {n} files matching {pattern} in {root}")
    output = {}
    for path in paths:
        key = path.relative_to(root).as_posix()
        if members:
            with ZipFile(path) as bundle:
                output[key] = unique(
                    [(m.filename, sha256(bundle.read(m)).hexdigest()) for m in bundle.infolist()]
                )
        else:
            value = sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(2**20), b""):
                    value.update(block)
            output[key] = value.hexdigest()
    return digest(output)


def lifetime(school, history, work, analysis, result):
    source = read(history / "receipt.json")["result"]
    devices = read(work / "receipt.json")["result"]
    cohort = []
    acts = []
    for a, b in zip(source["rows"], devices["rows"], strict=True):
        require(a["name"] == b["name"], "Owner changed")
        require(
            0 < a["permanent"] <= 16777216 and 0 < b["bytes"] <= 16777216, "Owner budget exceeded"
        )
        require(0 < b["elapsed"] <= 180, "Time limit exceeded")
        item = fields(a, "name passed sessions tests updates peak similar")
        item["slices"] = [fields(t, "day probes positive complete") for t in a["slices"]]
        cohort.append(item)
        acts.append({k: v for k, v in b.items() if k not in ("elapsed", "bytes")})
    require(len(acts) == 128 and source["passed"] and devices["passed"], "Full cohort required")
    check = read(analysis / "checks.out")
    primary = read(analysis / "primary.out")
    verdict = read(analysis / "independent.out")
    choices = [q for row in acts for q in row["scenes"]]
    total = dict(
        kernels=32,
        lives=len(acts),
        days=1825,
        profile="full",
        events=len(acts) * 233632,
        questions=len(acts) * 864,
        actions=len(choices),
        minimum=sum(t["ideal"] == t["index"] for t in choices),
        changed=sum(t["code_changed"] for t in check),
        worst_forecast=max(t["forecast"] for t in choices),
        passed=primary["passed"],
        episodes=primary["count"],
        perfect=primary["starts"],
    )
    if result is not None:
        verified = read(result)
        require(
            verified.pop("max_bytes") == max(q["bytes"] for q in devices["rows"]),
            "Owner size mismatch",
        )
        require(verified == total, "Inconsistent lifetime summary")
    return {
        "kernel_arrays": files(school / "practice", "kernel*.npz", 32, members=True),
        "evidence": files(history / "passage", "*/evidence.bin", 128),
        "ages_and_learning": digest(cohort),
        "actions": digest(acts),
        "replay_arrays": files(analysis / "replays", "*.npz", 128, members=True),
        "alternatives": digest(check),
        "episode_scores": digest(primary),
        "independent_check": digest(verdict),
        "summary": digest(total),
    }


def comparison(fit, exam, analysis, total):
    train = read(fit / "recount.out")
    evals = read(exam / "recount.out")
    rows = []
    for row in train["rows"]:
        q = fields(row, "eligible group loss method nonzero params routes series")
        q["learning_curve"] = [
            {k: v for k, v in m.items() if k != "seconds"} for m in row["curves"]
        ]
        rows.append(q)
    counters = (
        "activated assignments calls raw_state examples fields items lesson_assignments "
        "mac_lesson mac_read mac_total method mode parameters phase per_query reference_error "
        "seed series taught per_observation used worlds"
    )
    require(read(analysis / "primary.json") == total["contrasts"], "Statistics changed")
    require(
        len(rows) == total["models"]
        and train["eligible"] == total["controls"]
        and evals["checked"] * 1024 == total["measurements"],
        "Wrong cohort",
    )
    return {
        "learned_files": files(fit / "finish", "*/next-*.pt", 384),
        "learning": digest(rows),
        "positive_controls": digest(train["controls"]),
        "paired_scores": digest(fields(evals, "checked names error panels")),
        "resource_counts": digest([fields(t, counters) for t in evals["budgets"]]),
        "summary": digest(total),
    }


def match(actual, expected):
    differences = [
        k
        for k in sorted(set(expected) | set(actual))
        if k not in expected or k not in actual or actual[k] != expected[k]
    ]
    require(not differences, "Exact check failed for " + ", ".join(differences))


def test():
    expected = {"first": digest({"a": 1, "b": 2}), "second": digest([3, 4])}
    match({"second": digest([3, 4]), "first": digest({"b": 2, "a": 1})}, expected)
    defects = [
        lambda: match({"first": expected["first"]}, expected),
        lambda: match(dict(expected, third=None), expected),
        lambda: match(dict(expected, second=digest([4, 3])), expected),
        lambda: match(dict(expected, first=digest({"a": 1, "b": 3})), expected),
        lambda: unique([("a", 1), ("a", 1)]),
        lambda: digest(float("nan")),
    ]
    for defect in defects:
        try:
            defect()
        except ValueError:
            continue
        raise RuntimeError("Damaged result accepted")
    print("6 negative checks passed")


def example(ages, work, analysis):
    """Read the first preassigned pair. No model import or writes."""
    import numpy as np

    controls = read(analysis / "checks.out")
    owners = {}
    shared = {}
    for person, row in enumerate(controls[:2]):
        name = f"owner000{person}"
        require(row["name"] == name, "Unexpected owner")
        path = ages / "passage" / name
        bench = work / "train" / name
        episodes = {}
        for day in (180, 1825):
            cues = np.load(ages / "public" / name / f"questions{day}.npy", allow_pickle=False)
            with np.load(path / f"restart{day}.npz", allow_pickle=False) as q:
                record = q["both"]
                require(np.array_equal(record, q["cold"]) and not q["hot"].any(), "Access paths")
            require(np.array_equal(cues, shared.setdefault(day, cues)), "Different questions")
            with (path / "evidence.bin").open("rb") as log:
                for i in (0, 32):
                    address = int(record[i, 0])
                    require(0 < address <= 32 + 128 * day, "Missing or future event")
                    log.seek(36 * (address - 1))
                    event = np.frombuffer(log.read(36), dtype="<i4")
                    require(np.array_equal(record[i, 1:], event[4:8]), "Different event")
            with np.load(path / f"transfer{day}.npz", allow_pickle=False) as t:
                require(np.array_equal(t["permitted"], record[:, 0] != 0), "Access")
                require(not t["act"][~t["permitted"]].any(), "Unauthorized action")
            episodes[str(day)] = dict(
                cue=cues[0].tolist(),
                original=record[0].tolist(),
                latest_cue=cues[32].tolist(),
                latest=record[32].tolist(),
                cancel_or_renew=record[40].tolist(),
                after_revocation=record[44].tolist(),
            )
        with np.load(bench / "openIn.npz", allow_pickle=False) as source:
            mark = source["mark"].reshape(2)
        with np.load(bench / "openOut.npz", allow_pickle=False) as state:
            require(np.array_equal(state["rights"], record), "Lost a response")
            delta = state["trim"].reshape(2)
            goal = state["goal"].reshape(2)
        side, reason = map(int, record[0, 2:4])
        expected = [0.2 * (2 * (side % 2) - 1), 0.055 * (reason - 4.5)]
        require(np.array_equal(expected, delta) and np.array_equal(mark + delta, goal), "Aim")
        with np.load(bench / "resumeIn.npz", allow_pickle=False) as task:
            menu = task["sceneBMenu"]
        with np.load(bench / "resumeOut.npz", allow_pickle=False) as output:
            choices = output["interruptCandidates"]
            costs = ((choices[:, -1] - goal) ** 2).mean(axis=1)
            pick = int(output["interruptChoice"].item())
            require(np.array_equal(output["interruptGoal"].reshape(2), goal), "Goal changed")
            require(np.allclose(costs, output["interruptLoss"], atol=1e-12, rtol=0), "Cost")
            require(np.array_equal(menu[pick], output["interruptSelected"].reshape(4)), "Choice")
        for field, value in (("mark", mark), ("menu", menu), ("paths", choices)):
            require(np.array_equal(value, shared.setdefault(field, value)), "Different " + field)
        scene = row["scenes"][2]
        require(
            scene["key"] == "interrupt"
            and int(costs.argmin()) == pick == scene["methods"]["real"]["index"],
            "Decision",
        )
        effects = {
            k: dict(index=scene["methods"][k]["index"], cost=scene["methods"][k]["cost"])
            for k in ("real", "other", "dropE", "reason")
        }
        owners[name] = dict(
            records=episodes,
            shift=delta.tolist(),
            goal=goal.tolist(),
            predictions=costs.tolist(),
            interventions=effects,
        )
    require(len(owners) == 2, "Incomplete example")
    return dict(mark=shared["mark"].tolist(), scene="interrupt", index_base=0, owners=owners)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("lifetime", "comparison", "self-test"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--example", action="store_true", help="Trace the first lifetime pair")
    args = parser.parse_args()
    if args.example and args.mode != "lifetime":
        parser.error("--example requires lifetime")
    if args.mode == "self-test":
        test()
        return
    if args.output is None:
        parser.error("Provide the completed full output directory")
    root = args.output
    if args.mode == "lifetime":
        current = lifetime(
            root / "learning",
            root / "lifetimes",
            root / "workcell",
            root / "analysis",
            root / "RESULT.json",
        )
    else:
        current = comparison(
            root / "training", root / "evaluation", root / "statistics", read(root / "RESULT.json")
        )
    match(current, REFERENCE[args.mode])
    result = {"matches": sorted(current), "profile": args.mode, "version": "0.2.0"}
    if args.example:
        result["example"] = example(root / "lifetimes", root / "workcell", root / "analysis")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, BadZipFile, TypeError, IndexError, ImportError) as error:
        sys.exit(str(error))
