"""Train local optics, change one instrument and resume a pending exposure."""

import argparse
import json
from pathlib import Path

import observing
import regions
import response
import torch

import ipom

OWNER = "observatory"
JOB = "exposure"


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def learn(unit, model, bench, names, prefix):
    request = observing.request(unit, model, prefix, bench.menu(names), names)
    exercises = bench.sample(2, 5) * 0.7
    observing.acquire(unit, prefix, bench.readings(request), names, exercises)
    return observing.activate(unit, model, prefix, bench.terminal(exercises))


def compare(packet, bench, centre):
    observed = bench.execute(observing.instructions(packet), centre)
    return float((observed - packet[:, 3:5]).abs().max())


def start(home):
    import rig

    home.mkdir()
    model = response.Instrument(8103)
    response.train(model, rig.training(1420001, response.STEPS, response.BATCH))
    bench = rig.Rig()
    probes = {name: bench.sample(4, 3) * 0.7 for name in regions.DRIVES}
    scene, centre = bench.exposure()
    following, initial = bench.exposure()
    with torch.no_grad(), observing.journal(home, OWNER, new=True) as book:
        unit = observing.install(book, model, bench.batch)
        first = learn(unit, model, bench, ("code", "sensor", *regions.DRIVES), "alpha")
        a = observing.take(unit, "before", scene)
        original = unit.check_drives(probes)
        error = compare(a["packet"], bench, centre)

        bench.theta["red"] = bench.law()
        readings = bench.readings({k: {"points": p} for k, p in probes.items()})
        errors, affected = observing.inspect_change(original, readings)
        plan = observing.retire(unit, model, affected)
        second = learn(unit, model, bench, affected, "beta")
        b = observing.take(unit, "after", scene)
        current = unit.check_drives(probes)

        unit.aim("guide", following["mark"])
        frame = tuple(following[k] for k in ("sensor", "spot", "sky", "nudge"))
        unit.begin(JOB, "first", following["options"], exposure=frame)
        record = observing.receipt(unit)
        save(home / "pending.json", record)
        # These fields belong to the simulator. The continuation never reads them.
        save(
            home / "fixture.json",
            {
                "centre": initial.tolist(),
                "theta": {k: v.tolist() for k, v in bench.theta.items()},
                "wiring": bench.wiring.tolist(),
                "pedestal": bench.pedestal.tolist(),
            },
        )
        return {
            "image": unit.digest,
            "generation": unit.stamp.generation,
            "order": first["order"],
            "relearned": second["order"],
            "error_before": error,
            "error_after": compare(b["packet"], bench, centre),
            "monitor_rmse": errors,
            "reset": sorted(plan["discard"]),
            "blue_unchanged": torch.equal(current["blue"], original["blue"]),
            "changed_choices": int((a["index"] != b["index"]).sum()),
            "remaining": record["remaining"],
        }


def finish(home):
    """Resume using the journal and receipt alone."""
    with torch.no_grad(), observing.journal(home, OWNER) as book:
        unit = observing.resume(book, load(home / "pending.json"))
        result, provenance = unit.finish(JOB, "first")
        if provenance.origin != "inferred" or provenance.branch is not None:
            raise ipom.Conflict("cannot emit hypothetical commands")
        commands = observing.instructions(result["packet"])
        save(
            home / "release.json",
            {
                "commands": commands,
                "expected": result["packet"][:, 3:5].tolist(),
                "receipt": observing.receipt(unit),
            },
        )
        return {
            "generation": unit.stamp.generation,
            "first_lane": commands[0],
            "remaining": 0,
            "lanes": len(commands),
        }


def check(home):
    """Run the released commands in the independent simulator."""
    import rig

    release = load(home / "release.json")
    with torch.no_grad(), observing.journal(home, OWNER) as book:
        unit = observing.resume(book, release["receipt"])
        ack = book.lookup(JOB + "-result")
        if ack is None or ack.stamp != unit.stamp:
            raise ipom.Conflict("release is no longer current")
        if ack.response is not None:
            raise ipom.Conflict("inspection must never reissue the command")
        with unit.inspection() as draft:
            packet = draft.read("firstpacket")
        if (
            observing.instructions(packet) != release["commands"]
            or packet[:, 3:5].tolist() != release["expected"]
        ):
            raise ipom.Conflict("release does not match the journal")
    fixture = load(home / "fixture.json")
    bench = rig.Rig()
    bench.theta = {k: torch.tensor(v, dtype=rig.D) for k, v in fixture["theta"].items()}
    bench.wiring = torch.tensor(fixture["wiring"], dtype=rig.D)
    bench.pedestal = torch.tensor(fixture["pedestal"], dtype=rig.D)
    initial = torch.tensor(fixture["centre"], dtype=rig.D)
    observed = bench.execute(release["commands"], initial)
    return {
        "generation": unit.stamp.generation,
        "max_coordinate_error": float((observed - packet[:, 3:5]).abs().max()),
        "first_lane_prediction": release["expected"][0],
        "first_lane_observation": observed[0].tolist(),
    }


def show(home):
    path = home / "release.json"
    pin = load(path)["receipt"] if path.exists() else load(home / "pending.json")
    with torch.no_grad(), observing.journal(home, OWNER) as book:
        unit = observing.resume(book, pin)
        with unit.inspection() as draft:
            program = draft.program("science").program
            return {
                "image": unit.digest,
                "generation": unit.stamp.generation,
                "remaining": pin["remaining"],
                "order": list(program.steps),
                "addresses": len(draft.addresses()),
            }


if __name__ == "__main__":
    commands = {"start": start, "finish": finish, "check": check, "show": show}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=commands)
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(commands[args.action](args.home), indent=2))
