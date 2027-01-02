"""A local fixture. All operations and authorizations are simulated by its owner."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import bench
import plant
import torch
import training
from controller import Controller

import ipom

N = 24
SEED = 41003
ORDERS = ((1, 0, 0), (0, 1, 1))


def learn(c, phase):
    tag = "ab"[phase]
    samples = {"north": bench.samples(SEED + 2 * phase, N)}
    lots = corrections = None
    if phase == 0:
        samples["south"] = bench.samples(SEED + 1, N)
        lots = torch.arange(N, dtype=torch.float64)[:, None]
        corrections = (
            torch.rand(N, 2, dtype=torch.float64, generator=bench.random_stream(191)) - 0.5
        )
    c.ask_stations(tag, {k: v[0] for k, v in samples.items()}, lots=lots)
    c.fit_stations(tag, {k: v[1] for k, v in samples.items()}, corrections=corrections)
    if phase == 0:
        c.open_meter(lots.flip(0), samples["south"][2][:, 0])
    pairs, labels = bench.material(SEED, N, ORDERS[phase], phase)
    c.ask_order(tag, pairs)
    fitted = c.fit_order(tag, labels)
    return {"order": list(fitted.program.steps), "margin": fitted.margin}


def build(home):
    home.mkdir(exist_ok=False)
    model = training.Representation(9271)
    curve = training.train(model, bench.lessons(7121, training.STEPS, training.BATCH))
    image = plant.application(model.k, dict(model.link.weights.items()), training.PENALTY)
    image.write(home / "system")
    with life(home, create=True) as book:
        c = Controller(book, book.head(), image.digest, N)
        c.deploy(image)
        with torch.no_grad():
            report = learn(c, 0)
        pin(home, c, 0, 0, None)
    return dict(report, image=image.digest, support_steps=len(curve), last_training_loss=curve[-1])


def life(home, create=False):
    return ipom.Life(
        home / "line.db",
        owner="operator",
        application="line",
        create=create,
        storage=ipom.RowDeltaJournal,
        prepared=True,
    )


def pin(home, c, phase, number, pending):
    """Separate immutable receipts for a trusted, single-owner demonstration."""
    if c.book.verify() != c.stamp:
        raise ipom.Conflict("unverified local position")
    receipt = dict(
        image=c.digest, stamp=asdict(c.stamp), phase=phase, order=number, pending=pending
    )
    with (home / f"{c.stamp.generation:08d}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)


def inspect(c):
    d = c.draft()
    try:
        plan = d.program("path").program
        return dict(
            image=c.digest,
            generation=c.stamp.generation,
            order=list(plan.steps),
            clocks=d.clocks(),
            active=d.versions(),
            addresses=d.addresses(),
            meter_first_lane=d.read("total")[0].tolist(),
            remaining=d.execution.remaining if d.execution else 0,
        )
    finally:
        d.cancel()


def diagnose(c, approve):
    x, y = bench.probes(SEED, N, 1)
    forecasts = c.forecast_stations(x)
    errors, plan = c.inspect_shift(forecasts, y)
    result = dict(errors=errors, proposed=asdict(plan) if plan else None)
    if approve:
        if plan is None or plan.requested != ("north",) or plan.discard != ("north", "path"):
            raise ipom.Conflict("unexpected corrections")
        before = inspect(c)
        c.approve_shift(plan, "replacement fixture")
        result.update(learn(c, 1))
        after = inspect(c)
        for name in ("meter", "south", "offset"):
            if before["active"][name] != after["active"][name]:
                raise RuntimeError("unexpected change to a neighbor")
        if before["meter_first_lane"] != after["meter_first_lane"]:
            raise RuntimeError("independent count changed")
    return result


@torch.no_grad()
def run(home, action):
    if action == "start":
        with torch.enable_grad():
            return build(home)
    receipts = sorted(home.glob("[0-9]" * 8 + ".json"))
    if not receipts:
        raise ipom.Conflict("start a new directory first")
    status = json.loads(receipts[-1].read_text(encoding="utf-8"))
    phase, order, pending = status["phase"], status["order"], status["pending"]
    with life(home) as book:
        stamp = ipom.Stamp(**status["stamp"])
        if book.verify() != stamp:
            raise ipom.Conflict("head does not match your last accepted receipt")
        c = Controller(book, stamp, status["image"], N)
        if action == "show":
            return inspect(c)
        if action == "finish":
            if pending is None:
                raise ipom.Conflict("no job in progress")
            result, origin = c.finish(pending)
            pin(home, c, phase, order, None)
            return dict(
                job=pending,
                prediction_first_lane=result[0].tolist(),
                producer=origin.producer,
                proof_sources=sorted(origin.sources),
                active_operators=sorted(origin.mechanisms),
            )
        if pending is not None:
            raise ipom.Conflict("finish the current job before starting a new one")
        if action == "route":
            tag = f"order{order}"
            x, goal, options = bench.order_request(SEED + 700 + order, N)
            choice = c.propose(tag, x, goal, options)
            c.begin(tag, x, choice.controls)
            pin(home, c, phase, order + 1, tag)
            return dict(
                job=tag,
                first_lane_scores=choice.scores[:, 0].tolist(),
                first_lane_index=choice.index[0].item(),
                remaining=2,
            )
        if action not in ("inspect", "change") or phase != 0:
            raise ipom.Conflict("this example has a single equipment change")
        result = diagnose(c, action == "change")
        if action == "change":
            pin(home, c, 1, order, None)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "show", "route", "finish", "inspect", "change"))
    parser.add_argument("home", type=Path, help="local directory for one simulated owner")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        report = run(args.home, args.action)
    except (FileExistsError, ipom.Conflict, ipom.Corrupt) as error:
        parser.exit(2, f"Stopped: {error}\n")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
