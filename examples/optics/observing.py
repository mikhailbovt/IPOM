"""A public protocol. Predictions and feedback are separate calls."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import regions as rg
import response
import station
import torch

import ipom


def journal(home, owner, *, new=False):
    return ipom.Life(
        Path(home) / "observations.db",
        owner=owner,
        application="optics",
        create=new,
        prepared=True,
        storage=ipom.RowDeltaJournal,
    )


def install(book, model, batch, trace=None):
    unit = station.Station(book, book.head(), None, batch, trace=trace)
    unit.install(image(model, guided=False), "deploy", guided=False)
    return unit


def image(model, *, guided, extended=False):
    return rg.application(
        model.kernel, dict(model.link.weights.items()), guided=guided, extended=extended
    )


def receipt(unit):
    if unit.stamp != unit.book.verify():
        raise ipom.Conflict("not at a verified head")
    with unit.inspection() as window:
        pending = window.execution
        return dict(
            batch=unit.batch,
            image=unit.digest,
            guided=unit.guided,
            stamp=asdict(unit.stamp),
            identities=window.versions(),
            clocks=window.clocks(),
            addresses=list(window.addresses()),
            remaining=0 if pending is None else pending.remaining,
        )


def resume(book, record, trace=None):
    unit = station.Station(
        book,
        ipom.Stamp(**record["stamp"]),
        record["image"],
        record["batch"],
        guided=record["guided"],
        trace=trace,
    )
    if receipt(unit) != record:
        raise ipom.Conflict("stale or incompatible receipt")
    return unit


def exercises(model, pool, practice):
    """Select eight distinct exercises and exhibit two opposed hypotheses for the first."""
    features = model(pool)
    pair = model(practice)
    contrasts = pair[:, :, 0] - pair[:, :, 1]
    plan = response.prior(features).plan_probes(features, contrasts, count=8, cover_above=25.0)
    rows = torch.arange(len(pool))
    points = pool[rows[:, None], plan.indices]
    axis = features[rows, plan.indices[:, 0]]
    direction = torch.nn.functional.normalize(axis, dim=-1)
    # Two local maps of opposite sign. Scale is illustrative, no hidden label is consulted.
    offset = 0.1 * ((features * direction[:, None]).sum(2, keepdim=True))
    offset = torch.cat((offset, -offset), dim=2)
    return dict(
        points=points,
        index=plan.indices,
        risks=plan.risks,
        possible=torch.stack([pool[..., :2] + offset, pool[..., :2] - offset], dim=2),
    )


def request(unit, model, prefix, data, regions):
    """Record a prediction for every requested observation before any reading arrives."""
    result = {}
    for name in regions:
        if name in ("sensor", "code"):
            result[name] = {"points": data[name]}
        else:
            result[name] = exercises(model, data[name + "Pool"], data[name + "Practice"])
        group = result[name]
        group["prediction"] = unit.ask(name, prefix + name, group["points"])
    return result


def acquire(unit, prefix, readings, regions, experiments):
    evidence = {}
    for name in regions:
        decision = unit.learn(name, prefix + name, readings[name])
        if decision.region != name or decision.before == decision.after:
            raise ipom.Conflict("missing update by requested owner")
        evidence[name] = list(decision.observations)
    initial = unit.ask("science", prefix + "terminal", experiments)
    return {"prediction": initial, "evidence": evidence}


def activate(unit, model, prefix, terminal):
    unit.learn("science", prefix + "terminal", terminal)
    with unit.inspection() as v:
        choice = v.program("science")
    unit.install(image(model, guided=True), prefix + "-activate", guided=True)
    return {
        "order": list(choice.program.steps),
        "losses": list(choice.losses),
        "margin": choice.margin,
        "support": list(choice.program.support),
    }


def inspect_change(forecasts, readings):
    if set(forecasts) != set(rg.DRIVES) or forecasts.keys() != readings.keys():
        raise ValueError("missing monitoring data")
    errors = {}
    for name in rg.DRIVES:
        measured, expected = readings[name], forecasts[name]
        if measured.shape != expected.shape or not torch.isfinite(measured).all():
            raise ValueError("invalid monitoring measurement")
        errors[name] = float((measured - expected).square().mean().sqrt())
    return errors, tuple(k for k in rg.DRIVES if errors[k] > 0.008)


def retire(unit, model, affected):
    if len(affected) != 1:
        raise ipom.Conflict("this repair protocol needs exactly one failed instrument")
    unit.install(image(model, guided=False), "pause-planner", guided=False)
    plan = unit.reset(affected, "equipment-change", expected={*affected, "science"})
    return asdict(plan)


def take(unit, key, data):
    """One whole exposure including the first half of the tracking signal."""
    unit.aim(key + "aim", data["mark"])
    sample = tuple(data[k] for k in ("sensor", "spot", "sky", "nudge"))
    start = unit.begin(key, "first", data["options"], exposure=sample)
    end, provenance = unit.finish(key, "first")
    return combine(start, end, provenance)


def combine(start, end, provenance):
    if provenance.origin != "inferred" or provenance.branch is not None:
        raise ipom.Conflict("a hypothetical frame cannot be sent to the instrument")
    return {
        **start,
        **end,
        "sources": sorted(provenance.sources),
        "ancestors": sorted({name for name, _ in provenance.ancestors}),
        "mechanisms": dict(provenance.mechanisms),
        "owner": provenance.owner,
    }


def instructions(packet):
    """Translate the three emitted register values to the documented bench language."""
    if packet.ndim != 2 or packet.size(1) != rg.PAYLOAD.width or not torch.isfinite(packet).all():
        raise ValueError("wrong payload")
    return [
        [f"LOAD {j} {z:.17g}" for j, z in enumerate(row)] + ["FIRE"]
        for row in packet[:, :3].tolist()
    ]
