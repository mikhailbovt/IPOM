"""Migrate a tracker with two known observations to three additional event slots."""

from pathlib import Path

import regions as rg
import station
import torch

import ipom

STEPS = ("stepA", "stepB", "stepC")


def image(original):
    spec = original.manifest
    if spec.name != "optics" or set(STEPS) & spec.ports.keys():
        raise ValueError("expected an unmodified optics tracker")
    ports = dict(spec.ports)
    for address in STEPS:
        ports[address] = ipom.Access(address, rg.POS, readers=("tracking",), observed=True)
    return ipom.SystemImage.create(
        spec.name,
        spec.revision + "-steps",
        original.packages(),
        ports,
        policy=spec.policy,
    )


def restore_tracking(view):
    """The current mark and displacement must suffice. No latent state is copied."""
    for address in ("mark", "nudge"):
        view.run(ipom.Call("tracking", {"step": address}, {"goal": "target"}))
    return view.read("target")


def upgrade(unit, current, key):
    """Use only at a boundary where 'mark' and 'nudge' are the two current causes."""
    if unit.digest != current.digest:
        raise ipom.Conflict("the current release is required")
    with unit.inspection() as d:
        previous = d.read("target")
        causes = {address for address, _ in d.explain("target").ancestors}
        if causes != {"mark", "nudge"} or not torch.equal(
            previous, d.read("mark") + d.read("nudge")
        ):
            raise ipom.Conflict("insufficient observations for an exact replay")
    target = image(current)
    change = unit.book.stage(unit.stamp, target, unit.drivers, replaces=current.digest)
    if change.change.changed != ("tracking",) or change.change.reset != ("tracking",):
        raise ipom.Conflict("unexpected migration scope")
    suite = ipom.encode([Path(__file__).read_bytes(), rg.material()])
    checks = change.check(suite, lambda w: {"exact": torch.equal(restore_tracking(w), previous)})
    if not all(checks.values()):
        raise ipom.Conflict("failed to reconstruct the original target")
    unit.stamp = change.publish(key).stamp
    unit.digest = target.digest
    replay(unit, previous, key + "-replay")
    return target


def replay(unit, expected, key):
    """If interrupted after publication, complete this step from the reviewed release."""
    draft = unit.draft()
    if draft.clocks()["tracking"] or "target" in draft.addresses():
        raise ipom.Conflict("replay requires a freshly reset tracker")
    if not torch.equal(restore_tracking(draft), expected):
        raise ipom.Conflict("unexpected reconstruction")
    unit.stamp = draft.commit(key).stamp


def record(draft, address, value, source):
    if address not in STEPS or address in draft.addresses():
        raise ipom.Conflict("expected a new movement event")
    draft.observe(address, value, source=source)
    draft.run(ipom.Call("tracking", {"step": address}, {"goal": "target"}))


def expose(unit, key, frame, address):
    """Run a third additive step on a fresh observation and execute the program."""
    draft = unit.draft()
    station.expose(draft, frame["sensor"], frame["spot"], frame["sky"], key)
    record(draft, address, frame["nudge"], key + "-motion")
    station.menu(draft, "first", frame["options"], key)
    station.route(draft, "first", "origin", guided=unit.guided)
    _, selected, path = rg.stages("first")
    draft.begin_program("science", "origin", selected, path)
    draft.advance_program()
    target = draft.read("target")
    unit.stamp = draft.commit(key + "-start").stamp
    finished, _ = unit.finish(key, "first")
    return target, finished["packet"]
