"""Add or retire an instrument without changing any existing region's grants."""

from pathlib import Path

import regions as rg
import station
import torch

import ipom

GREEN = ipom.Call("green", {"value": "table", "action": "power"}, {"value": "spotcheck"})


def image(base, *, active):
    """Retirement keeps incoming observations. They have no regional readers afterwards."""
    spec = base.manifest
    if (
        spec.name != "optics"
        or "green" in spec.components
        or {"table", "power", "spotcheck"} & spec.ports.keys()
    ):
        raise ValueError("supply the original optics image")
    packages = list(base.packages())
    readers = ("green",) if active else ()
    ports = dict(spec.ports)
    ports["table"] = ipom.Access("testbench", rg.POS, readers=readers, observed=True)
    ports["power"] = ipom.Access("source", rg.SIGNAL, readers=readers, observed=True)
    if active:
        region = ipom.Region(
            "green", "1", {"value": rg.POS, "action": rg.SIGNAL}, {"value": rg.POS}
        )
        packages.append(rg.drivers()[0].package(region, None, assets=("encoding",)))
        ports["spotcheck"] = ipom.Access("spotcheck", rg.POS, writers=readers)
    return ipom.SystemImage.create(
        spec.name,
        spec.revision + ("-added" if active else "-retired"),
        packages,
        ports,
        policy=spec.policy,
    )


def apply(view, points, tag):
    view.observe("table", points[:, :2], source=tag + "-table")
    view.observe("power", points[:, 2:], source=tag + "-power")
    view.run(GREEN)
    return view.read("spotcheck")


def validate(candidate, batch):
    """Check the isolated port and existing readouts on a copy of the current state."""

    def rest(view):
        points = torch.zeros((batch, 3), dtype=rg.D)
        tag = "validate-" + str(view.revision)
        expected = points[:, :2]
        view.observe("bench", expected, source=tag + "-old")
        view.observe("u", points[:, 2:], source=tag + "-signal")
        checks = {}
        for name in rg.DRIVES:
            view.run(station.drive(name))
            checks[name] = torch.equal(view.read("measurement"), expected)
        if "green" in view.versions():
            checks["green"] = torch.equal(apply(view, points, tag), expected)
        return checks

    suite = ipom.encode(
        [Path(__file__).read_bytes(), rg.material(), Path(station.__file__).read_bytes()]
    )
    if not all(candidate.check(suite, rest).values()):
        raise ipom.Conflict("failed the rest test")


def stage(unit, replacement, *, retire=False):
    """Return an assessed candidate. A concurrent publication requires a new assessment."""
    candidate = unit.book.stage(
        unit.stamp,
        replacement,
        unit.drivers,
        replaces=unit.digest,
        discard=("green",) if retire else (),
    )
    validate(candidate, unit.batch)
    return candidate


def predict(unit, points, tag):
    """Issue an ordered set of eight requests before looking at labels."""
    if points.shape != (unit.batch, 8, 3):
        raise ValueError("use eight readings per lane")
    values = []
    for j, point in enumerate(points.unbind(1)):
        draft = unit.draft()
        key = f"{tag}-{j}"
        value = apply(draft, point, key)
        ack = draft.commit(key, release="spotcheck", feedback_delay=7 - j)
        unit.stamp = ack.stamp
        if ack.response is None or not torch.equal(ipom.decode(ack.response)["value"], value):
            raise ipom.Conflict("expected one new prediction")
        values.append(value)
    return torch.stack(values, dim=1)


def calibrate(unit, readings, tag):
    if readings.shape != (unit.batch, 8, 2):
        raise ValueError("use eight outcomes per lane")
    d = unit.draft()
    for j in reversed(range(8)):
        key = f"{tag}-{j}"
        original = unit.book.lookup(key)
        if original is None:
            raise ipom.Conflict("no matching prediction")
        d.feedback(original.stamp, readings[:, j], source=key + "-outcome")
    unit.stamp = d.commit(tag + "-feedback").stamp
    candidate = unit.book.acquire(
        unit.stamp,
        image=unit.digest,
        drivers=unit.drivers,
        region="green",
        learner=rg.learner("green"),
    )
    validate(candidate, unit.batch)
    unit.stamp = candidate.publish(tag + "-fit").stamp
    return unit.book.learning_decision(unit.stamp, image=unit.digest)
