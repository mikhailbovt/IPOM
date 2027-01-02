"""Acquisition, rehearsal and authorized program execution on a persistent IPOM Life."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import regions as rg
import torch

import ipom

PROBE = ("probeX", "probeY", "probeZ")
READ = ipom.Call("sensor", {"key": "key"}, {"bias": "offset"})
LOCATE = ipom.Call("locator", {"spot": "spot", "bias": "offset"}, {"value": "origin"})
SCIENCE = ipom.Call(
    "science", {"value": "bench", **{k: k for k in rg.ROLES}}, {"forecast": "guess"}
)
API = ipom.Call("code", {r: r for r in rg.ROLES}, {"wire": "firstwire"})


def drive(name):
    return ipom.Call(name, {"value": "bench", "action": "u"}, {"value": "measurement"})


def guide(view, address, value, prefix):
    view.observe(address, value, source=prefix + address)
    view.run(ipom.Call("tracking", {"step": address}, {"goal": "target"}))


def observe_controls(view, actions, prefix):
    for r, value in zip(rg.ROLES, actions.split(1, dim=-1), strict=True):
        view.observe(r, value, source=prefix + r)


def expose(view, key, spot, sky, prefix):
    for name, value in (("key", key), ("spot", spot), ("sky", sky)):
        view.observe(name, value, source=prefix + name)
    view.run(READ)
    view.run(LOCATE)


def menu(view, tag, options, prefix):
    rows, _, _ = rg.stages(tag)
    for names, option in zip(rows, options.unbind(1), strict=True):
        for name, value in zip(names, option.split(1, dim=1), strict=True):
            view.observe(name, value, source=prefix + name)


def route(view, tag, start, *, guided, limit=18):
    rows, chosen, _ = rg.stages(tag)
    if guided:
        return ipom.choose_program(
            view, "planner", start, "target", rows, PROBE, chosen, limit=limit
        )
    reads = dict(initial=start, target="target")
    names = [name for group in rows for name in group]
    reads.update({f"action{i}": name for i, name in enumerate(names)})
    view.run(ipom.Call("planner", reads, {f"selected{i}": name for i, name in enumerate(chosen)}))
    return None


def write_result(view, tag):
    _, chosen, path = rg.stages(tag)
    code = ipom.Call("code", dict(zip(rg.ROLES, chosen, strict=True)), {"wire": tag + "wire"})
    visual = ipom.Call(
        "visual", {"value": path[-1], "bias": "offset", "sky": "sky"}, {"image": tag + "screen"}
    )
    # Both read the same version of W. Neither can inspect the other's private state.
    view.run(code, visual)
    view.run(
        ipom.Call(
            "dispatch",
            {"value": path[-1], "wire": tag + "wire", "image": tag + "screen"},
            {"packet": tag + "packet"},
        )
    )
    return view.read(tag + "packet")


def trial(view, batch, guided):
    """Exercise candidate handlers on a disposable frame before publication."""
    p = f"dry-{view.revision}-"
    x = torch.zeros((batch, 2), dtype=rg.D)
    u = torch.zeros((batch, 3), dtype=rg.D)
    key = torch.arange(batch, dtype=rg.D)[:, None]
    view.observe("bench", x, source=p + "bench")
    observe_controls(view, u, p)
    for name in (*rg.DRIVES, "green"):
        if name in view.versions():
            view.run(drive(name))
            if not torch.equal(view.read("measurement"), x):
                return {"rest": False}
    expose(view, key, rg.render(x), x.new_zeros((batch, rg.PIXELS)), p)
    guide(view, "mark", x, p)
    tag = rg.SEGMENTS[0]
    menu(view, tag, u[:, None].expand(-1, rg.CHOICES, -1), p)
    route(view, tag, "origin", guided=guided)
    _, chosen, path = rg.stages(tag)
    try:
        view.program("science")
    except ipom.Conflict:
        view.run(SCIENCE)
        for name in path:
            view.run(ipom.Call("red", {"value": "origin", "action": chosen[0]}, {"value": name}))
    else:
        view.begin_program("science", "origin", chosen, path)
        while view.execution is not None:
            view.advance_program()
    packet = write_result(view, tag)
    return {
        "forecast": bool(torch.isfinite(packet).all()),
        "passive": torch.equal(view.read(path[-1]), view.read("origin")),
    }


class Station:
    """A local single-writer example. Keep the trusted stamp and digest outside the journal."""

    def __init__(self, book, stamp, digest, batch, *, guided=False, trace=None):
        if not 8 <= batch <= 64:
            raise ValueError("calibration requires between 8 and 64 lanes")
        self.book, self.stamp, self.digest = book, stamp, digest
        self.batch, self.guided = batch, guided
        self.drivers = rg.drivers(trace)

    def draft(self):
        return self.book.edit(self.stamp, image=self.digest, drivers=self.drivers)

    @contextmanager
    def inspection(self):
        d = self.draft()
        try:
            yield d
        finally:
            d.cancel()

    def approve(self, candidate, key, guided):
        suite = ipom.encode([rg.material(), Path(__file__).read_bytes()])
        checks = candidate.check(suite, lambda v: trial(v, self.batch, guided))
        if not all(checks.values()):
            raise ipom.Conflict("candidate check failed")
        self.stamp = candidate.publish(key).stamp

    def install(self, image, key, *, guided):
        old = self.digest
        candidate = self.book.stage(self.stamp, image, self.drivers, replaces=old, batch=self.batch)
        self.approve(candidate, key, guided)
        self.digest = image.digest
        self.guided = guided
        return candidate.change

    def issue(self, name, tag, points, delay):
        d = self.draft()
        if name == "code":
            observe_controls(d, points, tag)
            call, slot = API, "firstwire"
        elif name == "sensor":
            d.observe("key", points, source=tag + "keys")
            call, slot = READ, "offset"
        elif name == "science":
            d.observe("bench", points[:, :2], source=tag + "position")
            observe_controls(d, points[:, 2:], tag)
            call, slot = SCIENCE, "guess"
        else:
            d.observe("bench", points[:, :2], source=tag + "position")
            d.observe("u", points[:, 2:], source=tag + "effort")
            call, slot = drive(name), "measurement"
        d.run(call)
        ack = d.commit(tag, release=slot, feedback_delay=delay)
        self.stamp = ack.stamp
        if ack.response is None:
            raise ipom.Conflict("no fresh prediction")
        return ipom.decode(ack.response)["value"]

    def ask(self, name, prefix, probes):
        size = probes.size(1)
        return torch.stack(
            [
                self.issue(name, f"{prefix}-{i}", x, size - i - 1)
                for i, x in enumerate(probes.unbind(1))
            ],
            dim=1,
        )

    def learn(self, name, prefix, answers):
        d = self.draft()
        # Deliver the last answer first. Only the original issuance order is meaningful.
        for i in reversed(range(answers.size(1))):
            tag = f"{prefix}-{i}"
            issued = self.book.lookup(tag)
            if issued is None:
                raise ipom.Conflict("orphan answer")
            d.feedback(issued.stamp, answers[:, i], source="observed-" + tag)
        self.stamp = d.commit(prefix + "-receipt").stamp
        attempt = self.book.acquire(
            self.stamp,
            image=self.digest,
            drivers=self.drivers,
            region=name,
            learner=rg.learner(name),
        )
        self.approve(attempt, prefix + "-learn", self.guided)
        return self.book.learning_decision(self.stamp, image=self.digest)

    def check_drives(self, samples):
        out = {}
        with self.inspection() as d:
            for name, rows in samples.items():
                points = []
                for j, row in enumerate(rows.unbind(1)):
                    tag = f"check-{d.revision}-{j}"
                    d.observe("bench", row[:, :2], source=tag + "spot")
                    d.observe("u", row[:, 2:], source=tag + "signal")
                    d.run(drive(name))
                    points.append(d.read("measurement"))
                out[name] = torch.stack(points, dim=1)
        return out

    def reset(self, impacted, prefix, *, expected):
        if self.guided:
            raise ipom.Conflict("retire the planning policy before changing its program")
        plan = self.book.plan_reset(self.stamp, image=self.digest, regions=tuple(impacted))
        if set(plan.discard) != set(expected):
            raise ipom.Conflict("unanticipated dependency closure")
        attempt = self.book.reset(plan, drivers=self.drivers, reason=prefix)
        self.approve(attempt, prefix + "-approved", False)
        return plan

    def aim(self, key, mark):
        d = self.draft()
        guide(d, "mark", mark, key)
        self.stamp = d.commit(key).stamp

    def begin(self, key, tag, options, *, exposure=None, limit=18):
        if not self.guided:
            raise ipom.Conflict("planning policy required")
        d = self.draft()
        if tag == "first":
            sensor, spot, sky, nudge = exposure
            expose(d, sensor, spot, sky, key)
            guide(d, "nudge", nudge, key)
            initial = "origin"
        else:
            initial = rg.stages("first")[2][-1]
        menu(d, tag, options, key)
        _, chosen, path = rg.stages(tag)
        old = d.revision
        proposal = route(d, tag, initial, guided=True, limit=limit)
        if not set(PROBE).isdisjoint(d.addresses()) or d.revision != old + 1:
            raise RuntimeError("a hypothetical observation escaped")
        d.begin_program("science", initial, chosen, path)
        d.advance_program()
        result = {
            "start": d.read(initial),
            "target": d.read("target"),
            "scores": proposal.scores.mT,
            "index": proposal.index,
            "first": d.read(path[0]),
            "selected": torch.cat([d.read(a) for a in chosen], 1),
        }
        self.stamp = d.commit(key + "-start").stamp
        return result

    def finish(self, key, tag):
        request = self.book.lookup(key + "-start")
        if request is None or request.stamp != self.stamp:
            raise ipom.Conflict("wrong saved program")
        d = self.draft()
        path = rg.stages(tag)[2]
        if d.execution is None or d.execution.outputs != path or d.execution.remaining != 2:
            raise ipom.Conflict("incompatible prefix")
        d.advance_program()
        d.advance_program()
        packet = write_result(d, tag)
        info = d.explain(tag + "packet")
        result = {"second": d.read(path[1]), "packet": packet}
        ack = d.commit(key + "-result", release=tag + "packet")
        self.stamp = ack.stamp
        if ack.response is None or not torch.equal(ipom.decode(ack.response)["value"], packet):
            raise ipom.Conflict("fresh result unavailable")
        return result, info
