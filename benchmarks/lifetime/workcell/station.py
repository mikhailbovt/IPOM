"""Publication policy for a trusted, single-owner cell. No hidden law or answer key."""

from dataclasses import asdict
from pathlib import Path

import actuate
import cell as c
import desk
import torch

import ipom


def put(w, prefix, **values):
    for name, value in values.items():
        w.observe(name, value, source=prefix + "." + name)


def ordered(w):
    return w.program("science").program.steps


def stage(w, prefix, lines, background, menu):
    put(w, prefix, lines=lines, background=background, lens=lines.new_zeros(1, 1))
    w.run(c.READ)
    w.run(c.PLACE)
    for row, offer in zip(c.OPTIONS, menu, strict=True):
        put(w, prefix, **dict(zip(row, offer.reshape(2, 1, 2), strict=True)))


def choose(w, *, budget=8):
    return ipom.choose_program(
        w, "planner", "initial", "goal", c.OPTIONS, c.PROBES, c.SELECT, limit=budget
    )


def emit(w):
    pair = w.run(c.MAKE, c.SEE)
    assert set(pair.requested) == {"visual", "code"}
    for a in ("scene", "listing"):
        assert w.explain(a).revision == pair.revision
    w.run(c.SEND)
    return w.read("packet")


def dry(w, plan):
    prefix = "temporary" + str(w.revision)
    point = torch.zeros(1, 2, dtype=c.D)
    put(
        w,
        prefix,
        position=point,
        left=point,
        right=point,
        mark=point,
        precedent=torch.tensor([[1.0, 0.0, 3.0, 3.0, 1.0]], dtype=c.D),
    )
    for motor in c.ALL:
        w.run(c.control(motor))
        if not bool(torch.isfinite(w.read("reading")).all()):
            return {"drive": False}
    w.run(c.PREF, c.AIM)
    w.run(c.APPLY)
    lines = torch.zeros(1, 2, c.N, dtype=c.D)
    lines[:, :, c.N // 2] = 1.0
    stage(w, prefix, lines.flatten(1), point.new_zeros(1, c.N * c.N), point.new_zeros(4, 4))
    if plan:
        choose(w)
    else:
        flat = [name for row in c.OPTIONS for name in row]
        w.run(
            ipom.Call(
                "planner",
                {
                    "initial": "initial",
                    "target": "goal",
                    **{f"action{i}": v for i, v in enumerate(flat)},
                },
                {"selected0": "first", "selected1": "last"},
            )
        )
    try:
        ordered(w)
    except ipom.Conflict:
        w.run(c.GUESS)
        for address in c.PATH:
            w.run(ipom.Call("axis", {"value": "initial", "action": "first"}, {"value": address}))
    else:
        w.begin_program("science", "initial", c.SELECT, c.PATH)
        w.advance_program()
        w.advance_program()
    result = emit(w)
    return {
        "ready": bool(torch.isfinite(result).all()),
        "background": not bool(result[:, -c.N * c.N :].any()),
        "former": actuate.simulate(w),
    }


class Life:
    def __init__(self, home, model, book, stamp, mode):
        self.home, self.model, self.book, self.stamp = home, model, book, stamp
        self.mode = mode
        self.image, self.drivers = c.setup(model, mode)
        self.log = []
        self.out = {}
        self.suite = ipom.encode([c.material(), Path(__file__).read_bytes()])

    def push(self, key, x):
        assert key not in self.out
        self.out[key] = x.detach().numpy().copy() if isinstance(x, torch.Tensor) else x

    def draft(self):
        return self.book.edit(self.stamp, image=self.image.digest, drivers=self.drivers)

    def publish(self, trial, key, mode):
        changes = trial.change
        flags = trial.check(self.suite, lambda w: dry(w, mode == "plan"))
        assert all(flags.values()) and {"drive", "desk"} <= set(changes.retained)
        event = trial.publish(key)
        assert not event.repeated and event.stamp.generation == self.stamp.generation + 1
        self.stamp = event.stamp
        self.log.append(
            dict(
                key=key,
                stamp=asdict(event.stamp),
                change=sorted(changes.changed),
                kept=sorted(changes.retained),
            )
        )

    def commit(self, d, key, **args):
        ack = d.commit(key, **args)
        assert not ack.repeated and ack.stamp.generation == self.stamp.generation + 1
        self.stamp = ack.stamp
        self.log.append(dict(key=key, stamp=asdict(self.stamp)))
        return ack

    def switch(self, key, mode):
        image, providers = c.setup(self.model, mode)
        proof = (
            {"permit": ("workcell-" + self.home.name).encode()} if self.mode == "heritage" else None
        )
        old = self.image.digest
        trial = self.book.stage(self.stamp, image, providers, replaces=old, evidence=proof)
        self.publish(trial, key, mode)
        self.mode, self.image, self.drivers = mode, image, providers
        try:
            self.book.edit(self.stamp, image=old, drivers=providers)
        except ipom.Conflict:
            pass
        else:
            raise AssertionError("accepted a stale deployment")
        (self.home / (key + ".ipom")).write_bytes(image.manifest.to_bytes())

    def recall(self, questions, tests, activate):
        probe = self.draft()
        clock = probe.read("clock")
        assert clock[0, 0].item() == 1825
        archive = desk.Evidence(self.home, self.home.name, clock)
        index = probe.read("map")[0]
        put(probe, "attach" if activate else "inspect", cue=questions.reshape(1, -1).double())
        probe.run(desk.READ)
        lookup = probe.read("lookup").reshape(desk.NQ, -1).long().numpy()
        data, charge, hits = archive.answer(lookup, 1825, index)
        self.push("rights", data)
        self.push("route", lookup)
        self.push("archive", [charge, hits, archive.cold_bytes])
        for i, rows in enumerate(tests):
            result = actuate.issue(probe, i, rows, f"retained{i}")
            self.push("old" + str(i), result)
        if not activate:
            probe.cancel()
            return
        first = data[0]
        if not first[0] or first[1] != 0:
            raise PermissionError("source missing")
        source = "historic" + str(first[0])
        put(probe, source, precedent=torch.as_tensor(first, dtype=c.D)[None])
        probe.run(c.PREF)
        # H already holds the target from an earlier committed draft.
        probe.run(c.APPLY)
        self.push("goal", probe.read("goal"))
        self.push("trim", probe.read("trim"))
        assert source + ".precedent" in probe.explain("goal").sources
        self.commit(probe, "recall")
        self.denial(source + ".precedent", complete=False)

    def denial(self, source, complete):
        d = self.draft()
        old = set(d.addresses())
        stable = [d.read(a) for a in ("clock", "map")]
        removed = set(d.revoke(source))
        expected = {"goal", "trim"}
        if complete:
            expected.update(["listing", "packet", "end", "step", "scene", "first", "last"])
        assert expected <= removed and expected.isdisjoint(d.addresses())
        assert all(torch.equal(d.read(k), x) for k, x in zip(("clock", "map"), stable, strict=True))
        d.cancel()
        assert self.book.head() == self.stamp
        fresh = self.draft()
        assert set(fresh.addresses()) == old
        fresh.cancel()
        self.log.append(dict(revoke=source, invalidated=sorted(removed)))

    def issue(self, region, prefix, points, *, delay=True):
        outputs = []
        count = len(points)
        for i, x in enumerate(points):
            key = f"{prefix}{i}"
            d = self.draft()
            if region == "camera":
                put(d, key, lens=x[None])
                call, slot = c.READ, "drift"
            elif region == "code":
                put(d, key, left=x[None, :2], right=x[None, 2:])
                call, slot = c.CODE, "listing"
            elif region == "science":
                put(d, key, position=x[None, :2], left=x[None, 2:4], right=x[None, 4:])
                call, slot = c.GUESS, "guess"
            else:
                put(d, key, position=x[None, :2], left=x[None, 2:])
                call, slot = c.control(region), "reading"
            d.run(call)
            result = d.read(slot)
            ack = self.commit(d, key, release=slot, feedback_delay=count - i - 1 if delay else None)
            assert torch.equal(ipom.decode(ack.response)["value"], result)
            outputs.append(result)
        self.push(prefix + "Input", points)
        self.push(prefix + "Proposed", torch.cat(outputs))

    def calibration(self, region, prefix, offers, other):
        # Opposite-polarity hypotheses. The public axis convention does not reveal polarity.
        axis = 1 if region == "rotor" else 0
        p = offers.new_zeros(len(offers), 2)
        p[:, axis] = 0.25 * offers[:, 2]
        pairs = torch.stack((p, -p), 1)
        index = int(((p + p) ** 2).sum(1).argmax())
        first = offers[index : index + 1]
        self.push(prefix + "Offers", offers)
        self.push(prefix + "Hypotheses", pairs)
        self.push(prefix + "Probe", index)
        self.issue(region, prefix, torch.cat((first, other), 0))

    def receive(self, prefix, results, *, dismiss=False):
        w = self.draft()
        for i, value in reversed(list(enumerate(results))):
            ref = f"{prefix}{i}"
            issued = self.book.lookup(ref)
            assert issued.repeated and issued.response is None and not w.pending()[ref]
            key = w.feedback(issued.stamp, value[None], source="reply" + ref)
            assert key == ref
            if dismiss:
                w.dismiss(ref)
        self.commit(w, prefix + "received")

    def train(self, name, prefix, results):
        self.receive(prefix, results)
        trial = self.book.acquire(
            self.stamp,
            image=self.image.digest,
            drivers=self.drivers,
            region=name,
            learner=c.rule(name),
        )
        self.publish(trial, prefix + "learn", self.mode)
        note = self.book.learning_decision(self.stamp, image=self.image.digest)
        assert note.retention is None and note.before != note.after
        assert tuple(prefix + str(i) for i in range(len(results))) == note.requests
        assert tuple("reply" + k for k in note.requests) == note.observations
        if name == "science":
            w = self.draft()
            order = w.program(name)
            self.push(prefix + "Loss", order.losses)
            self.push(prefix + "Sequence", [c.DRIVES.index(k) for k in order.program.steps])
            w.cancel()

    def retire(self, area):
        self.switch("detach", "bench")
        reset = self.book.plan_reset(self.stamp, image=self.image.digest, regions=(area,))
        assert set(reset.discard) == {area, "science"}
        profile = self.book.reset(reset, drivers=self.drivers, reason="changed response")
        self.publish(profile, "retire", "bench")
        draft = self.draft()
        try:
            draft.program("science")
        except ipom.Conflict:
            pass
        else:
            raise AssertionError("expired C available")
        draft.cancel()
        self.push("changed", c.DRIVES.index(area))

    def inspect(self, tag, probes):
        # All branches read a fixed head. No probe is fed back.
        d = self.draft()
        for name in c.ALL:
            outcomes = []
            for i, x in enumerate(probes):
                key = "exam" + str(i) + name
                put(d, key, position=x[None, :2], left=x[None, 2:])
                d.run(c.control(name))
                outcomes.append(d.read("reading"))
            self.push(tag + name, torch.cat(outcomes))
        d.cancel()
        assert self.book.head() == self.stamp

    def start(self, tag, lines, background, menu):
        w = self.draft()
        assert w.execution is None and self.mode == "plan"
        stage(w, tag, lines[None], background[None], menu)
        assert set(c.PATH + c.PROBES + c.SELECT).isdisjoint(w.addresses())
        r = w.revision
        addresses = {k: w.read(k) for k in w.addresses()}
        clocks = w.clocks()
        try:
            choose(w, budget=7)
        except ipom.Conflict as error:
            assert "budget" in str(error)
        else:
            raise AssertionError("ignored work limit")
        terminals = []
        for i, row in enumerate(c.OPTIONS):
            branch = w.imagine_program("option" + str(i), "science", "initial", row, c.PROBES)
            assert branch.explain("scratch1").origin == "imagined"
            terminals.append(torch.cat([branch.read(k) for k in c.PROBES]))
            branch.cancel()
            try:
                branch.read("scratch0")
            except RuntimeError:
                pass
            else:
                raise AssertionError("branch escaped cancellation")
        self.push(tag + "Candidates", torch.stack(terminals))
        alternate = w.imagine_program(
            "invert", "science", "initial", c.OPTIONS[0], c.PROBES, offer0a=-w.read("offer0a")
        )
        self.push(tag + "Invert", alternate.read("scratch1"))
        alternate.cancel()
        assert w.revision == r and w.clocks() == clocks and set(addresses) == set(w.addresses())
        assert all(torch.equal(w.read(k), x) for k, x in addresses.items())
        decision = choose(w)
        assert (
            decision.calls == 8 and w.revision == r + 1 and set(c.PROBES).isdisjoint(w.addresses())
        )
        scores = (torch.stack(terminals)[:, 1] - w.read("goal")).square().mean(1)
        assert torch.equal(scores, decision.scores[:, 0])
        n = int(decision.index.item())
        self.push(tag + "Loss", scores)
        self.push(tag + "Choice", n)
        self.push(tag + "Selected", torch.cat([w.read(k) for k in c.SELECT], dim=1))
        self.push(tag + "Origin", w.read("initial"))
        self.push(tag + "Goal", w.read("goal"))
        self.push(tag + "Bias", w.read("drift"))
        w.begin_program("science", "initial", c.SELECT, c.PATH)
        w.advance_program()
        assert w.execution.remaining == 1
        assert torch.equal(w.read("step"), terminals[n][:1])
        self.push(tag + "Step", w.read("step"))
        self.commit(w, tag + "prefix")
        test = self.draft()
        assert test.execution.remaining == 1
        assert "step" in test.interrupt_program("test interruption")
        assert set(c.PATH).isdisjoint(test.addresses()) and test.execution is None
        test.cancel()
        assert self.book.head() == self.stamp

    def finish(self, tag):
        assert self.book.lookup(tag + "prefix").stamp == self.stamp
        w = self.draft()
        assert w.execution.outputs == c.PATH and w.execution.remaining == 1
        assert "end" not in w.addresses()
        self.push(tag + "Read", w.read("step"))
        second = w.advance_program()
        assert w.execution is None and len(second.requested) == 1
        packet = emit(w)
        lineage = w.explain("packet")
        assert (
            lineage.origin == "inferred"
            and lineage.branch is None
            and lineage.owner == self.home.name
        )
        required = set(c.DRIVES) | {
            "planner",
            "preference",
            "focus",
            "visual",
            "locator",
            "dispatch",
            "code",
            "camera",
            "science",
        }
        assert required <= {k for k, _ in lineage.mechanisms}
        (origin,) = w.explain("precedent").sources
        assert {origin, "order.mark", tag + ".lines", tag + ".background"} <= lineage.sources
        ack = self.commit(w, tag + "done", release="packet")
        assert torch.equal(ipom.decode(ack.response)["value"], packet)
        self.push(tag + "Result", packet)
        self.log.append(
            dict(
                tag=tag,
                sources=sorted(lineage.sources),
                regions=sorted(lineage.mechanisms),
                closure=sorted(second.active),
            )
        )
        self.denial(origin, complete=True)
