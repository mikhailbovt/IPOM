"""Selection never gives real status to a simulated result."""

from dataclasses import replace

import pytest
import torch

import ipom

X = ipom.Schema("value", 1, "u", "base")
A = ipom.Schema("action", 1, "u", "control")
OPS = ("plus", "times")
ALTS = (("a", "b"), ("c", "d"))
OUT = ("o1", "o2")
DEST = ("m", "z")
POLICY = ipom.Planner("order", 2, 2)
DEFAULT = ipom.Call(
    "pick",
    dict(initial="x", target="t", action0="a", action1="b", action2="c", action3="d"),
    dict(selected0="o1", selected1="o2"),
)
ISSUE = ipom.Call("order", dict(start="x", first="a", second="b"), {"prediction": "y"})


def op(ctx):
    if ctx.specification.name == "order":
        return lambda x, h: ipom.Change({"prediction": x["start"]})
    fn = {"plus": torch.add, "times": torch.mul}[ctx.specification.name]
    return lambda x, h: ipom.Change({"value": fn(x["value"], x["action"])})


DRIVERS = [ipom.Driver.bind("test", b"pure arithmetic", op), POLICY.driver()]


def app(first, memory):
    parts = [ipom.Package.kernel(ipom.Kernel(2, seed=9, dtype=torch.double), "1")]
    for name in OPS:
        spec = ipom.Region(name, "1", dict(value=X, action=A), dict(value=X))
        parts.append(DRIVERS[0].package(spec, None, assets=("kernel",)))
    order = ipom.Region(
        "order", "1", dict(start=X, first=A, second=A), {"prediction": X}, requires=OPS
    )
    version = "1" if first else "2"
    parts.append(DRIVERS[0].package(order, None))
    parts.append(POLICY.package("pick", version, X, A, baseline=first))
    readers = (*OPS, "order", "pick")
    ports = {
        "x": ipom.Access("position", X, readers, observed=True),
        "t": ipom.Access("target", X, ("pick",), observed=True),
        "other": ipom.Access("control", X, observed=True),
        "y": ipom.Access("estimate", X, writers=("order",)),
        "m": ipom.Access("middle", X, OPS, OPS),
        "z": ipom.Access("end", X, ("pick",), OPS),
        "blind": ipom.Access("blind", X, writers=OPS),
        "closed": ipom.Access("private", A, OPS, observed=True),
        "blocked": ipom.Access("blocked", A, ("pick",), observed=True),
        "denied": ipom.Access("denied", A, writers=("pick",)),
    }
    for key in "abcd":
        ports[key] = ipom.Access(key, A, readers, observed=True)
    for key in OUT:
        ports[key] = ipom.Access(key, A, OPS, ("pick",))
    return ipom.SystemImage.create(
        "demo", version, parts, ports, policy=ipom.RuntimePolicy(memory=memory, capacity=4)
    )


def vec(x, y=None):
    return torch.tensor([[x], [x if y is None else y]], dtype=torch.double)


def input_data(d):
    for k, v in zip(
        ("x", "a", "b", "c", "d", "other", "closed", "blocked"),
        (2, 1, 3, 4, 2, 7, 2, 3),
        strict=True,
    ):
        d.observe(k, vec(v), source="s-" + k)
    d.observe("t", vec(9, 12), source="goals")


def choose(d, **kwargs):
    binding = dict(
        region="pick", initial="x", target="t", options=ALTS, scratch=DEST, selected=OUT, limit=4
    )
    return ipom.choose_program(d, **dict(binding, **kwargs))


def run(d):
    d.begin_program("order", "x", OUT, DEST)
    d.advance_program()
    d.advance_program()


def setup(book, memory="delta-v1"):
    first = app(True, memory)

    def review(d):
        input_data(d)
        d.run(DEFAULT)
        d.run(ISSUE)
        for name in OPS:
            d.run(ipom.Call(name, dict(value="x", action="a"), dict(value="m")))
        return dict(ok=d.read("o1").equal(vec(1)))

    candidate = book.stage(book.head(), first, DRIVERS, batch=2)
    candidate.check(b"start", review)
    head = candidate.publish("start").stamp
    d = book.edit(head, image=first.digest, drivers=DRIVERS)
    input_data(d)
    with pytest.raises(ipom.Conflict):
        choose(d)
    d.run(ISSUE)
    label = d.commit("ask", release="y", feedback_delay=0).stamp
    d = book.edit(label, image=first.digest, drivers=DRIVERS)
    d.feedback(label, vec(9), source="endpoints")
    stamp = d.commit("echo").stamp
    study = ipom.ProgramStudy("start", ("first", "second"), DEST, (OPS, OPS[::-1]), 0.0, 1.0, 4)
    fit = book.acquire(stamp, image=first.digest, region="order", drivers=DRIVERS, learner=study)

    def baseline(d):
        d.run(DEFAULT)
        run(d)
        return dict(ok=d.read("z").equal(vec(9)))

    fit.check(b"first plan", baseline)
    stamp = fit.publish("fit").stamp
    image = app(False, memory)
    candidate = book.stage(stamp, image, DRIVERS, replaces=first.digest)
    assert candidate.change.changed == ("pick",)
    with pytest.raises(ValueError, match="changed handlers"):
        candidate.check(b"skipped", lambda draft: dict(ok=True))
    candidate.check(b"choice", lambda draft: dict(ok=choose(draft).index.tolist() == [0, 1]))
    stamp = candidate.publish("choose").stamp
    return image.digest, book.edit(stamp, image=image.digest, drivers=DRIVERS)


@pytest.mark.parametrize("memory", ["journal-v1", "delta-v1"])
def test_cold_dependency(tmp_path, memory):
    path = tmp_path / "state.db"
    cfg = dict(owner="runner", application="demo", memory=memory)
    with ipom.Life(path, **cfg, create=True) as book:
        image, d = setup(book, memory)
        revision, before = d.revision, d.clocks()
        with pytest.raises(ipom.Conflict):
            d.run(DEFAULT)
        decision = choose(d)
        assert decision.receipt.revision == revision + 1
        assert decision.index.tolist() == [0, 1]
        assert decision.scores.tolist() == [[0.0, 9.0], [9.0, 0.0]]
        assert decision.calls == 4
        assert d.clocks() == dict(before, pick=before["pick"] + 1)
        assert set(DEST).isdisjoint(d.addresses())
        assert d.explain("o1").sources == {"s-x", "goals", "s-a", "s-b", "s-c", "s-d", "endpoints"}
        decision.index.fill_(8)
        assert d.read("o1").equal(vec(1, 4))
        d.begin_program("order", "x", OUT, DEST)
        d.advance_program()
        with pytest.raises(ipom.Conflict):
            choose(d)
        stamp = d.commit("pause").stamp
    with ipom.Life(path, **cfg) as book:
        d = book.edit(stamp, image=image, drivers=DRIVERS)
        d.advance_program()
        assert d.read("z").equal(vec(9, 12))
        assert d.explain("z").producer == "times"
        assert d.explain("z").origin == "inferred"
        assert d.observe("a", vec(2), source="new") == ("m", "o1", "o2", "z")
        assert choose(d).index.tolist() == [0, 0]
        run(d)
        assert set(d.revoke("endpoints")) == {"m", "o1", "o2", "z"}
        assert "pick" not in d.versions()
        assert torch.equal(d.read("other"), vec(7))
        assert d.commit("changed").stamp == book.verify()


def test_rejections_do_not_advance(tmp_path):
    with ipom.Life(tmp_path / "kernel.db", owner="x", application="demo", create=True) as book:
        _image, d = setup(book)
        snapshot = d.revision, d.addresses(), d.clocks()
        for error, changes in (
            (ValueError, dict(options=ALTS[:1])),
            (ValueError, dict(options=(("a", "a"), ("c", "d")))),
            (ValueError, dict(selected=("o1", "a"))),
            (ValueError, dict(scratch="mz")),
            (ValueError, dict(scratch=("m", "m"))),
            (ValueError, dict(initial="t")),
            (ipom.Conflict, dict(region="plus")),
            (ipom.Conflict, dict(limit=3)),
            (ipom.Conflict, dict(limit=True)),
            (PermissionError, dict(scratch=("m", "blind"))),
            (PermissionError, dict(options=(("a", "b"), ("c", "closed")))),
            (PermissionError, dict(options=(("a", "b"), ("c", "blocked")))),
            (PermissionError, dict(selected=("denied", "o2"))),
            (PermissionError, dict(target="other")),
        ):
            with pytest.raises(error):
                choose(d, **changes)
            assert (d.revision, d.addresses(), d.clocks()) == snapshot
        d.observe("t", vec(1.0e200), source="overflow")
        at = d.revision
        with pytest.raises(ArithmeticError):
            choose(d)
        assert d.revision == at and set((*OUT, *DEST)).isdisjoint(d.addresses())
        d.cancel()
        assert book.head() == book.verify()


@pytest.mark.parametrize("bad", [0, 1, -1, True, 1.5, 65536])
def test_alphabet(bad):
    with pytest.raises(ValueError):
        replace(POLICY, options=bad)


@pytest.mark.parametrize("bad", [0, -1, True, None, 1.5, 65536])
def test_horizon(bad):
    with pytest.raises(ValueError):
        replace(POLICY, steps=bad)


def test_guarded_atomic_abstention(tmp_path):
    with ipom.Life(tmp_path / "guard.db", owner="x", application="demo", create=True) as book:
        image, d = setup(book)
        prior = book.verify(), d.revision, d.clocks(), d.addresses()
        costs = torch.zeros((2, 7), dtype=torch.float64)

        def band(offset, name="pick", ident=image, n=2):
            table = costs[:1].expand(n, -1)
            return ipom.DecisionBand.fit(
                table, table + offset, image=ident, region=name, alpha=0.125, source="calibration"
            )

        for wrong in (band(0.0, name="order"), band(0.0, ident="f" * 64), band(0.0, n=3), True):
            with pytest.raises(ipom.Conflict):
                choose(d, band=wrong)
        with pytest.raises(ipom.AmbiguousChoice) as declined:
            choose(d, band=band(2.25))
        assert declined.value.possible.all() and declined.value.calls == POLICY.work
        assert declined.value.scores.tolist() == [[0.0, 9.0], [9.0, 0.0]]
        assert (book.verify(), d.revision, d.clocks(), d.addresses()) == prior
        assert set((*OUT, *DEST)).isdisjoint(d.addresses())
        valid = band(2.0)
        restored = ipom.DecisionBand.restore(valid.to_bytes(), expected=valid.digest)
        assert choose(d, band=restored).index.tolist() == [0, 1]
        run(d)
        stamp = d.commit("guarded").stamp
    with ipom.Life(tmp_path / "guard.db", owner="x", application="demo") as book:
        d = book.edit(stamp, image=image, drivers=DRIVERS)
        assert torch.equal(d.read("z"), vec(9, 12))
        d.cancel()
        assert book.verify() == stamp


def test_mixed_batch_does_not_leak_a_choice(tmp_path):
    with ipom.Life(tmp_path / "mixed.db", owner="x", application="demo", create=True) as book:
        image, d = setup(book)
        d.observe("t", vec(9, 10.5), source="ambiguous")
        zeros = torch.zeros(2, 3)
        band = ipom.DecisionBand.fit(
            zeros, zeros, image=image, region="pick", alpha=0.25, source="exact"
        )
        before = d.revision, d.clocks(), d.addresses()
        with pytest.raises(ipom.AmbiguousChoice) as error:
            choose(d, band=band)
        assert error.value.possible.tolist() == [[True, True], [False, True]]
        assert before == (d.revision, d.clocks(), d.addresses())
        d.cancel()


def test_missing_authority():
    with pytest.raises(TypeError):
        choose(None)
    with pytest.raises(ValueError):
        POLICY.package("test", "1", X, A, baseline=1)
