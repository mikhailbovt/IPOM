"""One application, two versions, private state, withdrawals and admission."""

from dataclasses import replace

import pytest
import torch

from ipom import (
    Access,
    Call,
    Change,
    Conflict,
    Corrupt,
    Driver,
    Kernel,
    Life,
    Package,
    Region,
    RuntimePolicy,
    Schema,
    SystemImage,
    decode,
)

X = Schema("signal", 3, "relative", "input")
Y = Schema("estimate", 3, "relative", "camera")
Z = Schema("joined", 3, "relative", "screen")
H = Schema("carry", 3, "latent", "operator")
V = torch.arange(1, 4, dtype=torch.double)[None]
PROBE = b"basic regression"
L = Call("left", {"x": "a"}, {"value": "p"})
R = Call("right", {"x": "b"}, {"value": "q"})
M = Call("merge", {"a": "p", "b": "q"}, {"total": "r"})
PROOFS = {"blue": b"first sample", "red": b"second sample"}


def drivers(log=None):
    def build(ctx):
        name = ctx.specification.name
        if log is not None:
            log.append(name)
        if name == "merge":
            return lambda x, h: Change({"total": x["a"] + x["b"]})

        def measure(inputs, h):
            value, state = ctx.kernel(inputs["x"][:, None], state=h)
            return Change({"value": value[:, 0] * ctx.parameters}, state)

        return measure

    return [Driver.bind("app", b"device driver v1", build)]


def image(memory="delta-v1", gain=1.0, mode="normal", tag="r1"):
    (driver,) = drivers()
    ports = {
        "a": Access("left sensor", X, ("left",), observed=True),
        "b": Access("right sensor", X, ("right",), observed=True),
        "p": Access("result A", Y, ("merge",), ("left",)),
        "q": Access("result B", Y, ("merge",), ("right",)),
        "r": Access("sum", Z, writers=("merge",)),
    }
    if mode == "incompatible":
        ports["a"] = replace(ports["a"], entity="other sensor")
    packages = [Package.kernel(Kernel(3, dtype=torch.double, seed=92), "k1")]
    for side, source in (("left", "blue"), ("right", "red")):
        r = Region(side, "v1", {"x": X}, {"value": Y}, support=(source,), carry=H)
        packages.append(driver.package(r, gain if side == "left" else 1.0, assets=("kernel",)))
    r = Region("merge", "v1", {"a": Y, "b": Y}, {"total": Z}, requires=("left", "right"))
    packages.append(driver.package(r, None))
    return SystemImage.create("sensors", tag, packages, ports, policy=RuntimePolicy(memory=memory))


def opening(path, memory="delta-v1", create=True):
    return Life(path, owner="client", application="sensors", memory=memory, create=create)


def regression(probe):
    probe.observe("a", V, source="shadow")
    probe.observe("b", V + 1, source="second-shadow")
    probe.run(L, R)
    probe.run(M)
    return {
        "shape": probe.read("p").shape == V.shape,
        "finite": bool(probe.read("p").isfinite().all()),
    }


def install(book, bundle):
    c = book.stage(book.head(), bundle, drivers(), evidence=PROOFS)
    c.check(PROBE, regression)
    return c.publish("install").stamp


def start(book, bundle):
    initial = install(book, bundle)
    draft = book.edit(initial, image=bundle.digest, drivers=drivers())
    assert draft.addresses() == ()
    draft.observe("a", V, source="x")
    draft.observe("b", V * 2, source="y")
    draft.run(L, R)
    draft.run(M)
    result = draft.read("r")
    rec = draft.commit("predict", release="r")
    assert torch.equal(decode(rec.response)["value"], result)
    return rec.stamp


@pytest.mark.parametrize("memory", ["delta-v1", "journal-v1"])
def test_personal_release_history(tmp_path, memory):
    path = tmp_path / "live.db"
    a, b = image(memory), image(memory, 2.0)
    with opening(path, memory) as book:
        epoch = start(book, a)
        first = book.review(epoch)
        x = book.edit(epoch, image=a.digest, drivers=drivers())
        assert x.clocks() == {"left": 1, "right": 1, "merge": 1}
        left, right = x.read("p"), x.read("q")
        x.run(R)
        second_right = x.read("q")
        assert not torch.equal(second_right, right)
        x.cancel()
    with opening(path, memory, False) as book:
        cand = book.stage(epoch, b, drivers(), replaces=a.digest)
        assert cand.change.changed == ("left", "merge")
        assert cand.change.reset == ("left",)
        assert cand.change.removed == ("p", "r")
        assert cand.change.retained == ("right",)
        assert all(cand.check(PROBE, regression).values())
        assert book.head() == epoch
        now = cand.publish("replace").stamp
        assert cand.publish("replace").repeated
        second = book.review(now)
        for key in ("slot_b", "slot_a", "slot_q", "carry_right", "part_right", "enabled_right"):
            assert second.addresses[key] == first.addresses[key]
        assert set(first.addresses) - set(second.addresses) >= {"slot_r", "slot_p", "carry_left"}
        d = book.edit(now, image=b.digest, drivers=drivers())
        assert d.addresses() == ("a", "b", "q")
        assert d.clocks() == {"left": 0, "right": 1, "merge": 0}
        d.run(L, R)
        assert torch.equal(d.read("q"), second_right)
        assert torch.equal(d.read("p"), left * 2)
        d.run(M)
        assert torch.equal(d.read("r"), second_right + 2 * left)
        new = d.commit("evaluate", release="r").stamp
        event = book.edit(new, image=b.digest, drivers=drivers())
        assert set(event.observe("a", V * 4, source="more")) == {"p", "r"}
        changed = event.commit("update").stamp
    with opening(path, memory, False) as book:
        rollback = book.stage(changed, a, drivers(), replaces=b.digest)
        rollback.check(PROBE, regression)
        latest = rollback.publish("rollback")
        check = book.edit(latest.stamp, image=a.digest, drivers=drivers())
        assert torch.equal(check.read("a"), V * 4)
        assert torch.equal(check.read("q"), second_right)
        assert check.clocks() == {"left": 0, "right": 2, "merge": 0}
        assert check.explain("a").sources == {"more"}
        assert book.verify() == latest.stamp
        assert book.lookup("predict").response is None


def test_revoke_from_active_release(tmp_path):
    a = image()
    path = tmp_path / "life.db"
    with opening(path) as book:
        epoch = start(book, a)
        live = book.edit(epoch, image=a.digest, drivers=drivers())
        assert set(live.revoke("blue")) == {"r", "p"}
        assert set(live.versions()) == {"right"}
        now = live.commit("withdraw").stamp
    with opening(path, create=False) as book:
        calls = []
        d = book.edit(now, image=a.digest, drivers=drivers(calls))
        assert calls == ["right"]
        assert d.addresses() == ("a", "b", "q")
        with pytest.raises(KeyError):
            d.run(L)
        with pytest.raises(Conflict):
            book.stage(
                now, image(gain=2.0), drivers(), replaces=a.digest, evidence={"blue": b"more"}
            )
        with pytest.raises(ValueError):
            d.observe("a", V, source="blue")
        d.run(R)
        stamp = d.commit("only-right", release="q").stamp
        assert book.verify() == stamp


@pytest.mark.parametrize("source", ["x", "blue", "red", "y"])
def test_source_not_recyclable(tmp_path, source):
    a = image()
    with opening(tmp_path / "live") as book:
        stamp = start(book, a)
        d = book.edit(stamp, image=a.digest, drivers=drivers())
        d.revoke(source)
        new = d.commit("cancel").stamp
        after = book.edit(new, image=a.digest, drivers=drivers())
        with pytest.raises(ValueError):
            after.observe("a", V, source=source)
        with pytest.raises(KeyError):
            after.revoke(source)


@pytest.mark.parametrize("label", ["candidate", "draft"])
def test_competition(tmp_path, label):
    a, b = image(), image(gain=0.0)
    path = tmp_path / "system"
    with opening(path) as writer, opening(path, create=False) as peer:
        stamp = start(writer, a)
        d = peer.edit(stamp, image=a.digest, drivers=drivers())
        d.run(R)
        draft = writer.stage(stamp, b, drivers(), replaces=a.digest)
        draft.check(PROBE, regression)
        if label == "candidate":
            x = d.commit("change", release="q")
            with pytest.raises(Conflict):
                draft.publish("promote")
        else:
            x = draft.publish("promote")
            with pytest.raises(Conflict):
                d.commit("change", release="q")
        assert peer.verify() == writer.verify() == x.stamp


def test_repeated_issue_and_mismatched_contents(tmp_path):
    path = tmp_path / "live"
    a = image()
    with opening(path) as book:
        base = start(book, a)
        d = book.edit(base, image=a.digest, drivers=drivers())
        d.run(L)
        alt = d.imagine("flip", a=-V)
        alt.run(L)
        d2 = book.edit(base, image=a.digest, drivers=drivers())
        d2.run(R)
        first = d.commit("settle", release="p")
        second = d.commit("settle", release="p")
        assert first.stamp == second.stamp and second.repeated and second.response is None
        assert first.response and not first.repeated
        with pytest.raises(RuntimeError):
            alt.read("p")
        with pytest.raises(Conflict):
            d.commit("settle", release="q")
        with pytest.raises(Conflict):
            d2.commit("settle", release="q")
        assert book.head() == first.stamp
        assert book.review(first.stamp).issued == "dispatch"


@pytest.mark.parametrize("what", ["unread", "source", "old", "absent"])
def test_only_fresh_answer(tmp_path, what):
    a = image()
    with opening(tmp_path / "book") as book:
        base = start(book, a)
        d = book.edit(base, image=a.digest, drivers=drivers())
        d.observe("a", V, source="changed")
        target = {"unread": "r", "source": "a", "old": "q", "absent": "nowhere"}[what]
        with pytest.raises(Conflict):
            d.commit("issue", release=target)
        assert book.lookup("issue") is None
        d.run(L)
        d.commit("issue", release="p")


@pytest.mark.parametrize("error", ["empty", "flag", "nonbool", "none", "type", "skip", "malformed"])
def test_review_cannot_leak(tmp_path, error):
    a = image()
    held = []
    with opening(tmp_path / "db") as book:
        start_stamp = book.head()
        candidate = book.stage(start_stamp, a, drivers(), evidence=PROOFS)
        with pytest.raises(Conflict):
            candidate.publish("early")
        candidate.check(PROBE, regression)

        def probe(x):
            held.append(x)
            if error == "skip":
                return {"fine": True}
            regression(x)
            return {
                "empty": {},
                "flag": {"ok": False},
                "nonbool": {"value": 1},
                "none": None,
                "type": "ok",
                "malformed": {"": True},
            }[error]

        if error == "flag":
            assert not candidate.check(PROBE, probe)["ok"]
        else:
            with pytest.raises(ValueError):
                candidate.check(PROBE, probe)
        with pytest.raises(Conflict):
            candidate.publish("no")
        with pytest.raises(RuntimeError):
            held[0].read("p")
        assert book.head() == start_stamp


@pytest.mark.parametrize(
    "how", ["empty", "additional", "missing", "bad", "memory", "batch", "parent"]
)
def test_wrong_application_inputs(tmp_path, how):
    a = image()
    with opening(tmp_path / "db") as book:
        ev = PROOFS.copy()
        if how == "empty":
            ev["red"] = b""
        if how == "missing":
            ev.pop("red")
        if how == "bad":
            ev["red"] = 4
        if how == "additional":
            ev["green"] = b"extra"
        if how == "memory":
            a = image("journal-v1")
        kwargs = (
            {"batch": 0} if how == "batch" else {"replaces": a.digest} if how == "parent" else {}
        )
        with pytest.raises((ValueError, Conflict)):
            book.stage(book.head(), a, drivers(), evidence=ev, **kwargs)


@pytest.mark.parametrize("bad", ["unchanged", "label", "batch", "missing", "wrong", "meaning"])
def test_wrong_transition(tmp_path, bad):
    a = image()
    with opening(tmp_path / "db") as book:
        start_stamp = start(book, a)
        replaced = None if bad == "missing" else "0" * 64 if bad == "wrong" else a.digest
        newer = image(mode="incompatible" if bad == "meaning" else "normal", gain=1.5)
        if bad == "label":
            newer = SystemImage.create("foreign", "1", a.packages(), a.manifest.ports)
        if bad == "unchanged":
            newer = a
        with pytest.raises(Conflict):
            book.stage(
                start_stamp, newer, drivers(), replaces=replaced, batch=3 if bad == "batch" else 1
            )
        assert book.verify() == start_stamp


@pytest.mark.parametrize("bad", ["stamp", "image", "owner", "application", "memory", "registry"])
def test_wrong_boundary(tmp_path, bad):
    a = image()
    path = tmp_path / "test"
    with opening(path) as book:
        genesis = book.head()
        base = start(book, a)
        with (
            pytest.raises((Conflict, Corrupt, ValueError)),
            Life(
                path,
                owner="foreign" if bad == "owner" else "client",
                application="other" if bad == "application" else "sensors",
                memory="journal-v1" if bad == "memory" else "delta-v1",
            ) as foreign,
        ):
            foreign.edit(
                genesis if bad == "stamp" else base,
                image="0" * 64 if bad == "image" else a.digest,
                drivers=[] if bad == "registry" else drivers(),
            )


def test_incomplete_shadow_cannot_authorize(tmp_path):
    def partial(window):
        window.observe("a", V, source="shadow")
        window.run(L)
        return {"one": True}

    with opening(tmp_path / "db") as book:
        new = book.stage(book.head(), image(), drivers(), evidence=PROOFS)
        with pytest.raises(ValueError):
            new.check(b"part", partial)
        with pytest.raises(Conflict):
            new.publish("premature")


def test_same_release_content_with_fresh_label_preserves_state(tmp_path):
    a, b = image(), image(tag="r2")
    with opening(tmp_path / "db") as book:
        curr = start(book, a)
        old_view = book.review(curr)
        work = book.stage(curr, b, drivers(), replaces=a.digest)
        assert work.change.changed == ()
        work.check(PROBE, regression)
        target = work.publish("label").stamp
        new_view = book.review(target)
        same = {"slot_p", "slot_q", "slot_r", "carry_left", "carry_right"}
        assert all(old_view.addresses[k] == new_view.addresses[k] for k in same)
        assert "dispatch" not in new_view.addresses
        with pytest.raises(Conflict):
            book.edit(target, image=a.digest, drivers=drivers())
        assert book.edit(target, image=b.digest, drivers=drivers()).clocks()["merge"] == 1


@pytest.mark.parametrize("memory", ["delta-v1", "journal-v1"])
def test_uncommitted_window_is_private(tmp_path, memory):
    with opening(tmp_path / "book", memory) as book:
        a = image(memory)
        epoch = install(book, a)
        d = book.edit(epoch, image=a.digest, drivers=drivers())
        d.observe("a", V, source="x")
        d.observe("a", 2 * V, source="x2")
        d.run(L)
        d.revoke("x")
        d.cancel()
        assert book.head() == epoch
        other = book.edit(epoch, image=a.digest, drivers=drivers())
        assert other.clocks()["left"] == 0
        assert not other.addresses()
        other.observe("a", V, source="x")
        other.run(L)
        after = other.commit("again").stamp
        assert book.verify() == after


def test_new_support_and_stale_observation(tmp_path):
    a = image()
    with opening(tmp_path / "db") as book:
        epoch = start(book, a)
        parts = []
        for pkg in a.packages():
            if pkg.component.name == "left":
                item = pkg.component
                spec = replace(item.region, support=("yellow",))
                pkg = replace(pkg, component=replace(item, region=spec))
            parts.append(pkg)
        b = SystemImage.create("sensors", "new", parts, a.manifest.ports)
        with pytest.raises(ValueError):
            book.stage(epoch, b, drivers(), replaces=a.digest, evidence={"yellow": b""})
        promotion = book.stage(
            epoch, b, drivers(), replaces=a.digest, evidence={"yellow": b"basis B"}
        )
        promotion.check(PROBE, regression)
        stamp = promotion.publish("new").stamp
        d = book.edit(stamp, image=b.digest, drivers=drivers())
        d.run(L)
        assert d.explain("p").sources == {"x", "yellow"}
        d.revoke("blue")
        d.run(M)
        assert "blue" not in d.explain("r").sources
        now = d.commit("record").stamp
        with pytest.raises(Conflict):
            book.stage(now, a, drivers(), replaces=b.digest)
        assert book.verify() == now
