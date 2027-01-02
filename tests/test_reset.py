"""Relearning within one image needs explicit scope, evidence and a new review."""

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from ipom import Conflict, Life, Region, ResetPlan, RowDeltaJournal, SystemImage


def fixture(name):
    spec = spec_from_file_location(name, Path(__file__).with_name(f"test_{name}.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = fixture("experience")
p = fixture("induction")


def trained(book):
    digest = m.begin(book)
    m.approve(m.learn_two(book, []), "learn")
    d = m.edit(book)
    d.run(m.P)
    d.run(m.M)
    return digest, d.commit("result", release="sum").stamp


def reset(book, plan):
    return book.reset(plan, drivers=m.HOST, reason="new measurement scale")


def plan_for(book):
    digest, head = trained(book)
    return book.plan_reset(head, image=digest, regions=("predict",))


@pytest.mark.parametrize("prepared", [True, False])
@pytest.mark.parametrize("storage", [None, RowDeltaJournal])
@pytest.mark.parametrize("suspended", [True, False])
def test_local_reset(tmp_path, prepared, storage, suspended):
    args = dict(owner="client", application="line", prepared=prepared, storage=storage)
    path = tmp_path / "one"
    with Life(path, **args, create=True) as book:
        digest, start = trained(book)
        d = m.edit(book)
        peer = d.explain("right")
        clock = d.clocks()["frozen"]
        assert torch.equal(d.read("left"), m.B + 1.5)
        if suspended:
            d.revoke("label1")
            assert "predict" not in d.versions()
            d.commit("withdraw")
        else:
            d.cancel()
        base = book.head()
        plan = book.plan_reset(base, image=digest, regions=("predict",))
        assert isinstance(plan, ResetPlan)
        assert plan.owner == "client" and plan.base == base
        assert plan.requested == plan.discard == ("predict",)
        assert plan.change.changed == ("joint", "predict")
        assert plan.change.retained == ("frozen",)
        assert plan.change.removed == (() if suspended else ("left", "sum"))
        assert plan.change.previous == plan.change.current == digest
        candidate = reset(book, plan)
        with pytest.raises(Conflict):
            candidate.publish("reset")
        with pytest.raises(ValueError, match="exercise"):
            candidate.check(b"partial", lambda w: (w.run(m.P), {"ok": True})[1])
        assert book.head() == base
        candidate.check(b"blocked", lambda w: dict(m.review(w), blocked=False))
        with pytest.raises(Conflict):
            candidate.publish("reset")
        assert book.head() == base
        head = m.approve(candidate, "reset")
        assert candidate.publish("reset").repeated
        assert book.lookup("result").repeated and book.lookup("result").response is None
        assert book.review(start).issued == "dispatch"
    with Life(path, **args) as book:
        assert book.verify() == head
        d = m.edit(book)
        assert d.explain("right") == peer
        assert d.clocks() == {"predict": 0, "joint": 0, "frozen": clock}
        assert d.addresses() == ("inA", "inB", "right")
        assert d.pending() == {}
        d.run(m.P)
        assert torch.equal(d.read("left"), m.B)
        if suspended:
            with pytest.raises((ValueError, Conflict)):
                d.observe("inA", m.B, source="label1")
        d.cancel()
        with pytest.raises(Conflict):
            book.plan_reset(head, image=digest, regions=("predict",))
        with pytest.raises(Conflict):
            m.teach(book, m.fit([]))
        stamp = m.ask(book, m.A, "fresh").stamp
        d = m.edit(book)
        d.feedback(stamp, m.A - 3, source="new-label")
        d.commit("new-feedback")
        m.approve(m.teach(book, m.fit([])), "adapted")
        d = m.edit(book)
        d.run(m.P)
        assert torch.equal(d.read("left"), m.A - 3)
        assert d.explain("right") == peer
        assert "new-label" in d.explain("left").sources
        assert d.explain("left").sources.isdisjoint(["label1", "label2"])


@pytest.mark.parametrize("bad", ["owner", "change", "discard", "request", "stale", "activation"])
def test_scope_is_bound_to_the_current_life(tmp_path, bad):
    with m.system(tmp_path) as book:
        plan = plan_for(book)
        if bad in ("stale", "activation"):
            candidate = reset(book, plan)
            candidate.check(b"suite", m.review)
            d = m.edit(book)
            d.run(m.P)
            newer = d.commit("later").stamp
            with pytest.raises(Conflict):
                if bad == "activation":
                    candidate.publish("reset")
                else:
                    reset(book, plan)
            assert book.head() == newer
        else:
            fake = {
                "owner": replace(plan, owner="another"),
                "change": replace(plan, change=replace(plan.change, removed=())),
                "discard": replace(plan, discard=()),
                "request": replace(plan, requested=("frozen",)),
            }[bad]
            with pytest.raises(Conflict):
                reset(book, fake)
            assert book.head() == plan.base
            assert book.lookup("reset") is None


@pytest.mark.parametrize(
    "regions",
    [
        (),
        ("unknown",),
        ("predict", "frozen"),
        ("joint",),
        ("predict", "predict"),
        ["predict"],
        "predict",
        None,
    ],
)
def test_explicit_learned_scope(tmp_path, regions):
    with m.system(tmp_path) as book:
        plan = plan_for(book)
        with pytest.raises((Conflict, ValueError)):
            book.plan_reset(plan.base, image=plan.image, regions=regions)
        assert book.head() == plan.base


@pytest.mark.parametrize("target", ["predict", "frozen"])
def test_outstanding_issue(tmp_path, target):
    with m.system(tmp_path) as book:
        digest, _ = trained(book)
        d = m.edit(book)
        d.run(m.P if target == "predict" else m.Q)
        msg = d.commit(
            "answer", release="left" if target == "predict" else "right", feedback_delay=0
        )
        if target == "predict":
            with pytest.raises(Conflict, match="pending predictions"):
                book.plan_reset(msg.stamp, image=digest, regions=("predict",))
            d = m.edit(book)
            d.dismiss("answer")
            d.commit("dismiss")
        plan = book.plan_reset(book.head(), image=digest, regions=("predict",))
        m.approve(reset(book, plan), "reset")
        d = m.edit(book)
        if target == "frozen":
            assert d.pending() == {"answer": False}
            d.feedback(msg.stamp, m.B, source="late")
            d.commit("accept")
            assert m.edit(book).pending() == {"answer": True}
        else:
            with pytest.raises(Conflict):
                d.feedback(msg.stamp, m.A, source="late")


@pytest.mark.parametrize("pause", [0, 1, 2])
def test_order_must_be_idle(tmp_path, pause):
    image = p.app()
    with Life(tmp_path / "one", owner="client", application="lab", create=True) as book:
        p.train(book, image)
        d = p.fresh(book, image)
        p.start(d)
        for _ in range(pause):
            d.advance_program()
        head = d.commit("step").stamp
        if pause < 2:
            with pytest.raises(Conflict):
                book.plan_reset(head, image=image.digest, regions=(p.OWNER,))
            d = p.edit(book, image)
            d.interrupt_program("restart")
            head = d.commit("interrupted").stamp
        plan = book.plan_reset(head, image=image.digest, regions=(p.OWNER,))
        c = book.reset(plan, drivers=[p.DRIVER], reason="retire order")
        c.check(b"original", lambda w: (w.run(p.ISSUE), {"ok": True})[1])
        c.publish("revert")
        d = p.edit(book, image)
        assert "mid" not in d.addresses() and "final" not in d.addresses()
        assert torch.equal(d.read("unused"), p.t(7))
        with pytest.raises(Conflict):
            p.start(d)


def test_reset_is_not_a_renewal_of_static_rights(tmp_path):
    original = m.application()
    packages = {pkg.component.name: pkg for pkg in original.packages()}
    r = Region("predict", "r1", {"x": m.X}, {"result": m.Y}, support=("license",))
    packages["predict"] = m.HOST[0].package(r, 0.0, assets=("kernel",))
    image = SystemImage.create("line", "1", list(packages.values()), original.manifest.ports)
    with m.system(tmp_path) as book:
        c = book.stage(book.head(), image, m.HOST, evidence={"license": b"permission"})
        m.approve(c, "start")

        def edit():
            return book.edit(book.head(), image=image.digest, drivers=m.HOST)

        d = edit()
        d.observe("inA", m.A, source="reading")
        d.run(m.P)
        head = d.commit("issue", release="left", feedback_delay=0).stamp
        d = edit()
        d.feedback(head, m.A - 1, source="label")
        stamp = d.commit("receive").stamp
        c = book.acquire(
            stamp, image=image.digest, drivers=m.HOST, region="predict", learner=m.fit([])
        )
        m.approve(c, "learn")
        d = edit()
        d.revoke("license")
        latest = d.commit("no-license").stamp
        with pytest.raises(Conflict, match="base behavior unavailable"):
            book.plan_reset(latest, image=image.digest, regions=("predict",))
        assert edit().versions().keys() == {"frozen"}
