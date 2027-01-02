"""Explicit evidence grants after a separately committed suspension."""

from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from ipom import Conflict, Learner, Life, RebuildPlan, Retain, RowDeltaJournal, Stamp

spec = spec_from_file_location("support", Path(__file__).with_name("test_experience.py"))
m = module_from_spec(spec)
spec.loader.exec_module(m)


def setup(book, source="label1"):
    digest = m.begin(book)
    m.approve(m.learn_two(book, []), "fit")
    q = m.ask(book, m.B, "third")
    d = m.edit(book)
    d.feedback(q.stamp, m.B + 1.4, source="outcome")
    prior = d.commit("outcome").stamp
    job = m.edit(book)
    assert job.revoke(source) == ("left", "sum")
    assert job.pending() == {}
    assert job.versions().keys() == {"frozen"}
    head = job.commit("withdraw").stamp
    return book.plan_rebuild(head, image=digest, region="predict", prior=prior)


def refit(book, plan, log):
    return book.rebuild(plan, learner=m.fit(log), drivers=m.HOST, reason="bad reading")


@pytest.mark.parametrize("source", ["label1", "label2", "alpha", "beta"])
@pytest.mark.parametrize("storage", [None, RowDeltaJournal])
@pytest.mark.parametrize("prepared", [False, True])
def test_restore(tmp_path, source, storage, prepared):
    args = dict(owner="client", application="line", storage=storage, prepared=prepared)
    db = tmp_path / "one"
    only = source in ("label2", "beta")
    with Life(db, **args, create=True) as book:
        plan = setup(book, source)
        assert isinstance(plan, RebuildPlan)
        assert plan.observations == (("label1",) if only else ("label2",))
        assert plan.requests == (("question-alpha",) if only else ("question-beta",))
        assert plan.lost == (("label2",) if only else ("label1",))
        assert plan.base == book.verify()
        assert plan.origin == book.review(plan.prior).addresses["training_predict"].version
        peer = m.edit(book).explain("right")
    with Life(db, **args) as book:
        log = []
        candidate = refit(book, plan, log)
        assert len(log) == len(log[0]) == 1
        assert log[0][0].source == plan.observations[0]
        assert candidate.change.changed == ("joint", "predict")
        assert candidate.change.retained == ("frozen",)
        with pytest.raises(Conflict):
            candidate.publish("refit")
        with pytest.raises(ValueError, match="exercise"):
            candidate.check(b"partial", lambda w: (w.run(m.Q), {"ok": True})[1])
        candidate.check(b"negative", lambda w: dict(m.review(w), ok=False))
        with pytest.raises(Conflict):
            candidate.publish("refit")
        assert book.head() == plan.base
        active = m.approve(candidate, "refit")
        assert candidate.publish("refit").repeated
        with pytest.raises(Conflict):
            refit(book, plan, [])
    with Life(db, **args) as book:
        assert book.verify() == active
        decision = book.learning_decision(active, image=plan.image)
        assert decision.observations == plan.observations
        assert decision.before == plan.producer and decision.after != plan.producer
        assert decision.reason == "bad reading" and decision.recovered_from == plan.prior
        assert decision.lost == plan.lost and decision.retention is None
        d = m.edit(book)
        assert d.pending() == {} and d.explain("right") == peer
        d.observe("inA", m.B, source="fresh")
        d.run(m.P)
        assert torch.equal(d.read("left"), m.B + (2 if only else 1))
        with pytest.raises(Conflict):
            m.teach(book, m.fit([]))
        d.cancel()
        d = m.edit(book)
        d.revoke(plan.observations[0])
        stop = d.commit("expire").stamp
        with pytest.raises(Conflict):
            book.plan_rebuild(stop, image=plan.image, region="predict", prior=active)


@pytest.mark.parametrize(
    "case",
    [
        {"owner": "other"},
        {"origin": "0" * 64},
        {"image": "0" * 64},
        {"region": "joint"},
        {"producer": "0" * 64},
        {"observations": ("label1",)},
        {"observations": ("label2", "outcome")},
        {"observations": ()},
        {"lost": ()},
        {"requests": ("question-beta", "question-third")},
        {"prior": Stamp(0, "0" * 64)},
        {"base": Stamp(42, "0" * 64)},
    ],
)
def test_unauthorized_rebuild(tmp_path, case):
    with m.system(tmp_path) as book:
        plan = setup(book)
        log = []
        with pytest.raises(Conflict):
            refit(book, replace(plan, **case), log)
        assert not log and book.verify() == plan.base


def test_candidate_loses_race(tmp_path):
    with m.system(tmp_path) as book:
        plan = setup(book)
        proposal = refit(book, plan, [])
        proposal.check(b"review", m.review)
        d = m.edit(book)
        d.observe("inB", m.A, source="news")
        latest = d.commit("other").stamp
        with pytest.raises(Conflict):
            proposal.publish("refit")
        assert book.lookup("refit") is None and book.verify() == latest
        with pytest.raises(Conflict):
            book.plan_rebuild(latest, image=plan.image, region="predict", prior=plan.base)


def test_no_implicit_permission(tmp_path):
    with m.system(tmp_path) as book:
        plan = setup(book)
        with pytest.raises(ValueError):
            book.rebuild(plan, drivers=m.HOST, learner=None, reason="withdrawal")
        with pytest.raises(ValueError):
            book.rebuild(plan, drivers=m.HOST, learner=m.fit([]), reason="")
        keep = Learner.bind("keep", b"keep", lambda ctx, rows: Retain("unchanged"))
        with pytest.raises(Conflict):
            book.rebuild(plan, drivers=m.HOST, learner=keep, reason="withdrawal")

        def guarded(ctx, rows):
            assert ctx.personal is None
            assert [item.source for item in rows] == ["label2"]
            return m.fit([]).update(ctx, rows)

        proposal = book.rebuild(
            plan, drivers=m.HOST, learner=Learner.bind("clean", b"clean", guarded), reason="ok"
        )
        assert proposal.retention is None
        assert book.head() == plan.base


def test_mixed_transaction(tmp_path):
    with m.system(tmp_path) as book:
        image = m.begin(book)
        trained = m.approve(m.learn_two(book, []), "trained")
        d = m.edit(book)
        d.observe("inB", m.A, source="third")
        d.revoke("label1")
        head = d.commit("combined").stamp
        with pytest.raises(Conflict):
            book.plan_rebuild(head, image=image, region="predict", prior=trained)


def test_version_dependent_response(tmp_path):
    with m.system(tmp_path) as book:
        image = m.begin(book)
        m.approve(m.learn_two(book, []), "initial")
        for key in ("new", "extra"):
            q = m.ask(book, m.A, key)
            d = m.edit(book)
            d.feedback(q.stamp, m.A + 3, source=f"after-{key}")
            d.commit("accepted-" + key)
        prior = m.approve(m.teach(book, m.fit([])), "updated")
        d = m.edit(book)
        d.revoke("after-extra")
        current = d.commit("stop").stamp
        # The surviving 'after-new' was issued by a learned producer.
        with pytest.raises(Conflict, match="different producer"):
            book.plan_rebuild(current, image=image, region="predict", prior=prior)
        assert book.verify() == current
