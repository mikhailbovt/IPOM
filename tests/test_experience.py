"""Delayed outcomes, scope isolation, interrupted work and evidence withdrawal."""

import pytest
import torch

from ipom import (
    Access,
    Call,
    Change,
    Conflict,
    Driver,
    Kernel,
    Learner,
    LearningDecision,
    Life,
    Package,
    Personal,
    Region,
    Retain,
    Schema,
    SystemImage,
    decode,
)

X = Schema("raw", 2, "unit", "device")
Y = Schema("prediction", 2, "unit", "output")
Z = Schema("joint", 2, "unit", "shared")
P = Call("predict", {"x": "inA"}, {"result": "left"})
Q = Call("frozen", {"x": "inB"}, {"result": "right"})
M = Call("joint", {"a": "left", "b": "right"}, {"out": "sum"})
A = torch.tensor([[1.0, -0.5]], dtype=torch.double)
B = torch.tensor([[-0.125, 0.25]], dtype=torch.double)


def factory(ctx):
    if ctx.specification.name == "joint":
        return lambda x, h: Change({"out": x["a"] - x["b"]})
    bias = ctx.personal.parameters if ctx.personal else ctx.parameters
    return lambda x, h: Change({"result": x["x"] + bias})


HOST = [Driver.bind("app", b"meter implementation", factory)]


def application(rev="1", offset=0.0):
    static = Package.kernel(Kernel(2, dtype=torch.double), "v1")
    parts = [static]
    for name in ("predict", "frozen"):
        r = Region(name, "r1", {"x": X}, {"result": Y})
        parts.append(HOST[0].package(r, offset if name == "predict" else 1.0, assets=("kernel",)))
    join = Region("joint", "r1", {"a": Y, "b": Y}, {"out": Z}, requires=("predict", "frozen"))
    ports = {
        "inA": Access("one", X, ("predict",), observed=True),
        "inB": Access("two", X, ("frozen",), observed=True),
        "left": Access("left", Y, ("joint",), ("predict",)),
        "right": Access("right", Y, ("joint",), ("frozen",)),
        "sum": Access("total", Z, writers=("joint",)),
    }
    return SystemImage.create("line", rev, [*parts, HOST[0].package(join, {})], ports)


def review(job):
    job.observe("inA", A, source="temporary-A")
    job.observe("inB", B, source="temporary-B")
    job.run(P, Q)
    job.run(M)
    return {"finite": bool(job.read("sum").isfinite().all())}


def fit(traces):
    def update(ctx, examples):
        traces.append(examples)
        total = sum((item.target - item.inputs["x"]) for item in examples)
        n = len(examples)
        if ctx.personal:
            total += ctx.personal.parameters * ctx.personal.optimizer
            n += ctx.personal.optimizer
        return Personal(parameters=total / n, optimizer=n, associative=examples[-1].target)

    return Learner.bind("average", b"local offset mean", update)


def approve(c, name):
    c.check(b"review", review)
    return c.publish(name).stamp


def begin(book):
    image = application()
    approve(book.stage(book.head(), image, HOST), "start")
    return image.digest


def edit(book):
    return book.edit(book.head(), image=application().digest, drivers=HOST)


def ask(book, x, key, delay=0):
    d = edit(book)
    d.observe("inA", x, source=key)
    if "inB" not in d.addresses():
        d.observe("inB", B, source="control")
        d.run(Q)
    d.run(P)
    d.run(M)
    return d.commit("question-" + key, release="left", feedback_delay=delay)


def teach(book, update):
    return book.acquire(
        book.head(), image=application().digest, drivers=HOST, region="predict", learner=update
    )


def learn_two(book, log):
    first = ask(book, A, "alpha", delay=1)
    second = ask(book, B, "beta")
    actual = edit(book)
    actual.feedback(second.stamp, B + 1, source="label2")
    actual.feedback(first.stamp, A + 2, source="label1")
    actual.commit("observations")
    return teach(book, fit(log))


def system(tmp_path, name="one", create=True):
    return Life(tmp_path / name, owner="client", application="line", create=create)


def test_learning_over_a_reused_input(tmp_path):
    log = []
    with system(tmp_path) as book:
        begin(book)
        first = ask(book, A, "first", 1)
        assert torch.equal(decode(first.response)["value"], A)
        too_soon = edit(book)
        with pytest.raises(Conflict):
            too_soon.feedback(first.stamp, A, source="premature")
        second = ask(book, B, "second")
        original = book.review(second.stamp)
        current = edit(book)
        assert current.pending() == {"question-first": False, "question-second": False}
        current.feedback(second.stamp, B + 2, source="late-2")
        record = current.commit("grade-2").stamp
        with pytest.raises(Conflict):
            teach(book, fit(log))
        assert not log and book.verify() == record
    with system(tmp_path, create=False) as book:
        work = edit(book)
        assert work.pending() == {"question-first": False, "question-second": True}
        assert torch.equal(work.read("inA"), B)
        work.feedback(first.stamp, A + 4, source="late-1")
        work.commit("grade-1")
        old = edit(book)
        proposal = teach(book, fit(log))
        (seen,) = log
        a, b = seen
        assert (a.issued, a.eligible, a.received) == (2, 3, 5)
        assert b.received == 4
        assert torch.equal(a.inputs["x"], A) and torch.equal(b.inputs["x"], B)
        assert torch.equal(a.prediction, A) and torch.equal(a.target, A + 4)
        assert a.field == b.field == "result"
        assert proposal.change.changed == ("joint", "predict")
        assert proposal.change.removed == ("left", "sum")
        assert proposal.change.current == proposal.change.previous
        before = old.versions()
        approved = approve(proposal, "accept")
        assert proposal.publish("accept").repeated
        new = book.review(approved)
        assert "training_predict" in new.addresses
        assert original.addresses["slot_right"] == new.addresses["slot_right"]
        assert original.addresses["system"] == new.addresses["system"]
        old.run(P)
        with pytest.raises(Conflict):
            old.commit("stale", release="left")
        current = edit(book)
        assert {k for k, v in current.versions().items() if v != before[k]} == {"joint", "predict"}
        assert current.pending() == {}
        current.run(P)
        assert torch.equal(current.read("left"), B + 3)
        assert current.explain("left").sources == {"second", "late-1", "late-2"}
        with pytest.raises(Conflict):
            current.feedback(first.stamp, A, source="again")
        with pytest.raises(Conflict):
            teach(book, fit(log))
        next_issue = ask(book, B, "third")
        x = edit(book)
        x.feedback(next_issue.stamp, B - 3, source="correction")
        x.commit("grade-3")
        approve(teach(book, fit(log)), "second-update")
    with system(tmp_path, create=False) as book:
        curr = edit(book)
        curr.run(P)
        assert torch.equal(curr.read("left"), B + 1)
        assert curr.explain("left").sources == {"late-1", "late-2", "correction", "third"}
        assert book.verify() == book.head()


@pytest.mark.parametrize("what", ["alpha", "beta", "label1", "label2"])
def test_withdraw_training_evidence_and_review_reset(tmp_path, what):
    with system(tmp_path) as book:
        begin(book)
        approve(learn_two(book, []), "fit")
        now = edit(book)
        now.run(P)
        now.run(M)
        assert torch.equal(now.read("left"), B + 1.5)
        assert set(now.revoke(what)) >= {"sum", "left"}
        stamp = now.commit("dispute").stamp
        assert "training_predict" not in book.review(stamp).addresses
    with system(tmp_path, create=False) as book:
        subject = edit(book)
        assert subject.versions().keys() == {"frozen"}
        assert torch.equal(subject.read("right"), B + 1)
        with pytest.raises(KeyError):
            subject.run(P)
        with pytest.raises(Conflict):
            book.stage(stamp, application("new"), HOST, replaces=application().digest)
        c = book.stage(
            stamp, application("new"), HOST, replaces=application().digest, discard=("predict",)
        )
        restored = approve(c, "explicit-reset")
        clean = book.edit(restored, image=application("new").digest, drivers=HOST)
        clean.observe("inA", A, source="new input")
        clean.run(P)
        assert torch.equal(clean.read("left"), A)
        assert book.verify() == restored


@pytest.mark.parametrize(
    "bad", ["later", "foreign", "repeat", "shape", "dtype", "type", "source", "unknown"]
)
def test_illegal_teaching(tmp_path, bad):
    with system(tmp_path) as b, system(tmp_path, "two") as peer:
        begin(b)
        begin(peer)
        phase = ask(b, A, "alpha", delay=int(bad == "later")).stamp
        same = ask(peer, A, "alpha").stamp
        data = edit(b)
        if bad == "repeat":
            data.feedback(phase, A, source="actual")
        if bad == "unknown":
            data.dismiss("question-alpha")
        identifier = same if bad == "foreign" else "name" if bad == "type" else phase
        value = A.float() if bad == "dtype" else A[:, :1] if bad == "shape" else A
        with pytest.raises((ValueError, Conflict)):
            data.feedback(identifier, value, source="alpha" if bad == "source" else "again")
        assert b.verify() == phase


@pytest.mark.parametrize("delay", [-1, 1.2, True, 2**63, "later"])
def test_invalid_horizon(tmp_path, delay):
    with system(tmp_path) as b:
        begin(b)
        old = b.head()
        with pytest.raises(ValueError):
            ask(b, A, "alpha", delay)
        assert old == b.verify()


@pytest.mark.parametrize("after_label", [False, True])
def test_predictions_block_replacement(tmp_path, after_label):
    with system(tmp_path) as b:
        original = begin(b)
        prompt = ask(b, A, "alpha")
        if after_label:
            d = edit(b)
            d.feedback(prompt.stamp, A, source="measurement")
            d.commit("result")
        with pytest.raises(Conflict):
            b.stage(b.head(), application("different", offset=2.0), HOST, replaces=original)
        e = edit(b)
        e.dismiss("question-alpha")
        mark = e.commit("close").stamp
        proposal = b.stage(mark, application("different", offset=2.0), HOST, replaces=original)
        approve(proposal, "install")


@pytest.mark.parametrize("feature", ["parameters", "optimizer", "associative", "programs"])
def test_private_parts(feature):
    raw = Personal(**{feature: {"a": A}}).to_bytes()
    original = Personal.restore(raw)
    getattr(original, feature)["a"].zero_()
    assert torch.equal(getattr(Personal.restore(raw), feature)["a"], A)
    with pytest.raises(ValueError):
        Personal.restore(raw[:-1])
    with pytest.raises(ValueError):
        Personal().to_bytes()


@pytest.mark.parametrize("bad", ["admission", "fit", "wrong", "empty"])
def test_failed_update_is_private(tmp_path, bad):
    with system(tmp_path) as b:
        begin(b)
        proposal = learn_two(b, [])
        snap = b.head()
        if bad == "admission":
            with pytest.raises(Conflict):
                proposal.publish("unreviewed")
        else:
            value = {"fit": 1, "wrong": {}, "empty": Personal()}[bad]
            with pytest.raises(ValueError):
                teach(b, Learner.bind("bad", b"v1", lambda ctx, examples: value))
        assert b.head() == snap
        assert all(edit(b).pending().values())
        approve(proposal, "accept")
        assert b.verify() == b.head()


def test_downstream_can_only_receive_direct_data(tmp_path):
    with system(tmp_path) as b:
        begin(b)
        ask(b, A, "alpha", delay=None)
        d = edit(b)
        d.run(M)
        with pytest.raises(Conflict):
            d.commit("issue", release="sum", feedback_delay=0)
        assert not edit(b).pending()
        d.commit("issue", release="sum")
        with pytest.raises(Conflict):
            d.commit("issue", release="sum", feedback_delay=1)


def test_revoke_before_label(tmp_path):
    with system(tmp_path) as b:
        begin(b)
        first = ask(b, A, "x").stamp
        ask(b, B, "y")
        e = edit(b)
        e.revoke("x")
        assert e.pending() == {"question-y": False}
        with pytest.raises(Conflict):
            e.feedback(first, A, source="invalid")
        e.commit("withdraw")


def test_rolled_back_input_and_actor_isolation(tmp_path):
    with system(tmp_path) as b:
        key = begin(b)
        approve(learn_two(b, []), "trained")
        new = application("r2")
        with pytest.raises(Conflict):
            b.stage(b.head(), application("r2", offset=1.0), HOST, replaces=key)
        at = approve(b.stage(b.head(), new, HOST, replaces=key), "keep")
        active = b.edit(at, image=new.digest, drivers=HOST)
        active.run(P)
        assert torch.equal(active.read("left"), B + 1.5)
        clean = new.session("second", HOST)
        clean.observe("inA", B, source="same observation")
        clean.run(P)
        assert torch.equal(clean.read("left"), B)


def keep_rule():
    def assess(ctx, examples):
        assert len(examples) == 2
        assert all(torch.equal(x.target, x.prediction) for x in examples)
        # Both input and outcome are private copies.
        examples[0].target.zero_()
        examples[1].inputs["x"].add_(1)
        return Retain("measurements agree")

    return Learner.bind("assess", b"exact equality on both", assess)


def assessed(book, initialized):
    if initialized:
        approve(learn_two(book, []), "taught")
    one = ask(book, A, "first", delay=1)
    two = ask(book, B, "second")
    d = edit(book)
    d.feedback(two.stamp, decode(two.response)["value"], source="two")
    d.feedback(one.stamp, decode(one.response)["value"], source="one")
    d.commit("evidence")


def propose(book, permission=True):
    return book.acquire(
        book.head(),
        image=application().digest,
        drivers=HOST,
        region="predict",
        learner=keep_rule(),
        allow_retention=permission,
    )


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("prepared", [False, True])
def test_keep_leaves_active_behavior_intact(tmp_path, initialized, prepared):
    options = dict(owner="operator", application="line", prepared=prepared)
    file = tmp_path / "private.db"
    with Life(file, create=True, **options) as book:
        digest = begin(book)
        assert book.learning_decision(book.head(), image=digest) is None
        assessed(book, initialized)
        before = book.head()
        if initialized:
            changed = book.learning_decision(before, image=digest)
            assert isinstance(changed, LearningDecision)
            assert changed.before != changed.after and changed.retention is None
        a = edit(book)
        clocks, versions = a.clocks(), a.versions()
        cache = {k: (a.read(k), a.explain(k)) for k in a.addresses()}
        with pytest.raises(Conflict):
            propose(book, False)
        with pytest.raises(Conflict):
            teach(book, keep_rule())
        candidate = propose(book)
        assert candidate.retention == Retain("measurements agree")
        assert candidate.change.changed == candidate.change.removed == candidate.change.reset == ()
        assert len(a.pending()) == 2 and book.head() == before
        with pytest.raises(Conflict):
            candidate.publish("silent")

        def avoid_target(w):
            w.run(Q)
            return {"other": True}

        with pytest.raises(ValueError):
            candidate.check(b"insufficient", avoid_target)
        with pytest.raises(Conflict):
            candidate.publish("insufficient")

        def negative(w):
            w.run(P)
            return {"test": False}

        candidate.check(b"negative", negative)
        with pytest.raises(Conflict):
            candidate.publish("not-approved")
        head = approve(candidate, "retained")
        ack = candidate.publish("retained")
        assert ack.repeated and ack.stamp == head and ack.response is None
        with pytest.raises(Conflict):
            candidate.publish("retry")
        with pytest.raises(Conflict):
            book.learning_decision(before, image=digest)

    with Life(file, **options) as book:
        assert book.verify() == head
        result = book.learning_decision(head, image=digest)
        assert result == LearningDecision(
            "predict",
            keep_rule().name,
            keep_rule().digest,
            versions["predict"],
            versions["predict"],
            ("question-first", "question-second"),
            ("one", "two"),
            Retain("measurements agree"),
        )
        d = edit(book)
        assert d.pending() == {} and d.clocks() == clocks and d.versions() == versions
        assert d.revision == a.revision + 1
        assert set(d.addresses()) == set(cache)
        for k, (value, line) in cache.items():
            assert torch.equal(d.read(k), value) and d.explain(k) == line
        with pytest.raises(Conflict):
            propose(book)
        assert d.revoke("one") == ()
        d.commit("reject-not-support")
        intact = edit(book)
        assert intact.versions() == versions and intact.clocks() == clocks
        assert torch.equal(intact.read("left"), cache["left"][0])
        if initialized:
            assert set(intact.revoke("label1")) == {"left", "sum"}
            intact.commit("retire-actual-support")
            assert "predict" not in edit(book).versions()
            assert torch.equal(edit(book).read("right"), cache["right"][0])


def test_conflicting_retention(tmp_path):
    with system(tmp_path) as book:
        begin(book)
        assessed(book, False)
        stale = propose(book)
        stale.check(b"check", review)
        competing = edit(book)
        competing.dismiss("question-second")
        active = competing.commit("competing").stamp
        with pytest.raises(Conflict):
            stale.publish("stay")
        assert book.verify() == active
        assert book.lookup("stay") is None
        assert edit(book).pending() == {"question-first": True}


@pytest.mark.parametrize("bad", [0, 1, "yes", None, {}, ()])
def test_strict_opt_in(tmp_path, bad):
    with system(tmp_path) as book:
        begin(book)
        with pytest.raises(ValueError):
            propose(book, bad)


@pytest.mark.parametrize("reason", [None, "", "x" * 257, "\n", False, 7])
def test_invalid_retention(reason):
    with pytest.raises(ValueError):
        Retain(reason)
