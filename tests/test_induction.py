"""Proof of a bounded order decision and an interruptible real execution."""

from dataclasses import replace
from itertools import product

import pytest
import torch

from ipom import (
    Access,
    Call,
    Change,
    Conflict,
    Driver,
    Execution,
    Kernel,
    Learner,
    Life,
    Package,
    ProgramStudy,
    Region,
    RuntimePolicy,
    Schema,
    SystemImage,
    Unresolved,
    decode,
)

X = Schema("position", 1, "relative", "panel")
U = Schema("control", 1, "relative", "control")
OPS = ("raiseBy", "scaleBy")
OWNER = "composition"
ISSUE = Call(OWNER, {"start": "x", "first": "a", "second": "b"}, {"forecast": "guess"})
STUDY = ProgramStudy(
    "start",
    ("first", "second"),
    ("mid", "final"),
    tuple(product(OPS, repeat=2)),
    max_loss=0.0,
    min_margin=0.01,
    budget=16,
)


def t(x):
    return torch.tensor([[float(x)]], dtype=torch.double)


def factory(ctx):
    def call(inputs, state):
        name = ctx.specification.name
        if name == OWNER:
            return Change({"forecast": inputs["start"]})
        op = torch.add if name == OPS[0] else torch.mul
        return Change({"value": op(inputs["value"], inputs["action"])})

    return call


DRIVER = Driver.bind("host", b"Arithmetic revision 1", factory)


def app(memory="delta-v1", revision="initial", limit=3):
    parts = [Package.kernel(Kernel(2, seed=13, dtype=torch.double), "1")]
    for name in OPS:
        spec = Region(name, "1", {"value": X, "action": U}, {"value": X})
        parts.append(DRIVER.package(spec, name, assets=("kernel",)))
    plan = Region(OWNER, "1", {"start": X, "first": U, "second": U}, {"forecast": X}, requires=OPS)
    parts.append(DRIVER.package(plan, None))
    ports = {
        "x": Access("input", X, (*OPS, OWNER), observed=True),
        "a": Access("controlA", U, (*OPS, OWNER), observed=True),
        "b": Access("controlB", U, (*OPS, OWNER), observed=True),
        "guess": Access("forecast", X, writers=(OWNER,)),
        "mid": Access("first", X, OPS, OPS),
        "final": Access("second", X, writers=OPS),
        "unused": Access("independent", X, observed=True),
    }
    return SystemImage.create(
        "lab", revision, parts, ports, policy=RuntimePolicy(memory=memory, capacity=limit)
    )


def install(book, image):
    def review(d):
        observe(d, (1, 2, 3), "trial")
        d.run(ISSUE)
        for part in OPS:
            d.run(Call(part, {"value": "x", "action": "a"}, {"value": "mid"}))
        return dict(finite=bool(d.read("mid").isfinite().all()))

    proposal = book.stage(book.head(), image, [DRIVER])
    proposal.check(b"initial", review)
    proposal.publish("activate")


def observe(d, values, source):
    for k, value in zip(("x", "a", "b"), values, strict=True):
        d.observe(k, t(value), source=source + k)


def start(d):
    return d.begin_program(OWNER, "x", ("a", "b"), ("mid", "final"))


def certify(d):
    observe(d, (2, 4, 5), "shadow")
    start(d)
    while d.execution:
        d.advance_program()
    return dict(right=torch.equal(d.read("final"), t(30)))


def edit(book, image, driver=DRIVER):
    return book.edit(book.head(), image=image.digest, drivers=[driver])


def prepare(book, image, answer=(15, 8)):
    install(book, image)
    requests = []
    for tag, example in zip(("one", "two"), [(2, 3, 3), (1, 3, 2)], strict=True):
        draft = edit(book, image)
        observe(draft, example, tag)
        draft.run(ISSUE)
        requests.append(draft.commit(tag, release="guess", feedback_delay=0).stamp)
    note = edit(book, image)
    for i in (1, 0):
        note.feedback(requests[i], t(answer[i]), source=f"meter{i}")
    note.commit("feedback")


def adapt(book, image, study=STUDY, driver=DRIVER):
    return book.acquire(
        book.head(), image=image.digest, drivers=[driver], region=OWNER, learner=study
    )


def train(book, image):
    prepare(book, image)
    update = adapt(book, image)
    assert update.check(b"fit", certify) == dict(right=True)
    assert update.change.changed == (OWNER,)
    update.publish("active")


def fresh(book, image):
    draft = edit(book, image)
    observe(draft, (4, 5, 6), "live")
    draft.observe("unused", t(7), source="background")
    return draft


@pytest.mark.parametrize("memory", ["journal-v1", "delta-v1"])
@pytest.mark.parametrize("pause", [0, 1, 2])
def test_resume(tmp_path, memory, pause):
    cfg = dict(owner="person", application="lab", memory=memory)
    path = tmp_path / "book.db"
    image = app(memory)
    with Life(path, **cfg, create=True) as book:
        train(book, image)
        d = fresh(book, image)
        assert d.program(OWNER).program.steps == OPS
        assert d.program(OWNER).program.support == ("meter0", "meter1")
        assert d.program(OWNER).margin >= STUDY.min_margin
        with pytest.raises(Conflict):
            d.run(ISSUE)
        intent = start(d)
        assert intent.remaining == 2
        for _ in range(pause):
            d.advance_program()
        if pause < 2:
            assert d.execution.remaining == 2 - pause
        else:
            assert d.execution is None
        commit = d.commit("pause", release="final" if pause == 2 else None)
        assert commit.repeated is False
        assert d.commit("pause", release="final" if pause == 2 else None).response is None
    with Life(path, **cfg) as book:
        assert book.verify() == commit.stamp
        d = edit(book, image)
        if pause == 1:
            assert d.execution == replace(intent, completed=1)
            assert torch.equal(d.read("mid"), t(9))
        while d.execution:
            d.advance_program()
        assert d.clocks() == {"raiseBy": 1, "scaleBy": 1, "composition": 0}
        assert torch.equal(d.read("unused"), t(7))
        assert torch.equal(d.read("final"), t(54))
        assert d.explain("final").sources == {"livex", "livea", "liveb", "meter0", "meter1"}
        assert dict(d.explain("final").mechanisms) == d.versions()
        if pause < 2:
            commit = d.commit("ready", release="final")
        assert torch.equal(decode(commit.response)["value"], t(54))
        withdrawal = edit(book, image)
        assert set(withdrawal.revoke("meter0")) == {"mid", "final"}
        withdrawal.commit("withdraw")
        last = edit(book, image)
        assert last.versions().keys() == set(OPS)
        with pytest.raises(Conflict):
            start(last)
        assert book.verify().generation == commit.stamp.generation + 1


@pytest.mark.parametrize(
    "operation",
    [
        "stage",
        "learn",
        "run",
        "revoke",
        "observe",
        "release",
        "begin",
        "feedback",
        "dismiss",
    ],
)
def test_requires_explicit_interrupt(tmp_path, operation):
    image = app()
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        train(book, image)
        d = fresh(book, image)
        start(d)
        d.advance_program()
        if operation == "release":
            with pytest.raises(Conflict):
                d.commit("early", release="mid")
        pos = d.commit("cut").stamp
        d = edit(book, image)
        ops = {
            "stage": lambda: book.stage(pos, app(revision="2"), [DRIVER], replaces=image.digest),
            "learn": lambda: adapt(book, image),
            "run": lambda: d.run(ISSUE),
            "feedback": lambda: d.feedback(pos, t(0), source="wrong"),
            "dismiss": lambda: d.dismiss("absent"),
            "revoke": lambda: d.revoke("meter0"),
            "observe": lambda: d.observe("x", t(2), source="new"),
            "begin": lambda: start(d),
        }
        if operation in ops:
            with pytest.raises(Conflict):
                ops[operation]()
        assert d.interrupt_program("new observation") == ("mid",)
        assert d.execution is None and "mid" not in d.addresses()
        assert torch.equal(d.read("unused"), t(7))
        d.observe("x", t(2), source="new")
        d.commit("cancel")
        with pytest.raises(Conflict):
            edit(book, image).advance_program()


@pytest.mark.parametrize("case", ["budget", "margin", "loss", "tie", "roles", "addresses", "alias"])
def test_abstention(tmp_path, case):
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        image = app()
        # For these two examples, the two closest orders are exactly tied.
        answer = (4, 0) if case == "loss" else (12, 6.5) if case == "tie" else (15, 8)
        prepare(book, image, answer)
        old = book.head()
        change = {
            "budget": dict(budget=15),
            "margin": dict(min_margin=1000.0),
            "tie": dict(max_loss=1000.0, min_margin=0.0),
            "roles": dict(actions=("first", "other")),
            "addresses": dict(outputs=("mid", "unused")),
            "alias": dict(outputs=("x", "mid")),
        }.get(case, {})
        failure = {
            "addresses": PermissionError,
            "roles": ValueError,
            "alias": ValueError,
            "loss": Unresolved,
            "tie": Unresolved,
            "margin": Unresolved,
        }.get(case, Conflict)
        with pytest.raises(failure) as error:
            adapt(book, image, replace(STUDY, **change))
        if case == "tie":
            assert error.value.assessment.margin == 0.0
        assert book.head() == old
        assert edit(book, image).pending() == {"one": True, "two": True}


@pytest.mark.parametrize(
    "field,value",
    [
        ("actions", ()),
        ("outputs", ("x",)),
        ("initial", "second"),
        ("outputs", ("a", "a")),
        ("actions", ("x", "x")),
        ("budget", 1.5),
        ("budget", True),
        ("budget", 0),
        ("budget", 2**63),
        ("max_loss", -1.0),
        ("min_margin", float("nan")),
        ("min_margin", True),
        ("candidates", (OPS, OPS)),
        ("candidates", (OPS,)),
        ("candidates", (OPS, ("wrong",))),
        ("candidates", [OPS, ("wrong", "order")]),
    ],
)
def test_invalid_study(field, value):
    with pytest.raises(ValueError):
        replace(STUDY, **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("actions", ()),
        ("outputs", ("a", "result")),
        ("outputs", ("x", "z")),
        ("started", 0),
        ("completed", 2),
        ("completed", False),
        ("completed", -1),
    ],
)
def test_invalid_position(field, value):
    pos = Execution(OWNER, "x", ("a", "b"), ("mid", "final"), 2)
    with pytest.raises(ValueError):
        replace(pos, **{field: value})


@pytest.mark.parametrize("change", [0, 1, -5])
def test_imagination_without_emission(tmp_path, change):
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        image = app()
        train(book, image)
        real = fresh(book, image)
        clocks = real.clocks()
        shadow = real.imagine_program(
            "scenario", OWNER, "x", ("a", "b"), ("mid", "final"), a=t(change)
        )
        assert torch.equal(shadow.read("final"), t((4 + change) * 6))
        assert shadow.explain("final").origin == "imagined"
        assert dict(shadow.explain("final").mechanisms) == real.versions()
        assert "final" not in real.addresses() and real.execution is None
        assert real.clocks() == clocks
        with pytest.raises(Conflict):
            shadow.run(ISSUE)
        start(real)
        with pytest.raises(RuntimeError):
            shadow.read("final")


def test_failed_step_does_not_charge_a_completed_step(tmp_path):
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        image = app()
        train(book, image)
        d = fresh(book, image)
        start(d)
        d.advance_program()
        d.commit("ready")

        def fail(ctx):
            if ctx.specification.name == OPS[1]:

                def broken(inputs, state):
                    raise ArithmeticError("simulated interruption")

                return broken
            return factory(ctx)

        # The host is trusted. Inject a fault with a matching register entry.
        job = edit(book, image, replace(DRIVER, build=fail))
        cut = job.execution
        old = job.clocks()
        with pytest.raises(ArithmeticError):
            job.advance_program()
        assert (
            job.execution == cut
            and job.clocks() == old
            and job.addresses() == edit(book, image).addresses()
        )
        job.cancel()
        resumed = edit(book, image)
        resumed.advance_program()
        assert torch.equal(resumed.read("final"), t(54))


def test_partial_validation_cannot_publish(tmp_path):
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        image = app()
        prepare(book, image)
        proposal = adapt(book, image)

        def incomplete(job):
            start(job)
            job.advance_program()
            return {"partial": True}

        with pytest.raises(Conflict):
            proposal.check(b"partial", incomplete)
        with pytest.raises(Conflict):
            proposal.publish("unreviewed")
        with pytest.raises(ValueError):
            adapt(book, image, Learner.bind("ipom-order-v1", b"forged", lambda c, e: None))


def test_stale_suffix(tmp_path):
    with Life(tmp_path / "data", owner="person", application="lab", create=True) as book:
        image = app()
        train(book, image)
        job = fresh(book, image)
        start(job)
        job.advance_program()
        job.commit("cut")
        a, b = edit(book, image), edit(book, image)
        a.advance_program()
        b.interrupt_program("changed observation")
        b.revoke("onex")
        head = b.commit("stop").stamp
        with pytest.raises(Conflict):
            a.commit("tooLate", release="final")
        assert book.lookup("tooLate") is None and book.verify() == head
        assert set(edit(book, image).versions()) == set(OPS)
