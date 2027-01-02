from dataclasses import replace

import pytest
import torch

from ipom import Access, Call, Change, Region, Schema, Session

Q = Schema("temperature", 1, "K", "local")
V = torch.tensor([[2.0]], dtype=torch.float64)
BASE = Region("meter", "one", {"signal": Q}, {"result": Q})
REPORT = Region("report", "one", {"signal": Q}, {"result": Q})
M = Call("meter", {"signal": "start"}, {"result": "middle"})
R = Call("report", {"signal": "middle"}, {"result": "finish"})
SIDE = Call("guard", {"signal": "other"}, {"result": "kept"})


def plus(inputs, state):
    return Change({"result": inputs["signal"] + 1.0})


def life(capacity=5, **changes):
    ports = dict(
        start=Access("first", Q, ("meter",), observed=True),
        middle=Access("first", Q, ("report",), ("meter", "guard")),
        finish=Access("first", Q, ("guard",), ("report",)),
        other=Access("second", Q, ("guard",), observed=True),
        kept=Access("second", Q, (), ("guard",)),
    )
    ports.update(changes)
    session = Session("eva", ports, capacity=capacity)
    session.observe("start", V, source="first")
    session.observe("other", V, source="second")
    session.cite("history")
    session.install(replace(BASE, support=("history",)), plus)
    session.install(REPORT, plus)
    session.install(replace(BASE, name="guard"), plus)
    return session


def test_immutable_snapshot_and_descendant_lineage():
    s = life()
    offer = s.prepare((M, SIDE))
    proposal = offer.preview("middle")
    proposal.zero_()
    assert "middle" not in s.addresses()
    result = offer.commit()
    assert result.writes == ("kept", "middle")
    assert result.reads == (("other", 2), ("start", 1))
    with pytest.raises(RuntimeError):
        offer.commit()
    with pytest.raises(RuntimeError):
        offer.preview("middle")
    s.run(R)
    s.read("finish").add_(4.0)
    assert torch.equal(s.read("finish"), V + 2)
    info = s.explain("finish")
    assert info.sources == {"history", "first"}
    assert info.mechanisms == {("meter", "one"), ("report", "one")}
    assert info.ancestors == {("middle", result.revision), ("start", 1)}
    assert s.observe("start", V + 4, source="third") == ("finish", "middle")
    assert s.addresses() == ("kept", "other", "start")
    assert torch.equal(s.read("kept"), V + 1)


@pytest.mark.parametrize("how", ["replace", "retire", "source", "observation", "newvalue"])
def test_drops_only_real_descendants(how):
    s = life()
    s.run(M, SIDE)
    s.run(R)
    before = s.explain("kept")
    alternative = s.imagine("left")
    offer = s.prepare([SIDE])
    if how == "replace":
        s.install(replace(BASE, version="two"), plus, replaces="one")
    elif how == "retire":
        s.retire("meter")
    elif how == "source":
        s.revoke("history")
    elif how == "observation":
        s.revoke("first")
    else:
        s.run(M)
    with pytest.raises(KeyError):
        s.read("finish")
    with pytest.raises(RuntimeError):
        alternative.read("finish")
    with pytest.raises(RuntimeError):
        offer.commit()
    assert s.explain("kept") == before
    assert ("middle" in s.addresses()) == (how == "newvalue")


def test_branches_cannot_publish_or_consume_other_proposals():
    s = life()
    s.run(M, SIDE)
    s.run(R)
    before = s.revision
    left, right = s.imagine("left", start=V + 1.0), s.imagine("right")
    assert "finish" not in left.addresses()
    assert torch.equal(right.read("finish"), V + 2)
    offer = left.prepare([M])
    for other in (s, right):
        with pytest.raises(ValueError):
            other.commit(offer)
    offer.commit()
    left.run(R)
    assert torch.equal(left.read("finish"), V + 3)
    assert left.explain("finish").origin == "imagined"
    for fn in (
        lambda: left.observe("start", V, source="old"),
        lambda: left.imagine("child"),
        lambda: left.install(BASE, plus),
        lambda: left.cite("third"),
        lambda: left.revoke("first"),
        lambda: left.retire("report"),
    ):
        with pytest.raises(RuntimeError):
            fn()
    left.cancel()
    with pytest.raises(RuntimeError):
        left.read("kept")
    assert torch.equal(s.read("finish"), V + 2)
    assert s.revision == before
    with pytest.raises(RuntimeError):
        s.cancel()


def test_refuse_conflict_before_first_invocation():
    s = life()
    count = []
    s.install(replace(BASE, version="second"), lambda x, y: count.append(x), replaces="one")
    collision = Call("guard", {"signal": "other"}, {"result": "middle"})
    for c in [(M, M), (M, collision), (M,), (M, R), ()]:
        with pytest.raises((ValueError, KeyError)):
            if c == (M,):
                s.run(Call("meter", {"wrong": "start"}, M.writes))
            else:
                s.run(*c)
        assert count == []


def test_transitive_conflicts_are_not_resolved_by_execution_order():
    s = life()
    s.run(M)
    s.run(R)
    c = Call("guard", {"signal": "finish"}, {"result": "kept"})
    for pair in ((M, c), (c, M), (M, R), (R, M)):
        with pytest.raises(ValueError):
            s.run(*pair)
        assert "kept" not in s.addresses()


def test_hard_closure_and_replacement():
    s = life(capacity=1)
    s.run(M)
    s.install(replace(REPORT, version="two", requires=("meter",)), plus, replaces="one")
    with pytest.raises(RuntimeError):
        s.run(R)
    with pytest.raises(ValueError):
        s.install(replace(BASE, requires=("report",), version="two"), plus, replaces="one")
    assert s.versions()["meter"] == "one"
    s.revoke("history")
    assert s.versions() == {"guard": "one"}
    with pytest.raises(ValueError):
        s.install(REPORT, plus)
    with pytest.raises(ValueError):
        s.cite("history")
    with pytest.raises(ValueError):
        s.install(replace(BASE, support=("history",), version="next"), plus)


@pytest.mark.parametrize("dimension", ["quantity", "frame", "unit", "width", "revision", "dtype"])
def test_schema_mismatch(dimension):
    bad = {
        "quantity": "density",
        "frame": "global",
        "unit": "C",
        "width": 3,
        "revision": 2,
        "dtype": torch.float32,
    }
    s = life(middle=Access("first", replace(Q, **{dimension: bad[dimension]}), (), ("meter",)))
    with pytest.raises(PermissionError):
        s.run(M)


@pytest.mark.parametrize("method", ["input", "output", "ingress", "override"])
def test_access(method):
    s = life()
    with pytest.raises(PermissionError):
        if method == "input":
            s.run(Call("meter", {"signal": "other"}, M.writes))
        elif method == "output":
            s.run(Call("meter", M.reads, {"result": "kept"}))
        elif method == "ingress":
            s.observe("middle", V, source="new")
        else:
            s.imagine("left", middle=V)


@pytest.mark.parametrize("bad", [V.float(), V * float("nan"), V[0], V.expand(2, -1), "wrong"])
def test_failed_observation_is_atomic(bad):
    s = life()
    snapshot = s.revision
    with pytest.raises(ValueError):
        s.observe("start", bad, source="test")
    assert snapshot == s.revision
    s.observe("start", V, source="test")
    with pytest.raises(ValueError):
        s.observe("other", V, source="test")


@pytest.mark.parametrize(
    "bad",
    [
        None,
        Change({}),
        Change({"x": V}),
        Change({"result": V.float()}),
        Change({"result": V}, V),
        Change({"result": V * float("inf")}),
    ],
)
def test_failed_second_call_does_not_commit_the_first(bad):
    s = life()

    def attempt(x, _):
        x["signal"].zero_()
        return bad

    s.install(replace(BASE, name="guard", version="v2"), attempt, replaces="one")
    before = s.revision
    with pytest.raises(ValueError):
        s.run(M, SIDE)
    assert before == s.revision and "middle" not in s.addresses()
    assert torch.equal(s.read("other"), V)


def test_private_state_is_passive_and_isolated_from_branches():
    s = life()

    def accumulate(inputs, old):
        current = inputs["signal"] + (0.0 if old is None else old)
        if old is not None:
            old.zero_()
        return Change({"result": current}, current)

    s.install(replace(BASE, version="two", carry=Q), accumulate, replaces="one")
    s.run(M)
    s.run(SIDE)
    a = s.imagine("a")
    a.run(M)
    a.run(M)
    assert torch.equal(a.read("middle"), V * 3)
    s.run(M)
    assert torch.equal(s.read("middle"), V * 2)
    s.observe("start", V + 1, source="changed")
    s.run(M)
    assert torch.equal(s.read("middle"), V + 1)


def test_no_reentry():
    s = life()

    def reenter(x, _):
        s.run(SIDE)
        return plus(x, None)

    s.install(replace(BASE, version="two"), reenter, replaces="one")
    with pytest.raises(RuntimeError):
        s.run(M)
    assert "kept" not in s.addresses()
