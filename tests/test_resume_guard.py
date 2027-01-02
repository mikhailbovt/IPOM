"""A complete carry is a permission to resume, including when it is numerically zero."""

import pytest
import torch

import ipom as m

S = m.Schema("event", 2, "number", "local")
X = torch.ones(1, 2, dtype=torch.double)
FIRST = m.Call("reader", {"x": "a"}, {"v": "out"})
SECOND = m.Call("reader", {"x": "b"}, {"v": "out"})
END = m.Call("reader", {"x": "go"}, {"v": "out"}, resume_from=("a", "b"))
OTHER = m.Call("other", {"x": "a"}, {"v": "next"})


def build():
    ports = {k: m.Access(k, S, ("reader", "other"), observed=True) for k in ("a", "b", "go")}
    ports.update(
        out=m.Access("out", S, writers=("reader",)),
        next=m.Access("next", S, writers=("other",)),
        hidden=m.Access("secret", S, ("other",), observed=True),
    )
    s = m.Session("one", ports)
    used = []

    def call(x, state):
        used.append(state is not None)
        return m.Change({"v": x["x"]}, torch.zeros_like(x["x"]))

    def other(x, state):
        used.append(True)
        return m.Change({"v": x["x"]})

    s.install(m.Region("reader", "1", {"x": S}, {"v": S}, carry=S), call)
    s.install(m.Region("other", "1", {"x": S}, {"v": S}), other)
    for key in ("a", "b", "go", "hidden"):
        s.observe(key, X, source="origin-" + key)
    return s, used, call


def test_atomic_gate():
    s, used, _ = build()
    for expected in (0, 1):
        version = s.revision
        with pytest.raises(m.MissingContext):
            s.run(OTHER, END)
        assert len(used) == expected and s.revision == version and "next" not in s.addresses()
        s.run((FIRST, SECOND)[expected])
    receipt = s.run(END)
    assert used == [False, True, True]
    assert receipt.reads == (("go", s.explain("go").revision),)
    assert s.explain("out").sources == {"origin-a", "origin-b", "origin-go"}


@pytest.mark.parametrize("names", [(), "a", [], ("a", "a"), ("_hidden",), ("two words",), (4,)])
def test_malformed_request(names):
    with pytest.raises(ValueError):
        m.Call("reader", {"x": "a"}, {"v": "out"}, resume_from=names)


@pytest.mark.parametrize("name", ["hidden", "missing"])
def test_history_rights(name):
    s, used, _ = build()
    with pytest.raises(PermissionError):
        s.run(m.Call("reader", {"x": "go"}, {"v": "out"}, resume_from=(name,)))
    assert not used


def test_stateless_resumption_rejected():
    s, used, _ = build()
    with pytest.raises(ValueError):
        s.run(m.Call("other", {"x": "go"}, {"v": "next"}, resume_from=("a",)))
    assert not used


@pytest.mark.parametrize("op", ["revoke", "replace", "upgrade"])
def test_stale_and_unrelated_edits(op):
    s, used, call = build()
    s.run(FIRST)
    s.run(SECOND)
    s.observe("hidden", 3 * X, source="fresh")
    pending = s.prepare([END])
    if op == "revoke":
        s.revoke("origin-a")
        s.observe("a", X, source="new")
    elif op == "replace":
        s.observe("a", X, source="new")
    else:
        s.install(m.Region("reader", "2", {"x": S}, {"v": S}, carry=S), call, replaces="1")
    with pytest.raises(RuntimeError):
        pending.commit()
    with pytest.raises(m.MissingContext):
        s.run(END)
    s.run(SECOND)
    with pytest.raises(m.MissingContext):
        s.run(END)
    s.run(FIRST)
    s.run(END)
    assert used[-3:] == [False, True, True]


def test_tainted_alternative_aborts_the_group():
    s, used, _ = build()
    s.run(FIRST)
    s.run(SECOND)
    clean = s.imagine("base")
    changed = s.imagine("modified", b=X)
    before = (clean.revision, changed.revision)
    with pytest.raises(m.MissingContext):
        m.run_alternatives([clean, changed], END, max_rows=2)
    assert before == (clean.revision, changed.revision) and len(used) == 2
    clean.run(END)
    s.run(END)
    with pytest.raises(RuntimeError):
        clean.run(END)


def test_carry_cannot_be_borrowed():
    one, _, _ = build()
    two, used, _ = build()
    one.run(FIRST)
    one.run(SECOND)
    with pytest.raises(m.MissingContext):
        two.run(END)
    assert used == []
