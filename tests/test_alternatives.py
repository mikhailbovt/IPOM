"""Reductions, recurrent alternatives, authorization and partial failure."""

from dataclasses import replace

import pytest
import torch

import ipom

D = torch.float64
SCALAR = ipom.Schema("position", 1, "m", "table")
STEP = ipom.Call("measure", {"value": "x"}, {"answer": "y"})
NEXT = ipom.Call("report", {"value": "y"}, {"answer": "z"})


def measure(data, old):
    x = data["value"]
    # Deliberately nonseparable within a branch.
    new = x - x.mean(0) + x.square().sum(0)
    total = new if old is None else old + new
    return ipom.Change({"answer": total}, total)


def session(handler=measure, width=3):
    owner = ipom.Session(
        "a",
        {
            "x": ipom.Access("x", SCALAR, ("measure",), observed=True),
            "y": ipom.Access("y", SCALAR, ("report",), ("measure",)),
            "z": ipom.Access("z", SCALAR, writers=("report",)),
            "b": ipom.Access("b", SCALAR, ("report",), observed=True),
        },
        batch=width,
    )
    owner.cite("source")
    owner.install(
        ipom.Region(
            "measure", "1", {"value": SCALAR}, {"answer": SCALAR}, carry=SCALAR, support=("source",)
        ),
        handler,
    )
    owner.install(
        ipom.Region("report", "1", {"value": SCALAR}, {"answer": SCALAR}, requires=("measure",)),
        lambda x, h: ipom.Change({"answer": x["value"].sin()}),
    )
    zero = torch.zeros(width, 1, dtype=D)
    owner.observe("x", zero, source="reading")
    owner.observe("b", zero, source="reserved")
    return owner


def group(root, x):
    return [root.imagine(f"option{j}", x=item) for j, item in enumerate(x)]


@pytest.mark.parametrize("count", [1, 2, 3, 9])
@pytest.mark.parametrize("width", [1, 5])
@pytest.mark.parametrize("rounds", [1, 3])
def test_equivalent(count, width, rounds):
    xs = torch.linspace(-1.0, 2.0, count * width, dtype=D).view(count, width, 1).requires_grad_()
    root = session(width=width)
    others = session(width=width)
    a = group(root, xs)
    b = group(others, xs)
    initial = root.revision
    for _ in range(rounds):
        for call in (STEP, NEXT):
            receipts = ipom.run_alternatives(a, call, max_rows=count * width)
            assert receipts == tuple(p.run(call) for p in b)
            for x, y in zip(a, b, strict=True):
                assert x.addresses() == y.addresses()
                for key in x.addresses():
                    assert torch.equal(x.read(key), y.read(key))
                    assert x.explain(key) == y.explain(key)
    ga = torch.autograd.grad(sum(t.read("z").sum() for t in a), xs, retain_graph=True)[0]
    gb = torch.autograd.grad(sum(t.read("z").sum() for t in b), xs)[0]
    torch.testing.assert_close(ga, gb, rtol=1.0e-12, atol=1.0e-12)
    assert root.revision == initial and set(root.addresses()) == {"b", "x"}
    assert a[0].explain("z").origin == "imagined"
    for branch in a + b:
        branch.cancel()


@pytest.mark.parametrize(
    "reason",
    [
        "root",
        "duplicate",
        "empty",
        "other",
        "revoked",
        "cancelled",
        "budget",
        "bool",
        "read",
        "write",
        "missing",
        "mix",
        "state",
        "retired",
        "sibling",
        "different",
    ],
)
def test_disallow(reason):
    root = session()
    x = torch.ones(2, 3, 1, dtype=D)
    peers = group(root, x)
    call, rows = STEP, 6
    if reason == "root":
        peers[1] = root
    if reason == "duplicate":
        peers[1] = peers[0]
    if reason == "empty":
        peers = []
    if reason == "other":
        peers[1] = session().imagine("other")
    if reason == "revoked":
        root.revoke("source")
    if reason == "cancelled":
        peers[0].cancel()
    if reason == "budget":
        rows = 5
    if reason == "bool":
        rows = True
    if reason == "read":
        call = replace(STEP, reads={"value": "b"})
    if reason == "write":
        call = replace(STEP, writes={"answer": "z"})
    if reason == "missing":
        call = NEXT
    if reason == "mix":
        root.observe("x", x[0], source="later")
        peers[1] = root.imagine("changed")
    if reason == "state":
        peers[1].run(STEP)
    if reason == "retired":
        root.retire("measure")
    if reason == "sibling":
        peers[1] = root.imagine("option0")
    if reason == "different":
        call = replace(STEP, region="other")
    prior = [p.revision for p in peers]
    with pytest.raises((ValueError, RuntimeError, KeyError, PermissionError)):
        ipom.run_alternatives(peers, call, max_rows=rows)
    assert prior == [p.revision for p in peers]


@pytest.mark.parametrize(
    "why", ["exception", "nan", "shape", "missing", "carry", "random", "branch", "scalar"]
)
def test_failure_is_atomic(why):
    def bad(data, old):
        x = data["value"]
        if why == "exception":
            raise ArithmeticError("stop")
        if why == "nan":
            x = x.sqrt()
        if why == "shape":
            x = x.T
        if why == "missing":
            return ipom.Change({"missing": x}, x)
        if why == "carry":
            return ipom.Change({"answer": x})
        if why == "random":
            x = x + torch.rand_like(x)
        if why == "branch":
            parent.observe("b", x, source="reentrant")
        if why == "scalar":
            _ = x.max().item()
        return ipom.Change({"answer": x}, x)

    parent = session(bad)
    x = torch.ones(3, 3, 1, dtype=D)
    x[1].neg_()
    peers = group(parent, x)
    prior = [(p.revision, p.addresses()) for p in peers]
    with pytest.raises((RuntimeError, ValueError, ArithmeticError)):
        ipom.run_alternatives(peers, STEP, max_rows=9)
    assert prior == [(p.revision, p.addresses()) for p in peers]
    parent.observe("b", x[0], source="reentrant")


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("n", [1, 2, 6])
def test_stream(scan, n):
    k = ipom.Kernel(4, seed=11)
    bridge = ipom.CommonReason(4, 1, 1, 1, dtype=D)

    def active(data, prior):
        x = data["value"]
        y = bridge(k, x, x.square(), scan=scan).value + (prior if prior is not None else 0.0)
        return ipom.Change({"answer": y}, y)

    x = torch.linspace(-0.4, 0.8, 3 * n, dtype=D).view(n, 3, 1).requires_grad_()
    a = group(session(active), x)
    b = group(session(active), x)
    for _ in range(2):
        assert ipom.run_alternatives(a, STEP, max_rows=n * 3) == tuple(t.run(STEP) for t in b)
    for p, q in zip(a, b, strict=True):
        torch.testing.assert_close(p.read("y"), q.read("y"), atol=1.0e-12, rtol=1.0e-12)
    args = (x, *k.parameters(), *bridge.parameters())
    grad_a = torch.autograd.grad(sum(t.read("y").sum() for t in a), args)
    grad_b = torch.autograd.grad(sum(t.read("y").sum() for t in b), args)
    for h, g in zip(grad_a, grad_b, strict=True):
        torch.testing.assert_close(h.double(), g.double(), atol=2.0e-6, rtol=2.0e-6)


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("corrupt", ["input", "state"])
def test_masked_bad_transition(scan, corrupt):
    k = ipom.Kernel(4)

    def masked(data, prior):
        x = data["value"].expand(-1, 4)
        bad = x.sqrt()
        first = bad if corrupt == "input" else x
        carry = bad if corrupt == "state" else x
        result = k(first[:, None], state=carry, scan=scan)
        y = torch.nan_to_num(result.state[:, :1])
        return ipom.Change({"answer": y}, y)

    values = torch.ones(3, 3, 1, dtype=D)
    values[2].neg_()
    branches = group(session(masked), values)
    with pytest.raises(ValueError, match="non-finite"):
        ipom.run_alternatives(branches, STEP, max_rows=9)
    assert all("y" not in t.addresses() for t in branches)
    with pytest.raises(ValueError, match="non-finite"):
        branches[2].run(STEP)
    ipom.run_alternatives(branches[:2], STEP, max_rows=6)
    assert all("y" in t.addresses() for t in branches[:2])
