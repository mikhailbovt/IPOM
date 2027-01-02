from dataclasses import replace

import pytest
import torch

from ipom import (
    Access,
    Change,
    KeyMemory,
    Primitive,
    Program,
    Region,
    Schema,
    Session,
    infer_sequence,
)

S = Schema("score", 1, "unit", "local")
U = Schema("dial", 1, "fraction", "panel")
X = torch.tensor([[1.0], [2.0]], dtype=torch.double)
Y = torch.tensor([[4.0], [6.0]], dtype=torch.double)
K = ("support",)
OPS = {"plus": Primitive("1", lambda x, u: x + u), "times": Primitive("1", lambda x, u: x * u)}
ORDERS = (("plus", "times"), ("times", "plus"))
P = Program(ORDERS[0], tuple((name, "1") for name in OPS), K, S, U)


def fit(**kw):
    params = dict(
        bank=OPS,
        candidates=ORDERS,
        initial=X,
        commands=(X, Y),
        outcomes=(X + X) * Y,
        value=S,
        action=U,
        support=K,
        max_loss=0.0,
        min_margin=0.0,
        budget=4,
    )
    return infer_sequence(**{**params, **kw})


def apply(fn):
    def work(inputs, state):
        return Change({"value": fn(inputs["value"], inputs["action"])})

    return work


def session():
    names = tuple(OPS)
    s = Session(
        "one",
        {
            "x": Access("x", S, names, observed=True),
            "u": Access("u", U, names, observed=True),
            "v": Access("v", U, names, observed=True),
            "y": Access("x", S, names, names),
            "z": Access("x", S, names, names),
            "denied": Access("x", S, names, ("other",)),
        },
        batch=2,
    )
    s.observe("x", X, source="x")
    s.observe("u", X, source="u")
    s.observe("v", Y, source="v")
    s.cite(K[0])
    for name, operation in OPS.items():
        region = Region(name, "1", {"value": S, "action": U}, {"value": S})
        s.install(region, apply(operation.compute))
    return s


def open_program(s):
    return P.start(s, "x", ("u", "v"), ("y", "z"))


def test_search_and_interruptible_calls():
    fit_result = fit()
    assert fit_result.program == P and fit_result.margin > 0 and fit_result.losses[0] == 0
    s = session()
    cursor = open_program(s)
    assert cursor.remaining == 2
    cursor.advance()
    assert torch.equal(s.read("y"), X + X)
    assert cursor.remaining == 1 and "z" not in s.addresses()
    cursor.advance()
    assert torch.equal(s.read("z"), (X + X) * Y)
    assert s.explain("z").sources == {"x", "u", "v", "support"}
    with pytest.raises(RuntimeError):
        cursor.advance()
    assert s.revoke("support") == ("y", "z")
    with pytest.raises(ValueError):
        open_program(s)


@pytest.mark.parametrize("how", ["change", "stop", "revocation", "switch"])
def test_suspension(how):
    s = session()
    cursor = open_program(s)
    cursor.advance()
    if how == "change":
        s.observe("v", X, source="corrected")
    elif how == "stop":
        cursor.cancel()
    elif how == "revocation":
        s.revoke("v")
    else:
        region = Region("times", "2", {"value": S, "action": U}, {"value": S})
        s.install(region, apply(OPS["times"].compute), replaces="1")
        with pytest.raises(ValueError):
            open_program(s)
    with pytest.raises(RuntimeError):
        cursor.advance()
    assert "z" not in s.addresses()


def test_branch():
    root = session()
    s = root.imagine("alternative", v=X)
    cursor = open_program(s)
    cursor.advance()
    cursor.advance()
    assert s.explain("z").origin == "imagined"
    assert "y" not in root.addresses()
    root.revoke("support")
    with pytest.raises(RuntimeError):
        s.read("z")


@pytest.mark.parametrize(
    "changes",
    [
        {"candidates": ORDERS[:1]},
        {"budget": 3},
        {"max_loss": -1.0},
        {"min_margin": float("nan")},
        {"initial": X.float()},
        {"commands": (Y,)},
        {"commands": (X, Y[0])},
        {"support": ()},
        {"candidates": (ORDERS[0], ORDERS[0])},
        {"bank": {"plus": OPS["plus"]}},
    ],
)
def test_bad_search(changes):
    with pytest.raises((ValueError, KeyError)):
        fit(**changes)


def test_abstention():
    assert fit(outcomes=Y).program is None
    assert fit(min_margin=1000.0).program is None
    identical = {"plus": OPS["plus"], "times": OPS["plus"]}
    assert fit(bank=identical, outcomes=X + X + Y).program is None


@pytest.mark.parametrize("output", [("z",), ("y", "y"), ("y", "x"), ("y", "denied"), ("u", "z")])
def test_no_half_authorization(output):
    s = session()
    before = s.revision
    with pytest.raises((PermissionError, ValueError)):
        P.start(s, "x", ("u", "v"), output)
    assert "y" not in s.addresses() and s.revision == before


@pytest.mark.parametrize(
    "changes",
    [
        {"steps": ()},
        {"steps": ("three",)},
        {"catalog": ()},
        {"support": ()},
        {"support": ("s", "s")},
    ],
)
def test_malformed(changes):
    with pytest.raises(ValueError):
        replace(P, **changes)


def test_fast_edit_and_gradients():
    blank = KeyMemory.empty(4, 2, writes=3)
    value = torch.tensor([0.2, 0.1], dtype=torch.double, requires_grad=True)
    labels = torch.tensor([1, 3, 1, 1])
    with pytest.raises(KeyError):
        blank.read(labels)
    entries = blank.update(3, value).update(1, -value)
    changed = entries.update(1, value, rate=0.5)
    assert torch.equal(changed.read(labels)[1], entries.read(labels)[1])
    assert torch.equal(changed.read(labels)[2], torch.zeros_like(value))
    assert torch.equal(entries.read(labels)[2], -value)
    assert torch.equal(torch.autograd.grad(entries.read(labels).sum(), value)[0], value * 0 - 2)
    with pytest.raises(RuntimeError):
        changed.update(2, value)


@pytest.mark.parametrize("k", [-1, True, 4, 0.0])
def test_bad_key(k):
    with pytest.raises(ValueError):
        KeyMemory.empty(4, 1, writes=1).update(k, X[0])
