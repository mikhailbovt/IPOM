from hashlib import sha256

import pytest
import torch

from ipom import AssociationWindow, decode, delta_update, encode


def new(**changes):
    return AssociationWindow(
        **dict(dict(owner="north", keys=3, values=2, capacity=7, alpha=0.03, eta=0.91), **changes)
    )


def restore(raw, owner="north"):
    return AssociationWindow.restore(raw, owner=owner, expected=sha256(raw).hexdigest())


def pair():
    return torch.tensor([[0.0, 0.6, -0.8]], dtype=torch.double), torch.ones(
        1, 2, dtype=torch.double
    )


@pytest.mark.parametrize("kind", [torch.float32, torch.float64])
@pytest.mark.parametrize("size", [1, 2, 7, 8, 11, 32, 33])
@pytest.mark.parametrize("rate", [(0.03, 0.91), (1.0, 0.0), (0.0, 1.0)])
def test_gradients_and_holes(kind, size, rate):
    alpha, eta = rate
    window = new(batch=2, dtype=kind, capacity=size, alpha=alpha, eta=eta)
    g = torch.Generator().manual_seed(338 + size)
    keys = torch.randn(size, 2, 3, generator=g, dtype=kind)
    keys = torch.nn.functional.normalize(keys, dim=-1).requires_grad_()
    values = torch.randn(size, 2, 2, generator=g, dtype=kind).tanh().requires_grad_()
    reference = keys.new_zeros(2, 2, 3)
    for i in range(size):
        window.write(str(i), keys[i], values[i], at=i, until=size if i % 4 == 1 else size + 1)
        if i % 4 in (0, 3):
            reference = delta_update(reference, keys[i], values[i], alpha=alpha, eta=eta)
    for i in range(2, size, 4):
        window.withdraw(str(i), at=size)
    actual = window.matrix(at=size)
    torch.testing.assert_close(actual, reference)
    params = (keys, values)
    da = torch.autograd.grad(actual.sum(), params)
    db = torch.autograd.grad(reference.sum(), params)
    for x, y in zip(da, db, strict=True):
        torch.testing.assert_close(x, y)
        assert torch.count_nonzero(x[1::4]) == torch.count_nonzero(x[2::4]) == 0
    other = restore(window.to_bytes())
    assert other.sources == tuple(str(i) for i in range(size) if i % 4 in (0, 3))
    assert torch.equal(other.matrix(at=size), actual)
    assert not other.matrix(at=size).requires_grad
    assert other.remaining == window.remaining == 0
    assert torch.count_nonzero(other.matrix(at=size + 1)) == 0
    assert other.sources == () and other.storage().products == other.storage().pairs == 0


def test_tree_ownership_and_zero_prior():
    w = new(alpha=0.0, eta=1.0)
    k, v = pair()
    assert torch.count_nonzero(w.read(k, at=0)) == 0
    w.write("one", k, v, at=0, until=6)
    k.zero_()
    v.neg_()
    w.matrix(at=0).zero_()
    k, v = pair()
    torch.testing.assert_close(w.read(k, at=0), v)
    w.write("two", k, -v, at=0, until=5)
    torch.testing.assert_close(w.read(k, at=4), -v)
    torch.testing.assert_close(w.read(k, at=5), v)
    assert w.sources == ("one",) and w.remaining == 5
    assert w.storage().nodes == 1 and w.storage().pairs == 40
    assert w.storage().products == 120 and w.storage().constant == 72
    w.withdraw("one", at=5)
    data = decode(w.to_bytes())
    assert data["rows"] == [["one", 0, 6], ["two", 0, 5]]
    for name in ("one", "two"):
        with pytest.raises(ValueError):
            restore(w.to_bytes()).write(name, k, v, at=7, until=10)
    assert w.sources == () and w.clock == 5


@pytest.mark.parametrize(
    "args",
    [
        {"owner": ""},
        {"owner": 1},
        {"keys": 65},
        {"keys": 0},
        {"values": -2},
        {"batch": True},
        {"capacity": 0},
        {"capacity": 4097},
        {"alpha": 0},
        {"eta": 1.1},
        {"eta": float("nan")},
        {"batch": 17},
        {"dtype": None},
        {"dtype": torch.float16},
        {"values": 12.0},
        {"capacity": 4096, "keys": 64, "batch": 16, "values": 64},
    ],
)
def test_limits(args):
    with pytest.raises(ValueError):
        new(**args)


@pytest.mark.parametrize("variant", range(20))
def test_reject_bad_write_without_advancing_clock(variant):
    w = new()
    k, v = pair()
    w.write("a", k, v, at=3, until=5)
    raw = w.to_bytes()
    op = (
        lambda: w.write("a", k, v, at=6, until=7),
        lambda: w.write("b", k, v, at=2, until=7),
        lambda: w.write("b", k, v, at=6, until=6),
        lambda: w.write("b", k, v, at=6, until=2**63),
        lambda: w.write("b", k * 1.1, v, at=6, until=7),
        lambda: w.write("b", k, 2 * v, at=6, until=7),
        lambda: w.write("b", k, v[0], at=6, until=7),
        lambda: w.write("b", k, v.float(), at=6, until=7),
        lambda: w.write("b", k, v * float("nan"), at=6, until=7),
        lambda: w.write("b", k[0], v, at=6, until=7),
        lambda: w.write("b", k, None, at=6, until=7),
        lambda: w.write("b", k.float(), v, at=6, until=7),
        lambda: w.write("b", k, v, at=True, until=7),
        lambda: w.write("", k, v, at=6, until=7),
        lambda: w.withdraw("a", at=6),
        lambda: w.withdraw("missing", at=4),
        lambda: w.withdraw("a", at=1),
        lambda: w.read(k * 2, at=6),
        lambda: w.matrix(at=False),
        lambda: w.advance(-1),
    )[variant]
    with pytest.raises((KeyError, ValueError)):
        op()
    assert w.clock == 3 and w.to_bytes() == raw


@pytest.mark.parametrize("variant", range(17))
def test_malformed_snapshot(variant):
    w = new()
    k, v = pair()
    for i in range(3):
        w.write(str(i), k, v, at=i, until=10)
    raw = w.to_bytes()
    obj = decode(raw)
    row = obj["rows"][0]
    changes = (
        lambda: obj.update(extra=True),
        lambda: obj.update(owner="south"),
        lambda: obj.update(format="old"),
        lambda: obj.update(capacity=2),
        lambda: obj.update(dtype="float32"),
        lambda: obj.update(dtype=[]),
        lambda: obj.update(batch=False),
        lambda: obj.update(at=10),
        lambda: obj.update(at=1),
        lambda: obj["rows"].reverse(),
        lambda: row.__setitem__(0, "2"),
        lambda: row.__setitem__(1, False),
        lambda: row.__setitem__(2, 0),
        lambda: row.__setitem__(3, k * 2),
        lambda: row.__setitem__(4, -v * 2),
        lambda: row.pop(),
        lambda: obj.update(rows=1),
    )
    changes[variant]()
    with pytest.raises(ValueError):
        restore(encode(obj))
    with pytest.raises(ValueError):
        restore(raw, "south")
    with pytest.raises(ValueError):
        AssociationWindow.restore(raw, owner="north", expected="0" * 64)


def test_read_only_snapshot_copy_and_autocast():
    w = new(dtype=torch.float32, capacity=1)
    k, v = (x.float() for x in pair())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        w.write("one", k, v, at=1, until=6)
        assert w.read(k, at=2).dtype == torch.float32
    other = restore(w.to_bytes())
    other.withdraw("one", at=2)
    assert w.sources == ("one",) and other.sources == ()
    with pytest.raises(ValueError):
        other.write("two", k, v, at=7, until=8)
