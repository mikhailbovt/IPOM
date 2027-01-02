"""Direct finite differences and intervention tests for the compact segment adjoint."""

from hashlib import sha256

import pytest
import torch

from ipom import AssociationWindow, decode, delta_update, encode
from ipom._segment import segment


def restore(raw):
    return AssociationWindow.restore(raw, owner="a", expected=sha256(raw).hexdigest())


def test_all_operator_derivatives():
    g = torch.Generator().manual_seed(599)
    pairs = tuple(
        (torch.randn(1, width, dtype=torch.double, generator=g) * 0.1).requires_grad_()
        for width in (2, 3) * 4
    )

    def operator(*args):
        samples = zip(args[::2], args[1::2], strict=True)
        return segment(0.945, 0.84, [[0, 0, 0, x, y] for x, y in samples])

    assert torch.autograd.gradcheck(operator, pairs)
    assert torch.autograd.gradgradcheck(operator, pairs)


@pytest.mark.parametrize("kind", [torch.float32, torch.float64])
@pytest.mark.parametrize("block", [2, 3, 5, 16, 32, 64])
@pytest.mark.parametrize("rates", [(0.0, 1.0), (0.1, 0.57), (1.0, 0.0), (0.75, 0.25)])
def test_holes_duplicates_and_expiry(kind, block, rates):
    g = torch.Generator().manual_seed(513)
    a, e = rates
    window = AssociationWindow(
        "a", keys=5, values=2, batch=2, capacity=35, block=block, alpha=a, eta=e, dtype=kind
    )
    k = torch.randn(35, 2, 5, dtype=kind, generator=g)
    k[::4] = torch.tensor([1, 0, 0, 0, 0], dtype=kind)
    k[2::4] = k[0].clone()
    k = torch.nn.functional.normalize(k, dim=2).requires_grad_()
    v = torch.randn((35, 2, 2), dtype=kind, generator=g).tanh().requires_grad_()
    for i in range(35):
        window.write(str(i), k[i], v[i], at=i, until=36 if i % 6 else 35)
    for i in (1, 3, 7, 16, 32, 33):
        window.withdraw(str(i), at=34)
    state = window.matrix(at=35)
    ref = state.new_zeros((2, 2, 5))
    indices = [i for i in range(35) if i % 6 and i not in (1, 3, 7, 16, 32, 33)]
    for i in indices:
        ref = delta_update(ref, k[i], v[i], alpha=a, eta=e)
    assert tuple(map(str, indices)) == window.sources
    assert window.storage().nodes == 2 * len({i // block for i in indices}) - 1
    torch.testing.assert_close(state, ref, atol=4e-6, rtol=2e-5)
    caller = torch.randn(ref.shape, dtype=kind, generator=g)
    first = torch.autograd.grad(state, (k, v), caller)
    direct = torch.autograd.grad(ref, (k, v), caller)
    for x, y in zip(first, direct, strict=True):
        torch.testing.assert_close(x, y, atol=4e-6, rtol=2e-5)
        assert not torch.count_nonzero(x[[i for i in range(35) if i not in indices]])
    copy = restore(window.to_bytes())
    assert copy.block == block and torch.equal(copy.matrix(at=35), state)
    assert not torch.count_nonzero(window.matrix(at=36))
    assert copy.sources and not window.sources


@pytest.mark.parametrize("block", [True, 0, -1, 1.5, 65, None])
def test_reject_layout(block):
    with pytest.raises(ValueError):
        AssociationWindow("a", keys=1, values=1, capacity=1, block=block)


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "ipom-association-v2"},
        {"block": 2},
        {"format": "ipom-association-v2", "block": 1},
        {"format": "ipom-association-v2", "block": False},
        {"format": "ipom-association-v2", "block": -2},
        {"format": "ipom-association-v3", "block": 5},
    ],
)
def test_snapshot_versions(bad):
    w = AssociationWindow("a", keys=2, values=1, capacity=7)
    data = decode(w.to_bytes())
    assert "block" not in data and data["format"] == "ipom-association-v1"
    assert restore(encode(data)).block == 1
    with pytest.raises(ValueError):
        restore(encode(dict(data, **bad)))


@pytest.mark.parametrize("size", [8, 32, 64])
def test_singular_overwrite_and_split(size):
    w = AssociationWindow("a", keys=2, values=1, capacity=size, block=size)
    k = torch.tensor([[0.0, 1.0]], dtype=torch.double)
    for i in range(size):
        w.write(str(i), k, torch.tensor([[i / size]], dtype=torch.double), at=i, until=68)
    other = restore(w.to_bytes())
    w.withdraw(str(size - 1), at=size)
    assert w.read(k, at=size).item() == (size - 2) / size
    assert other.read(k, at=size).item() == (size - 1) / size
    assert w.remaining == other.remaining == 0


def test_bounded_storage_contract():
    params = dict(keys=64, values=64, batch=16, capacity=512)
    with pytest.raises(ValueError, match="256 MiB"):
        AssociationWindow("a", **params)
    assert AssociationWindow("a", block=32, **params).storage().nodes == 0
