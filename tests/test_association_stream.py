"""Repacking an ordered stream preserves evidence and live gradients."""

import hashlib

import pytest
import torch

from ipom import AssociationStream, AssociationWindow, decode, encode

X = torch.tensor([[1.0, 0.0]], dtype=torch.double)
V = torch.tensor([[0.8]], dtype=torch.double)


def pin(raw):
    return hashlib.sha256(raw).hexdigest()


def read(raw, owner="main"):
    return AssociationStream.restore(raw, owner=owner, expected=pin(raw))


def bank(capacity=2, block=1):
    return AssociationStream("main", keys=2, values=1, capacity=capacity, block=block)


def test_lifetime_limit_is_a_separate_contract():
    stream = bank()
    w = AssociationWindow("main", keys=2, values=1, capacity=2)
    for k in range(2):
        stream.write(k, X, V, at=k, until=k + 1)
        w.write(str(k), X, V, at=k, until=k + 1)
    stream.advance(2)
    w.advance(2)
    assert stream.remaining == 2 and w.remaining == 0 and not w.sources
    with pytest.raises(ValueError, match="lifetime"):
        w.write("2", X, V, at=2, until=3)
    stream.write(2, X, -V, at=2, until=3)
    assert torch.equal(stream.read(X, at=2), -V)
    assert stream.slots == 1


@pytest.mark.parametrize("block", [1, 2, 5, 64])
@pytest.mark.parametrize("capacity", [1, 2, 7])
def test_holes_and_equal_ticks(block, capacity):
    s = bank(capacity, block)
    assert s.latest is None and read(s.to_bytes()).remaining == capacity
    for step in range(33):
        if s.remaining == 0:
            s.withdraw(s.sources[-1], at=s.clock)
        s.write(step * 5, X, V if step % 2 else -V, at=step // 3, until=step // 3 + 2)
        raw = s.to_bytes()
        t = read(raw)
        assert t.to_bytes() == raw and t.owner == s.owner
        assert t.sources == s.sources and t.latest == step * 5
        assert t.slots <= capacity and t.remaining == capacity - len(t.sources)
        assert t.storage() == s.storage()
        assert torch.equal(t.matrix(at=s.clock), s.matrix(at=s.clock))
        s = t
    s.advance(100)
    assert not s.sources and s.remaining == capacity
    s = read(s.to_bytes())
    for old in (0, 18, 159, 160):
        with pytest.raises(ValueError, match="sequence"):
            s.write(old, X, V, at=101, until=102)
        assert s.clock == 100


def test_overflow_does_not_advance_or_evict():
    s = bank()
    s.write(12, X, V, at=1, until=10)
    s.write(15, X.flip(1), V, at=2, until=8)
    before = s.to_bytes()
    with pytest.raises(OverflowError):
        s.write(16, X, -V, at=5, until=12)
    assert s.to_bytes() == before
    with pytest.raises(ValueError):
        s.write(16, X * 2, -V, at=8, until=12)
    assert s.to_bytes() == before
    s.write(16, X.flip(1), -V, at=8, until=12)
    assert s.sources == (12, 16)
    assert torch.equal(s.read(X, at=8), V)


@pytest.mark.parametrize("sequence", [-1, False, 1.0, "1", 2**63])
def test_reject_invalid_numbers(sequence):
    s = bank()
    with pytest.raises(ValueError):
        s.write(sequence, X, V, at=1, until=2)
    with pytest.raises(ValueError):
        s.withdraw(sequence, at=1)
    assert s.clock == 0 and s.slots == 0


def test_terminal_sequence():
    s = bank(1)
    last = 2**63 - 1
    s.write(last, X, V, at=0, until=1)
    s.withdraw(last, at=0)
    assert read(s.to_bytes()).latest == last
    with pytest.raises(ValueError):
        s.write(last, X, V, at=1, until=2)
    with pytest.raises(KeyError):
        s.withdraw(last, at=0)


@pytest.mark.parametrize("block", [1, 3, 8])
@pytest.mark.parametrize("dtype", [torch.double, torch.float])
def test_survival_and_gradient(block, dtype):
    random = torch.Generator().manual_seed(56)
    s = AssociationStream(
        "user", keys=4, values=2, batch=3, capacity=5, alpha=0.01, eta=0.9, block=block, dtype=dtype
    )
    data = []
    for i in range(35):
        key = torch.rand((3, 4), dtype=dtype, generator=random).mul(0.45).requires_grad_()
        value = torch.rand((3, 2), dtype=dtype, generator=random).requires_grad_()
        data.append((key, value))
        s.write(i, key, value, at=i, until=80 if i == 0 else i + 3)
    assert s.sources == (0, 32, 33, 34)
    s.withdraw(33, at=34)
    a = s.matrix(at=34)
    b = torch.zeros_like(a)
    for pos in (0, 32, 34):
        k, v = data[pos]
        pred = (b * k[:, None]).sum(-1)
        b = 0.99 * b + 0.9 * (v - pred)[:, :, None] * k[:, None]
    torch.testing.assert_close(a, b)
    wrt = tuple(x for item in data for x in item)
    full = torch.autograd.grad(a.sum(), wrt, allow_unused=True)
    reference = torch.autograd.grad(b.sum(), wrt, allow_unused=True)
    torch.testing.assert_close(full, reference)


@pytest.mark.parametrize(
    "numbers", [["0", "00"], ["1", "0"], ["a", "1"], ["0", "٢"], ["01", "2"], ["2", str(2**63)]]
)
def test_reject_invalid_window_in_stream(numbers):
    w = AssociationWindow("main", keys=2, values=1, capacity=2)
    for source in numbers:
        w.write(source, X, V, at=0, until=99)
    envelope = decode(bank().to_bytes())
    envelope["window"] = w.to_bytes()
    with pytest.raises(ValueError):
        read(encode(envelope))


def test_payload_binding():
    raw = bank().to_bytes()
    with pytest.raises(ValueError):
        read(raw, owner="other")
    with pytest.raises(ValueError):
        AssociationStream.restore(raw, owner="main", expected="0" * 64)
    for malformed in (encode({}), encode({**decode(raw), "format": "unknown"}), encode(None)):
        with pytest.raises(ValueError):
            read(malformed)
