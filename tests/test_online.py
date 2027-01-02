"""Characterize online learning, evidence boundaries and partial continuation."""

from hashlib import sha256

import pytest
import torch

from ipom import OnlineRidge, decode, encode, ridge


def sample(batch=4, features=6, outputs=2, n=10, dtype=torch.float64, rank=False):
    g = torch.Generator().manual_seed(7511)
    x = torch.randn(batch, n, features, generator=g, dtype=dtype)
    y = torch.randn(batch, n, outputs, generator=g, dtype=dtype)
    if rank:
        x = x[:, :1].repeat(1, n, 1)
    return x, y


def fresh(x, y):
    return OnlineRidge.empty(x.size(2), y.size(2), batch=len(x), penalty=0.01, dtype=x.dtype)


def resume(learner):
    raw = learner.to_bytes()
    return OnlineRidge.restore(raw, expected=sha256(raw).hexdigest())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rank", [False, True])
@pytest.mark.parametrize("n", [1, 5, 8, 16])
def test_factor_invariants(dtype, rank, n):
    x, y = sample(n=n, dtype=dtype, rank=rank)
    a = fresh(x, y)
    for i in range(n):
        a = a.update(x[:, i : i + 1], y[:, i : i + 1])
    assert a.count == n
    eye = torch.eye(x.size(2), dtype=x.dtype)
    torch.testing.assert_close(a.factor.mT @ a.factor, x.mT @ x + a.penalty * eye)
    torch.testing.assert_close(a.factor.mT @ a.rhs, x.mT @ y)
    batch = torch.stack(
        [ridge(v, t, penalty=a.penalty, method="qr").weights for v, t in zip(x, y, strict=True)]
    )
    tol = 0.0003 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(a.weights(), batch, atol=tol, rtol=tol)
    torch.testing.assert_close(a.predict(x), x @ batch, atol=tol, rtol=tol)


@pytest.mark.parametrize("n", [0, 1, 2, 6, 7, 9])
def test_cold_resume(n):
    x, y = sample()
    a = fresh(x, y)
    if n:
        a = a.update(x[:, :n], y[:, :n])
    restored = resume(a)
    assert a.count == restored.count and a.to_bytes() == restored.to_bytes()
    actual = restored.update(x[:, n:], y[:, n:])
    expected = a.update(x[:, n:], y[:, n:])
    assert actual.to_bytes() == expected.to_bytes()
    assert torch.equal(actual.weights(), expected.weights())
    assert len(a.to_bytes()) == len(actual.to_bytes())


@pytest.mark.parametrize("n", [1, 2, 5, 11])
def test_gradient(n):
    x, y = sample(2, 4, 3, n)
    x.requires_grad_()
    y.requires_grad_()
    a = fresh(x, y)
    for i in range(n):
        a = a.update(x[:, i : i + 1], y[:, i : i + 1])
    loss = a.weights().square().sum()
    g = torch.autograd.grad(loss, (x, y))
    truth = torch.linalg.solve(x.mT @ x + a.penalty * torch.eye(4, dtype=x.dtype), x.mT @ y)
    h = torch.autograd.grad(truth.square().sum(), (x, y))
    for v, w in zip(g, h, strict=True):
        torch.testing.assert_close(v, w, atol=1e-8, rtol=1e-8)
    other = a.detached()
    assert not other.rhs.requires_grad and not other.factor.requires_grad
    other.rhs.zero_()
    assert a.rhs.count_nonzero()


@pytest.mark.parametrize("key", ["batch", "outputs", "features"])
@pytest.mark.parametrize("bad", [0, -1, True])
def test_sizes(key, bad):
    conf = {"batch": 2, "outputs": 3, "features": 6}
    conf[key] = bad
    with pytest.raises(ValueError):
        OnlineRidge.empty(**conf, penalty=0.1)


@pytest.mark.parametrize("bad", [-1.0, 0.0, float("inf"), float("nan"), 1, 1e-300])
def test_penalty(bad):
    with pytest.raises(ValueError):
        OnlineRidge.empty(3, 1, penalty=bad, dtype=torch.float32)


@pytest.mark.parametrize("i", list(range(8)))
def test_bad_lesson(i):
    x, y = sample()
    a = fresh(x, y)
    wrong = [
        (x[:, :0], y[:, :0]),
        (x, y[:, :2]),
        (x, y[:2]),
        (x.float(), y),
        (x, y[:, :, :1]),
        (x[:, :, :2], y),
        (x * float("nan"), y),
        (x, y[0]),
    ]
    before = a.to_bytes()
    with pytest.raises(ValueError):
        a.update(*wrong[i])
    with pytest.raises(RuntimeError):
        a.predict(x)
    assert before == a.to_bytes()


def test_lane_isolation():
    x, y = sample()
    a = fresh(x, y)
    b = a.update(x, y)
    y[2].neg_()
    c = a.update(x, y)
    assert torch.equal(b.rhs[[0, 1, 3]], c.rhs[[0, 1, 3]])
    torch.testing.assert_close(-b.weights()[2], c.weights()[2])
    assert a.count == 0


@pytest.mark.parametrize("name", ["count", "penalty", "profile", "triangle", "rhs", "extra"])
def test_incompatible_record(name):
    x, y = sample()
    raw = fresh(x, y).update(x, y).to_bytes()
    with pytest.raises(ValueError):
        OnlineRidge.restore(raw, expected=sha256(raw[:-1]).hexdigest())
    record = decode(raw)
    record[name] = {
        "count": 0,
        "penalty": 0.0,
        "profile": "x",
        "triangle": torch.zeros_like(record["triangle"]),
        "rhs": torch.empty(0),
        "extra": True,
    }[name]
    body = encode(record)
    with pytest.raises(ValueError):
        OnlineRidge.restore(body, expected=sha256(body).hexdigest())
