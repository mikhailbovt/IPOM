"""Bounded association, reproducible rows and analytic reference fits."""

from dataclasses import replace

import pytest
import torch

from ipom import DualReadout, Personal


def values(batch, dtype=torch.double):
    g = torch.Generator().manual_seed(6578)
    return (
        torch.randn(batch, 7, 4, generator=g, dtype=dtype),
        torch.randn(batch, 7, 3, generator=g, dtype=dtype).tanh(),
        torch.randn(batch, 2, 4, generator=g, dtype=dtype),
    )


@pytest.mark.parametrize("batch", [1, 9, 16, 17, 32, 35])
@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_resumption_and_projection(batch, dtype):
    x, y, q = values(batch, dtype)
    start = DualReadout.empty(4, 3, batch=batch, penalty=0.15, rate=1.0, dtype=dtype)
    assert all(not t.count_nonzero() for t in start.predict(q))
    one = start.update(x[:, :1], y[:, :1])
    torch.testing.assert_close(one.predict(x[:, :1]).fast, y[:, :1])
    full = start.update(x, y)
    restored = DualReadout.restore(Personal.restore(one.personal().to_bytes()))
    assert torch.equal(one.fit.factor, restored.fit.factor)
    assert torch.equal(one.fit.weights(), restored.fit.weights())
    assert torch.equal(one.predict(q).fitted, restored.predict(q).fitted)
    resumed = restored.update(x[:, 1:], y[:, 1:])
    assert resumed.personal().to_bytes() == full.personal().to_bytes()
    assert resumed.fit.count == 7
    solution = torch.linalg.solve(x.mT @ x + 0.15 * torch.eye(4, dtype=dtype), x.mT @ y)
    estimate = full.predict(q)
    torch.testing.assert_close(estimate.fitted, q @ solution)
    assert not torch.equal(estimate.fast, estimate.fitted)
    assert one.fast.data_ptr() != restored.fast.data_ptr()


@pytest.mark.parametrize("part", ["fast", "fitted"])
def test_gradient_and_cross_talk(part):
    x, y, q = [k.requires_grad_() for k in values(18)]
    result = DualReadout.empty(4, 3, batch=18, penalty=0.15, rate=0.7).update(x, y).predict(q)
    grad = torch.autograd.grad(getattr(result, part)[16].sum(), (x, y, q))
    for t in grad:
        assert torch.isfinite(t).all() and t[16].norm() > 0
        assert not t[:16].count_nonzero() and not t[17:].count_nonzero()


@pytest.mark.parametrize("method", ["target", "nan", "count", "shape", "width", "rate"])
def test_malformed(method):
    x, y, q = values(2)
    initial = DualReadout.empty(4, 3, batch=2, penalty=1.0, rate=0.5)
    with pytest.raises(ValueError):
        if method == "target":
            initial.update(x, y + 3)
        if method == "nan":
            initial.update(x * float("nan"), y)
        if method == "count":
            initial.update(x, y[:, 1:])
        if method == "shape":
            initial.predict(q[:, :, :1])
        if method == "width":
            DualReadout.empty(65, 3, penalty=1.0, rate=0.5)
        if method == "rate":
            DualReadout.empty(6, 2, penalty=1.0, rate=0.8, decay=0.3)


@pytest.mark.parametrize("field", ["weights", "state", "hash", "version", "dtype", "extra"])
def test_forged_snapshot(field):
    x, y, _ = values(2)
    state = DualReadout.empty(4, 3, batch=2, penalty=1.0, rate=0.5).update(x, y).personal()
    if field == "weights":
        state.parameters[0, 0, 0] += 0.1
    if field == "state":
        state.optimizer["fit"] = b"empty"
    if field == "hash":
        state.optimizer["digest"] = "a" * 64
    if field == "version":
        state.optimizer["profile"] = "other"
    if field == "dtype":
        state = replace(state, parameters=state.parameters.float())
    if field == "extra":
        state = replace(state, programs=[3])
    with pytest.raises(ValueError):
        DualReadout.restore(state)
