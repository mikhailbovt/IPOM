"""Constrained fitting and experimental design use one fixed set of obligations."""

from hashlib import sha256

import pytest
import torch

from ipom import OnlineRidge, ProtectedReadout, decode, encode

DT = torch.double


def inputs(dtype=DT):
    gen = torch.Generator().manual_seed(426)
    base = torch.randn(2, 8, 2, generator=gen, dtype=dtype)
    panel = torch.randn(2, 3, 4, generator=gen, dtype=dtype)
    x = torch.randn(2, 12, 8, generator=gen, dtype=dtype)
    y = torch.randn(2, 12, 2, generator=gen, dtype=dtype)
    return base, torch.cat([panel, panel], 2), x, y


def read(data):
    return ProtectedReadout.restore(data, expected=sha256(data).hexdigest())


@pytest.mark.parametrize("dtype", [torch.double, torch.float])
@pytest.mark.parametrize("lock", [0, 1, 3])
def test_linear_kkt_equations_and_continue(dtype, lock):
    base, h, x, y = inputs(dtype)
    h[:, lock:] = 0
    work = ProtectedReadout(base, h, penalty=0.4, tolerance=0.00005)
    assert work.protected_rank.tolist() == [lock, lock]
    first = work.update(x[:, :5], y[:, :5])
    restored = read(first.to_bytes())
    assert first.count == 5 and restored.count == 5
    full = restored.update(x[:, 5:], y[:, 5:])
    assert full.count == 12 and work.count == 0
    assert torch.equal(full.weights(), first.update(x[:, 5:], y[:, 5:]).weights())
    assert torch.equal(work.predict(x), x @ base)
    for i in range(2):
        g = x[i].mT @ x[i] + 0.4 * torch.eye(8, dtype=dtype)
        c = h[i, :lock]
        a = torch.cat([torch.cat((g, c.T), 1), torch.cat((c, g.new_zeros(lock, lock)), 1)])
        b = torch.cat((x[i].mT @ (y[i] - x[i] @ base[i]), g.new_zeros(lock, 2)))
        answer = base[i] + torch.linalg.solve(a, b)[:8]
        torch.testing.assert_close(answer, full.weights()[i], rtol=2.0e-5, atol=1.0e-5)


def test_project_before_buying():
    base = torch.zeros(1, 3, 1, dtype=DT)
    h = torch.tensor([[[1.0, 1.0, 0.0]]], dtype=DT)
    test = ProtectedReadout(base, h, penalty=0.1, tolerance=1.0e-10)
    rows = torch.tensor(
        [[[10.0, 10.0, 0.0], [1.0, -1.0, 0.0], [1.0e200, 1.0e200, 2.0e200]]], dtype=DT
    )
    available = torch.tensor([[True, True, False]])
    contrast = torch.tensor([[[0.8, 0.4, 0.0]]], dtype=DT)
    plan = test.plan_probes(rows, contrast, count=1, available=available)
    assert plan.indices.item() == 1
    assert test.count == 0
    torch.testing.assert_close(plan.gains, plan.risks[:, :-1] - plan.risks[:, 1:])
    with pytest.raises(ValueError):
        test.plan_probes(rows, contrast, count=2, available=available)
    with pytest.raises(ValueError):
        test.plan_probes(rows, h, count=1, available=available)
    with pytest.raises(ValueError):
        test.plan_probes(rows, contrast, count=1, available=available.float())


def test_observations_and_plans_keep_gradients():
    base, h, x, y = inputs()
    base.requires_grad_()
    x.requires_grad_()
    y.requires_grad_()
    fit = ProtectedReadout(base, h, penalty=0.3, tolerance=1.0e-10)
    updated = fit.update(x[:, :4], y[:, :4])
    gain = updated.plan_probes(x[:, 4:9], x[:, 9:], count=2).gains
    (updated.weights().square().sum() + gain.sum()).backward()
    assert base.grad is None
    for t in (x, y):
        assert torch.isfinite(t.grad).all() and t.grad.abs().max() > 0
    assert not read(updated.to_bytes()).weights().requires_grad


def test_no_freedom():
    base, _, x, y = inputs()
    h = torch.eye(8, dtype=DT).repeat(2, 1, 1)
    h[0, 0].zero_()
    candidate = ProtectedReadout(base, h, penalty=0.01, tolerance=0.001)
    assert candidate.protected_rank.tolist() == [7, 8]
    with pytest.raises(ValueError):
        candidate.update(x, y)
    with pytest.raises(ValueError):
        candidate.plan_probes(x, x, count=1)


def test_owned_data_and_unit_changes():
    base, h, x, y = inputs()
    a = ProtectedReadout(base, h, penalty=0.001, tolerance=1.0e-10)
    b = ProtectedReadout(
        base,
        h * torch.tensor([1.0e-30, 1.0, 1.0e-10], dtype=DT)[None, :, None],
        penalty=0.001,
        tolerance=1.0e-10,
    )
    base.zero_()
    h.zero_()
    a.weights().zero_()
    a.protected_rank.zero_()
    assert a.protected_rank.tolist() == [3, 3]
    torch.testing.assert_close(a.update(x, y).weights(), b.update(x, y).weights())


def test_numerical_tolerance_is_checked_on_returned_weights():
    base, h, x, y = inputs()
    a = ProtectedReadout(base, h * 1.0e25, penalty=0.001, tolerance=1.0e-4)
    data = a.to_bytes()
    with pytest.raises(FloatingPointError):
        a.update(x, y)
    assert a.to_bytes() == data


@pytest.mark.parametrize("limit", [-1.0, 0, False, float("nan"), float("inf")])
def test_tolerance(limit):
    base, h, _, _ = inputs()
    with pytest.raises(ValueError):
        ProtectedReadout(base, h, penalty=0.001, tolerance=limit)


def test_reject_wrong_scope():
    base, h, x, y = inputs()
    for wrong in (h[0], h.float(), h[:1], h[:, :, :-1], None):
        with pytest.raises(ValueError):
            ProtectedReadout(base, wrong, penalty=0.01, tolerance=0.1)
    state = ProtectedReadout(base, h, penalty=0.01, tolerance=0.1)
    with pytest.raises(ValueError):
        state.update(x, y[:, :-1])
    with pytest.raises(ValueError):
        state.update(x.float(), y)
    with pytest.raises(ValueError):
        state.predict(x[:1])
    with pytest.raises(ValueError):
        state.update(h, y[:, :3])


def test_reject_bad_restore():
    base, h, x, y = inputs()
    state = ProtectedReadout(base, h, penalty=0.2, tolerance=0.01).update(x, y)
    raw = state.to_bytes()
    with pytest.raises(ValueError):
        ProtectedReadout.restore(raw, expected="0" * 64)
    layout = OnlineRidge.empty(8, 3, batch=2, penalty=0.2)
    for changes in (
        {"projection": "abc"},
        {"fit": layout.to_bytes()},
        {"fit": 1},
        {"profile": "other"},
        {"extra": True},
        {"protected": x},
    ):
        with pytest.raises(ValueError):
            read(encode({**decode(raw), **changes}))


def test_coverage_is_variance_inside_the_permitted_subspace():
    base = torch.zeros(1, 3, 2, dtype=DT)
    h = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=DT)
    x = torch.tensor(
        [
            [
                [1.0e40, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 1.5],
                [1.0e200, 1.0e200, 1.0e200],
            ]
        ],
        dtype=DT,
    )
    mask = torch.tensor([[True, True, True, True, False]])
    fit = ProtectedReadout(base, h, penalty=1.0, tolerance=0.0)
    before = fit.to_bytes()
    plan = fit.plan_coverage(x, count=2, available=mask)
    assert plan.indices.tolist() == [[2, 1]]
    torch.testing.assert_close(plan.risks, torch.tensor([[2.0, 1.2, 0.7]], dtype=DT))
    torch.testing.assert_close(plan.gains, torch.tensor([[0.8, 0.5]], dtype=DT))
    assert fit.to_bytes() == before
    assert fit.plan_probes(x, x[:, 1:2], count=1, available=mask).indices.item() == 1
    with pytest.raises(ValueError):
        fit.plan_coverage(x, count=4, available=mask)
    with pytest.raises(ValueError):
        fit.plan_coverage(x, count=1, available=mask.float())


@pytest.mark.parametrize("dtype", [DT, torch.float])
def test_coverage_continuation_and_rejection(dtype):
    b, h, x, y = inputs(dtype)
    f = ProtectedReadout(b, h, penalty=0.5, tolerance=1.0e-4)
    rng = f.plan_coverage(x, count=6)
    rows = torch.arange(len(x))[:, None]
    ix = rng.indices[:, :3]
    g = read(f.update(x[rows, ix], y[rows, ix]).to_bytes())
    mask = torch.ones(x.shape[:2], dtype=torch.bool).scatter_(1, ix, False)
    tail = g.plan_coverage(x, count=3, available=mask)
    assert torch.equal(rng.indices[:, 3:], tail.indices)
    torch.testing.assert_close(rng.risks[:, 3:], tail.risks)
    with pytest.raises(ValueError):
        f.plan_coverage(h, count=1)
    with pytest.raises(ValueError):
        f.plan_coverage(x, count=0)
    with pytest.raises(ValueError):
        f.plan_probes(x, None, count=1)
