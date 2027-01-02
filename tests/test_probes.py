"""Probe choice, counterfactual isolation and numeric contracts."""

from hashlib import sha256

import pytest
import torch

from ipom import OnlineRidge, ProbePlan


def start(batch=1, dtype=torch.float64):
    return OnlineRidge.empty(2, 1, batch=batch, penalty=1.0, dtype=dtype)


def sample():
    return torch.tensor([[[0.0, 8.0], [1.0, 0.0], [0.25, 0.25]]], dtype=torch.float64)


def test_question_controls_choice():
    init, x = start(), sample()
    before = init.to_bytes()
    directions = torch.eye(2, dtype=x.dtype)[None]
    first = init.plan_probes(x, directions[:, :1], count=1)
    second = init.plan_probes(x, directions[:, 1:], count=1)
    assert isinstance(first, ProbePlan)
    assert first.indices.item() == 1 and second.indices.item() == 0
    assert first.gains.item() == 0.5 and second.gains.item() == pytest.approx(64 / 65)
    assert init.to_bytes() == before


def test_multiple_lanes_zero_ties_and_permissions():
    x = sample().expand(2, -1, -1)
    available = torch.tensor([[False, True, True], [True, True, False]])
    legal = available.clone()
    plan = start(2).plan_probes(x, x * 0, count=2, available=available)
    assert plan.indices.tolist() == [[1, 2], [0, 1]]
    assert torch.equal(legal, available)
    assert not plan.gains.count_nonzero() and not plan.risks.count_nonzero()
    assert plan.risks.shape == (2, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_incremental_design_after_restart_and_candidate_permutation(dtype):
    x = sample().to(dtype)
    init = start(dtype=dtype).update(x[:, 2:], x[:, 2:, :1])
    raw = init.to_bytes()
    other = OnlineRidge.restore(raw, expected=sha256(raw).hexdigest())
    d = x[:, :2].flip(-1)
    order = torch.tensor([2, 0, 1])
    all_at_once = init.plan_probes(x, d, count=3)
    after = other.plan_probes(x[:, order], d, count=3)
    assert torch.equal(all_at_once.indices, order[after.indices])
    assert torch.equal(all_at_once.risks, after.risks)
    selected = all_at_once.indices[0, 0].item()
    learned = init.update(x[:, [selected]], x[:, [selected], :1])
    subset = [i for i in range(3) if i != selected]
    next_plan = learned.plan_probes(x[:, subset], d, count=2)
    assert all_at_once.indices[0, 1:].tolist() == [subset[i] for i in next_plan.indices[0]]
    torch.testing.assert_close(all_at_once.gains[:, 1:], next_plan.gains)
    torch.testing.assert_close(all_at_once.risks.diff(dim=1), -all_at_once.gains)
    assert init.to_bytes() == raw


def test_locked_row_cannot_change_range_or_gradients():
    x = sample()
    x[0, 0, :] = 1e300
    x.requires_grad_()
    mask = torch.tensor([[False, True, True]])
    plan = start().plan_probes(x, sample(), count=2, available=mask)
    plan.gains.sum().backward()
    assert torch.isfinite(x.grad).all() and not x.grad[0, 0].count_nonzero()


def test_fixed_order_local_derivatives():
    history = torch.tensor([[[0.6, -0.2]]], dtype=torch.float64, requires_grad=True)
    x = sample().requires_grad_()
    d = torch.tensor([[[0.2, 1.0], [0.8, 0.7]]], dtype=x.dtype, requires_grad=True)

    def losses(features, options, goals):
        fitted = start().update(features, features[:, :, :1])
        plan = fitted.plan_probes(options, goals, count=2)
        return plan.gains, plan.risks

    assert torch.autograd.gradcheck(losses, (history, x, d))


@pytest.mark.parametrize("count", [-1, 0, 4, 1.0, True, None])
def test_bad_count(count):
    with pytest.raises(ValueError):
        start().plan_probes(sample(), sample(), count=count)


@pytest.mark.parametrize(
    "mask",
    [
        [[1, 1, 1]],
        torch.ones(1, 3),
        torch.ones(3, dtype=torch.bool),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.ones(2, 3, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
        torch.tensor([[True, False, False]]),
        torch.ones(1, 3, dtype=torch.bool).to_sparse(),
    ],
)
def test_bad_availability(mask):
    with pytest.raises(ValueError):
        start().plan_probes(sample(), sample(), count=2, available=mask)


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        sample()[0],
        sample().float(),
        sample()[:, :0],
        sample()[:, :, :1],
        sample().expand(2, -1, -1),
        sample().to_sparse(),
        sample() * torch.nan,
        torch.full_like(sample(), torch.inf),
    ],
)
def test_bad_features(invalid):
    with pytest.raises(ValueError):
        start().plan_probes(invalid, sample(), count=1)
    with pytest.raises(ValueError):
        start().plan_probes(sample(), invalid, count=1)


def test_numerical_range():
    with pytest.raises(FloatingPointError):
        start().plan_probes(sample() * 1e210, sample(), count=1)
    with pytest.raises(FloatingPointError):
        start().plan_probes(sample(), sample() * 1e210, count=1)
