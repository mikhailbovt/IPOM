"""Exact expectations, conditional histories, error handling and replay."""

import itertools

import pytest
import torch

from ipom import draw, terminal_credit

D = torch.double


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_explicit_tape_is_replayable_and_respects_boundaries(dtype):
    scores = torch.zeros(5, 4, dtype=dtype, requires_grad=True)
    tape = torch.tensor([0, 0.25, 0.5, 0.75, 0.999999], dtype=dtype)
    before = torch.get_rng_state()
    first = draw(scores, tape)
    again = draw(scores + 100, tape)
    assert first.tolist() == [0, 1, 2, 3, 3]
    assert torch.equal(first, again) and not first.requires_grad
    assert torch.equal(before, torch.get_rng_state())


def test_scalar_and_vanishing_bins():
    assert draw(torch.tensor([-1e6, 0.0, -1e6]), torch.tensor(0.0)).item() == 1


@pytest.mark.parametrize("slope", [-1.1, 0.0, 2.7])
def test_expected_gradient_exact_for_conditional_suffix_and_continuous_cost(slope):
    # Enumerate all 4 paths of a policy whose second action sees the first.
    # The expected gradient over 16 pairs must include the body derivative.
    theta = torch.tensor([slope, 0.23, -0.9, 1.43], dtype=D, requires_grad=True)
    paths = []
    for a, b in itertools.product(range(2), repeat=2):
        scores = torch.stack((theta[:2], theta[1 + a : 3 + a] + a * theta[:2]))
        decision = torch.tensor([a, b])
        prob = scores.softmax(-1)[torch.arange(2), decision].prod()
        cost = (theta[0] * (1 + a) - theta[-1] * b + (a - b)) ** 2
        paths.append((scores, decision, prob, cost))
    exact = sum(p * c for _, _, p, c in paths)
    expected = 0
    for left, right in itertools.product(paths, repeat=2):
        x, a, p, c = [torch.stack(pair) for pair in zip(left, right, strict=True)]
        estimate = terminal_credit(x[:, None], a[:, None], c[:, None])
        assert estimate.item() == c.mean().item()
        expected = expected + p.detach().prod() * estimate
    reference = torch.autograd.grad(exact, theta, retain_graph=True)[0]
    actual = torch.autograd.grad(expected, theta)[0]
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("samples", [2, 3, 6, 17])
def test_analytic_score_and_no_cross_batch_baseline(samples):
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(samples, 4, 3, 5, dtype=D, generator=gen, requires_grad=True)
    a = draw(x, torch.rand(x.shape[:-1], dtype=D, generator=gen))
    c = torch.randn(samples, 4, dtype=D, generator=gen, requires_grad=True)
    value = terminal_credit(x, a, c)
    dx, dc = torch.autograd.grad(value, (x, c))
    v = torch.stack([c[i] - torch.cat((c[:i], c[i + 1 :])).mean(0) for i in range(samples)])
    one = torch.nn.functional.one_hot(a, 5)
    torch.testing.assert_close(dx, (one - x.softmax(-1)) * v[..., None, None] / c.numel())
    torch.testing.assert_close(dc, torch.ones_like(c) / c.numel())
    constant = torch.arange(4, dtype=D).expand(samples, 4)
    assert not torch.autograd.grad(terminal_credit(x, a, constant), x)[0].count_nonzero()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        1,
        torch.tensor([1]),
        torch.zeros(()),
        torch.empty(0, 2),
        torch.zeros(2, 1),
        torch.tensor([0.0, torch.nan]),
        torch.tensor([torch.inf, 0.0]),
        torch.ones(3).to_sparse(),
    ],
)
def test_bad_logits(bad):
    with pytest.raises(ValueError):
        draw(bad, torch.tensor(0.0))
    with pytest.raises(ValueError):
        terminal_credit(bad, torch.zeros(1, dtype=torch.long), torch.zeros(1))


@pytest.mark.parametrize(
    "uniform",
    [
        None,
        torch.tensor([0.0, -1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.0, torch.nan]),
        torch.zeros(2, dtype=D),
        torch.tensor([0.0, 0.0], requires_grad=True),
        torch.zeros(1),
        torch.zeros(2, 1),
        torch.zeros(2, dtype=torch.int32),
    ],
)
def test_bad_tape(uniform):
    with pytest.raises(ValueError):
        draw(torch.ones(2, 3), uniform)


@pytest.mark.parametrize(
    "field, value",
    [
        (0, torch.ones(1, 2, 1, 3)),
        (0, torch.ones(2, 2, 3)),
        (1, None),
        (1, torch.ones(2, 2, 1)),
        (1, torch.ones(2, 2, dtype=torch.long)),
        (1, torch.full((2, 2, 1), -1)),
        (1, torch.full((2, 2, 1), 3)),
        (2, None),
        (2, torch.ones(2, 2, dtype=D)),
        (2, torch.ones(2, 2, 1)),
        (2, torch.full((2, 2), torch.inf)),
        (2, torch.full((2, 2), torch.nan)),
    ],
)
def test_bad_trajectory(field, value):
    data = [torch.zeros(2, 2, 1, 3), torch.zeros(2, 2, 1, dtype=torch.long), torch.zeros(2, 2)]
    data[field] = value
    with pytest.raises(ValueError):
        terminal_credit(*data)


def test_rejects_overflow_in_accumulation():
    with pytest.raises(ValueError):
        terminal_credit(
            torch.zeros(2, 2, 1, 3),
            torch.zeros(2, 2, 1, dtype=torch.long),
            torch.full((2, 2), torch.finfo(torch.float32).max),
        )


def test_rejects_single_trajectory_even_if_shapes_match():
    with pytest.raises(ValueError):
        terminal_credit(
            torch.zeros(1, 2, 1, 3), torch.zeros(1, 2, 1, dtype=torch.long), torch.ones(1, 2)
        )
