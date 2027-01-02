"""Finite menus, branching gradients, independent carries and numerical limits."""

import math

import pytest
import torch

from ipom import CommonReason, Kernel, expected_cost


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("count,carry", [(1, True), (5, False), (9, True), (22, False)])
def test_fork_and_vjp(scan, dtype, count, carry):
    gen = torch.Generator().manual_seed(77839 + count)
    kernel = Kernel(13, hidden=9, rank=7, seed=87, dtype=dtype)
    ports = CommonReason(13, 4, 7, 3, seed=12, dtype=dtype)

    def data(*shape):
        return torch.randn(*shape, generator=gen, dtype=dtype, requires_grad=True)

    obs = data(3, 2, 4).transpose(0, 1)
    requests = data(count, 2, 3, 7).movedim(0, 2)
    state = data(2, 3, 13) if carry else None
    args = [obs, requests, *kernel.parameters(), *ports.parameters()]
    if carry:
        args.append(state)
    original = [t.detach().clone() for t in args]
    single = ports.alternatives(kernel, obs, requests, state, scan=scan)
    reference = ports(
        kernel,
        obs.unsqueeze(-2).expand(-1, -1, count, -1),
        requests,
        state.unsqueeze(-2).expand(-1, -1, count, -1) if carry else None,
        scan=scan,
    )
    tol = 2e-10 if dtype == torch.float64 else 2e-4
    for actual, expected in zip(single, reference, strict=True):
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    v = [data(*t.shape).detach() for t in reference]
    new = torch.autograd.grad(single, args, grad_outputs=v)
    old = torch.autograd.grad(reference, args, grad_outputs=v)
    for a, b in zip(new, old, strict=True):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    assert all(torch.equal(a, b) for a, b in zip(args, original, strict=True))
    if count > 1:
        for field in single:
            independent = field[..., 1, :].detach().clone()
            with torch.no_grad():
                field[..., 0, :].fill_(100)
            assert torch.equal(field[..., 1, :], independent)


@pytest.mark.parametrize(
    "a,b,c",
    [
        ((4,), (2, 5), None),
        ((3, 4), (2, 5), None),
        ((3, 4), (3, 2, 4), None),
        ((3, 4), (3, 0, 5), None),
        ((3, 4), (3, 2, 5), (3, 2, 8)),
        ((3, 4), (3, 2, 5), (3, 7)),
        ((3, 3), (3, 2, 5), None),
        ((3, 4), (2, 2, 5), None),
        ((0, 4), (0, 2, 5), None),
    ],
)
def test_context_contract(a, b, c):
    with pytest.raises(ValueError):
        CommonReason(8, 4, 5, 1).alternatives(
            Kernel(8), torch.zeros(a), torch.zeros(b), torch.zeros(c) if c else None
        )


def test_explicit_work():
    kernel = Kernel(8)
    bridge = CommonReason(8, 4, 5, 1)
    calls = []
    handle = kernel.register_forward_pre_hook(lambda module, xs: calls.append(xs[0].shape[:2]))
    try:
        bridge.alternatives(kernel, torch.ones(6, 4), torch.ones(6, 22, 5))
        assert calls == [(6, 1), (132, 1)]
    finally:
        handle.remove()


@pytest.mark.parametrize("dims", [(3,), (4, 9), (2, 5, 4)])
@pytest.mark.parametrize("temp", [0.0, 0.1, 2.0])
def test_expectation_and_both_gradients(dims, temp):
    g = torch.Generator().manual_seed(195)
    x = torch.randn(*dims, dtype=torch.double, generator=g, requires_grad=True)
    cost = torch.randn(*dims, dtype=torch.double, generator=g, requires_grad=True)
    p = x.detach().softmax(-1)
    effective = cost.detach() + temp * p.log()
    mean = torch.einsum("...i,...i->...", p, effective)
    loss = expected_cost(x, cost, entropy=temp)
    torch.testing.assert_close(loss, mean.mean())
    dx, dc = torch.autograd.grad(loss, (x, cost))
    torch.testing.assert_close(dx, p * (effective - mean.unsqueeze(-1)) / mean.numel())
    torch.testing.assert_close(dc, p / mean.numel())


@pytest.mark.parametrize("temp", [-1.0, math.inf, math.nan, 1, False])
def test_bad_weight(temp):
    with pytest.raises(ValueError):
        expected_cost(torch.ones(3), torch.ones(3), entropy=temp)


@pytest.mark.parametrize(
    "bad",
    [
        torch.ones(3),
        torch.ones(2, 3, dtype=torch.double),
        torch.ones(2, 3, dtype=torch.long),
        torch.full((2, 3), math.inf),
        torch.full((2, 3), math.nan),
        None,
    ],
)
def test_invalid_menu(bad):
    with pytest.raises(ValueError):
        expected_cost(torch.ones(2, 3), bad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_limits(dtype):
    high = torch.finfo(dtype).max
    logits = torch.tensor([high, -high, high], dtype=dtype, requires_grad=True)
    cost = torch.tensor([2.0, -100.0, 4.0], dtype=dtype)
    value = expected_cost(logits, cost, entropy=0.3)
    torch.testing.assert_close(value, logits.new_tensor(3.0 - 0.3 * math.log(2.0)))
    (grad,) = torch.autograd.grad(value, logits)
    torch.testing.assert_close(grad, logits.new_tensor([-0.5, 0.0, 0.5]))
