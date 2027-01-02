"""Conformance checks for the residual stream and the typed two-pass bridge."""

import pytest
import torch
from torch.func import functional_call

from ipom import CommonReason, Kernel


def data(n: int, t: int, d: int, dtype=torch.float64):
    return torch.randn(n, t, d, dtype=dtype, generator=torch.Generator().manual_seed(n * t + d))


@pytest.mark.parametrize("width,hidden,rank", [(1, 3, 1), (6, 13, 5), (48, 48, 48)])
@pytest.mark.parametrize("time", [1, 3, 11, 38, 137])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_frozen_context(width, hidden, rank, time, dtype):
    k = Kernel(width, rank=rank, hidden=hidden, dtype=dtype, seed=187)
    x = data(3, time, width, dtype).requires_grad_()
    h = data(3, 2, width, dtype)[:, 0].requires_grad_()
    valid = data(3, time, 1, dtype).squeeze(-1) > -0.4
    valid[0] = False
    params = (x, h, *k.parameters())
    a = k(x, valid, h)
    b = k(x, valid, h, scan="associative")
    assert torch.equal(a.state[0], h[0])
    assert torch.equal(b.state[0], h[0])
    u = torch.autograd.grad(a.values.sum() + a.state.sum(), params)
    v = torch.autograd.grad(b.values.sum() + b.state.sum(), params)
    tol = 0.0003 if dtype == torch.float32 else 1e-10
    for left, right in zip((*a, *u), (*b, *v), strict=True):
        torch.testing.assert_close(left, right, rtol=tol, atol=tol)


@pytest.mark.parametrize("cut", [1, 2, 7, 15, 16, 17, 23, 31, 35])
def test_resume(cut):
    k = Kernel(11, hidden=6, rank=2, dtype=torch.float64)
    x = data(2, 36, 11)
    m = data(2, 36, 1)[:, :, 0] < 0.4
    expect = k(x, m)
    left = k(x[:, :cut], m[:, :cut])
    fresh = Kernel.from_tensors(dict(k.weights.items()))
    right = fresh(x[:, cut:], m[:, cut:], left.state)
    torch.testing.assert_close(expect.values, torch.cat([left.values, right.values], 1))
    torch.testing.assert_close(expect.state, right.state)
    assert all(p.data_ptr() != fresh.weights[key].data_ptr() for key, p in k.weights.items())


@pytest.mark.parametrize("name", ["expand", "flow", "write_b", "decay", "project"])
@pytest.mark.parametrize("error", ["missing", "extra", "nan", "size", "dtype"])
def test_weight_contract(name, error):
    k = Kernel(12)
    source = {key: value.detach().clone() for key, value in k.weights.items()}
    if error == "missing":
        del source[name]
    elif error == "extra":
        source["other"] = source[name]
    elif error == "nan":
        source[name].view(-1)[0] = float("nan")
    elif error == "size":
        source[name] = source[name][:-1]
    else:
        source[name] = source[name].long()
    with pytest.raises(ValueError):
        Kernel.from_tensors(source)


def test_finite_difference():
    k = Kernel(3, rank=2, hidden=4, dtype=torch.float64)
    x = data(2, 3, 3).requires_grad_()
    h = data(2, 2, 3)[:, 1].requires_grad_()
    m = torch.tensor([[True, False, True], [False, False, True]])
    weights = dict(k.named_parameters())

    def evaluate(x, h, *args):
        params = dict(zip(weights, args, strict=True))
        return tuple(functional_call(k, params, (x, m, h)))

    assert torch.autograd.gradcheck(evaluate, (x, h, *weights.values()), fast_mode=True)


def test_shared_parameter_gradient_and_private_carry():
    k = Kernel(8)
    ports = [CommonReason(8, 3, 2, 1, seed=i) for i in range(2)]
    z = data(3, 9, 5)
    outputs = [p(k, z[..., :3], z[..., 3:]) for p in ports]
    assert all(y.detail().shape == (3, 9, 24) for y in outputs)
    assert outputs[0].state.data_ptr() != outputs[1].state.data_ptr()
    losses = [v.value.square().sum() for v in outputs]
    gradients = [
        torch.autograd.grad(loss, tuple(k.parameters()), retain_graph=True) for loss in losses
    ]
    sum(losses).backward()
    for a, b, w in zip(*gradients, k.parameters(), strict=True):
        torch.testing.assert_close(a + b, w.grad)
        assert a.abs().max() > 0 and b.abs().max() > 0


def test_direction_and_scope():
    k = Kernel(9, seed=1)
    port = CommonReason(9, 2, 3, 2, seed=44)
    z = data(5, 7, 5).requires_grad_()
    first = port(k, z[..., :2], z[..., 2:])
    changed = z.detach().clone()
    changed[2, 3, 2:] *= -1
    second = port(k, changed[..., :2], changed[..., 2:])
    assert torch.equal(first.common, second.common)
    assert not torch.equal(first.reason[2, 3], second.reason[2, 3])
    mask = torch.ones((5, 7), dtype=torch.bool)
    mask[2, 3] = False
    assert torch.equal(first.value[mask], second.value[mask])
    derivative = torch.autograd.grad(first.value[2, 3].sum(), z)[0]
    assert derivative[mask].count_nonzero() == 0 and derivative[2, 3].count_nonzero() == 5


def test_atomic_bridge_snapshot():
    port = CommonReason(9, 2, 3, 2)
    old = {k: w.detach().clone() for k, w in port.weights.items()}
    new = {k: w + 1 for k, w in old.items()}
    new["features_b"] = torch.zeros(10)
    with pytest.raises(ValueError):
        port.install(new)
    assert all(torch.equal(w, old[k]) for k, w in port.weights.items())


@pytest.mark.parametrize("setting", ["rank", "mask", "short", "carry", "empty", "type", "scan"])
def test_bad_lane(setting):
    with pytest.raises(ValueError):
        k = Kernel(8, rank=9 if setting == "rank" else 3)
        k(
            data(2, 0 if setting == "empty" else 9, 7 if setting == "short" else 8),
            valid=torch.ones(2, 9) if setting == "mask" else None,
            state=torch.zeros(2, 8 if setting == "type" else 7)
            if setting in ("carry", "type")
            else None,
            scan="unsafe" if setting == "scan" else "serial",
        )
