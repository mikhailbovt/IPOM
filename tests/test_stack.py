import pytest
import torch

from ipom import KernelStack


@pytest.mark.parametrize("width", [1, 6, 17])
@pytest.mark.parametrize("depth", [1, 2, 7])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stacked_stream(width, depth, dtype):
    rng = torch.Generator().manual_seed(318)
    x = torch.rand((3, 13, width), generator=rng, dtype=dtype, requires_grad=True)
    mask = torch.randn((3, 13), generator=rng) > 0
    mask[2] = False
    stack = KernelStack(width, depth, seed=123, dtype=dtype)
    params = list(stack.parameters())
    assert sum(p.numel() for p in params) == stack.parameter_count(width, depth)
    assert len({p.untyped_storage().data_ptr() for p in params}) == len(params)
    initial = torch.rand(depth, 3, width, generator=rng, dtype=dtype, requires_grad=True)
    out, carry = stack(x, mask, initial)
    assert torch.equal(initial[:, 2], carry[:, 2])
    assert (
        len(torch.autograd.grad(out.sum() + carry.sum(), [x, initial, *params])) == len(params) + 2
    )
    step = initial
    values = []
    for i in range(x.size(1)):
        value, step = stack.step(x[:, i], mask[:, i], step)
        values.append(value)
    torch.testing.assert_close(step, carry, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(torch.stack(values, 1), out, rtol=2e-4, atol=2e-5)
    direct = stack(x, mask, initial, scan="associative")
    torch.testing.assert_close(direct.state, carry, rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("size", [(1, 3, 5), (0, 3, 4), (3, 0, 4), (4,), (2, 3, 1, 4)])
def test_bad_size(size):
    k = KernelStack(4, 2)
    with pytest.raises(ValueError):
        k(torch.zeros(size))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"depth": 0},
        {"depth": True},
        {"seed": 2**63 - 1},
        {"seed": -1},
        {"seed": 1.0},
    ],
)
def test_bad_contract(kwargs):
    with pytest.raises(ValueError):
        KernelStack(**{"width": 4, "depth": 2, **kwargs})


def test_no_wrong_state_or_activity():
    k = KernelStack(4, 2)
    x = torch.zeros(3, 5, 4)
    with pytest.raises(ValueError):
        k(x, state=torch.zeros(3, 2, 4))
    with pytest.raises(ValueError):
        k.step(x[:, 0], valid=torch.ones(3, 1, dtype=torch.bool))
    with pytest.raises(ValueError):
        k.step(x)
