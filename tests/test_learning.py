import pytest
import torch

from ipom import Estimate, Kernel, LocalMap, ridge


@pytest.mark.parametrize("width", [2, 7, 16])
def test_meta_gradients(width):
    d = torch.float64
    prng = torch.Generator().manual_seed(300)
    k = Kernel(width, dtype=d, seed=3)
    m = LocalMap(width, 2, 1, dtype=d, seed=7)

    def x(p):
        return torch.randn(20, p, generator=prng, dtype=d, requires_grad=True)

    obs, cmd, target = x(2), x(1), x(3)
    result = m.fit(k, obs, cmd, target, penalty=0.04)
    assert result.count == 20 and result.weights.shape == (3 * width + 1, 3)
    pred = m(k, x(2), x(1), result)
    derivatives = torch.autograd.grad(
        pred.square().sum(), [obs, cmd, target, *k.parameters(), *m.parameters()]
    )
    assert all(torch.isfinite(g).all() and bool(g.abs().sum()) for g in derivatives)
    frozen = result.detached()
    assert not frozen.weights.requires_grad
    assert frozen.weights.data_ptr() != result.weights.data_ptr()


@pytest.mark.parametrize("value", [0.0, -1.0, 1, True, float("inf"), float("nan")])
def test_invalid_scale(value):
    x = torch.ones(3, 2)
    with pytest.raises(ValueError):
        ridge(x, x, penalty=value)


def test_finite_differences():
    gen = torch.Generator().manual_seed(34)
    x, y = (
        torch.randn(4, i, generator=gen, dtype=torch.double, requires_grad=True) for i in (3, 2)
    )
    assert torch.autograd.gradcheck(lambda a, b: ridge(a, b, penalty=0.004).weights, (x, y))


def test_invalid_rows():
    x = torch.ones(3, 2)
    for invalid in (x[0], x[:1], x.double(), x * float("inf"), x[:, :0]):
        with pytest.raises(ValueError):
            ridge(x, invalid, penalty=0.5)
    with pytest.raises(ValueError):
        Estimate(torch.ones(2), 2, 0.2)
