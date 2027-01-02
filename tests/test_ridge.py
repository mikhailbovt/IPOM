import pytest
import torch

from ipom import Kernel, LocalMap, ridge


@pytest.mark.parametrize("case", [0, 1, 2])
def test_conditioned_regional_fit(case):
    gen = torch.Generator().manual_seed(801041 + case)
    x = torch.rand(497, 3, dtype=torch.double, generator=gen) * 2 - 1
    kernel = Kernel(64, seed=33009 + case, dtype=torch.double)
    port = LocalMap(64, 2, 1, seed=315 + case)
    with torch.no_grad():
        a = port.design(port.bind(kernel, x[:, :2], x[:, 2:]))
    if case == 2:
        a[:, 30:35] = a[:, :5]
    b = torch.randn(497, 14, dtype=torch.double, generator=gen)
    eye = torch.eye(a.size(1), dtype=a.dtype)
    y = ridge(a, b, penalty=1.0e-5, method="qr").weights
    padded = torch.vstack((b, b.new_zeros((len(eye), b.size(1)))))
    expected = torch.linalg.lstsq(
        torch.vstack((a, 1.0e-5**0.5 * eye)), padded, driver="gels"
    ).solution
    torch.testing.assert_close(y, expected, atol=1.0e-7, rtol=1.0e-7)


@pytest.mark.parametrize("n,m", [(1, 1), (4, 9), (7, 7), (12, 2)])
@pytest.mark.parametrize("dtype", [torch.double, torch.float32])
def test_rank_deficiency_and_small_underdetermined_systems(n, m, dtype):
    x = torch.ones(n, m, dtype=dtype)
    y = torch.ones(n, 3, dtype=dtype)
    expected = torch.full((m, 3), n / (n * m + 0.5), dtype=dtype)
    solution = ridge(x, y, penalty=0.5, method="qr")
    torch.testing.assert_close(solution.weights, expected)


@pytest.mark.parametrize("n,m", [(2, 4), (4, 2)])
def test_qr_gradients(n, m):
    g = torch.Generator().manual_seed(420)
    x = torch.randn(n, m, dtype=torch.double, generator=g, requires_grad=True)
    y = torch.randn(n, 2, dtype=torch.double, generator=g, requires_grad=True)

    def fit(a, b):
        return ridge(a, b, penalty=0.4, method="qr").weights

    assert torch.autograd.gradcheck(fit, (x, y))


@pytest.mark.parametrize("method", ["unknown", "QR", None, True])
def test_fail_closed_method(method):
    x = torch.ones(4, 2)
    with pytest.raises(ValueError):
        ridge(x, x, penalty=1.0, method=method)


@pytest.mark.parametrize("penalty", [1.0e-310, 1.0e100])
def test_float32_range(penalty):
    x = torch.ones(2, 1)
    with pytest.raises(ValueError):
        ridge(x, x, penalty=penalty, method="qr")
