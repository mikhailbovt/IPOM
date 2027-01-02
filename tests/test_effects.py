import pytest
import torch

from ipom import DifferenceBank, Pairs


@pytest.mark.parametrize("count", [2, 6, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("branches", [1, 3])
def test_all_pairs(count, dtype, branches):
    g = torch.Generator().manual_seed(count)
    pairs = torch.tensor([(i, j) for i in range(count) for j in range(count) if i != j])
    data = Pairs(count, pairs)
    n = len(data)
    serial = data.encode()
    assert serial.numel() == n and serial.element_size() == 1
    other = Pairs.decode(count, serial)
    serial.zero_()
    assert torch.equal(torch.stack(other.indices(), 1), pairs)
    rows = torch.randn(2, count, 7, generator=g, dtype=dtype)
    bank = DifferenceBank(rows)
    rows.zero_()
    z = torch.randn(2, n, branches, 7, generator=g, dtype=dtype).transpose(1, 2).requires_grad_()
    gains = torch.randn(branches, n, generator=g, dtype=dtype, requires_grad=True)
    out = bank(z, data, gains)
    i, j = pairs.T
    ref = ((bank.rows[:, i] - bank.rows[:, j])[:, None] * z).sum(-1) * gains
    torch.testing.assert_close(out, ref)
    check = [bank.rows, gains, z]
    for got, expected in zip(
        torch.autograd.grad(out.sum(), check), torch.autograd.grad(ref.sum(), check), strict=True
    ):
        torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("idx", [[1, 1], [-1, 1], [3, 0], [0, 3], [0.5, 1], [], [1]])
def test_bad_pair(idx):
    with pytest.raises(ValueError):
        Pairs(3, torch.tensor([idx]))


@pytest.mark.parametrize("actions", [True, 1, 17, 2.0])
def test_bad_count(actions):
    with pytest.raises(ValueError):
        Pairs(actions, torch.tensor([[0, 1]]))
    with pytest.raises(ValueError):
        Pairs.decode(actions, torch.tensor([1], dtype=torch.uint8))


@pytest.mark.parametrize("code", [0, 4, 8, 9, 255])
def test_bad_restore(code):
    with pytest.raises(ValueError):
        Pairs.decode(3, torch.tensor([code], dtype=torch.uint8))


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros(1, 1, 1),
        torch.empty(0, 2, 2),
        torch.zeros(2, 2),
        torch.full((1, 2, 1), float("inf")),
        torch.ones(1, 2, 1, dtype=torch.long),
    ],
)
def test_bad_bank(bad):
    with pytest.raises(ValueError):
        DifferenceBank(bad)


def test_wrong_request_and_local_update():
    a = torch.tensor([[0, 1], [1, 2]])
    data = Pairs(3, a)
    bank = DifferenceBank(torch.ones(1, 3, 4))
    a.zero_()
    z = torch.ones(1, 2, 2, 4)
    g = torch.tensor([[0.5, 1.0], [-1.0, 1.0]])
    out = bank(z, data, g)
    with torch.no_grad():
        bank.rows[:, 0] += 1
    assert torch.equal(bank(z, data, g) - out, torch.tensor([[[2.0, 0.0], [-4.0, 0.0]]]))
    for values in [
        (z, data, g.double()),
        (z[..., :3], data, g),
        (z, data, g[:1]),
        (z.double(), data, g),
        (z, Pairs(2, torch.tensor([[0, 1]])), g),
    ]:
        with pytest.raises(ValueError):
            bank(*values)
