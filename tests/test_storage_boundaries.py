"""Physical carry bounds and differentiable continuation across chunks."""

import io

import pytest
import torch

from ipom import Kernel, KernelStack


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("ticks", [1, 2, 127])
def test_boundary_owns_only_one_carry(scan, dtype, batch, ticks):
    k = Kernel(7, dtype=dtype, seed=63)
    gen = torch.Generator().manual_seed(51)
    x = torch.randn(batch, ticks, 7, generator=gen, dtype=dtype)
    h = torch.randn(batch, 7, generator=gen, dtype=dtype)
    original = h.clone()
    mask = torch.rand(batch, ticks, generator=gen) > 0.4
    mask[0] = False
    with torch.inference_mode():
        y, state = k(x, mask, h, scan=scan)
        _, trace = k.trace(x, mask, h, scan=scan)
        assert torch.equal(state, trace[:, -1])
        assert torch.equal(state[0], original[0])
        assert state.untyped_storage().nbytes() == batch * 7 * x.element_size()
        assert state.storage_offset() == 0
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        saved = torch.load(stream, weights_only=True)
        assert torch.equal(saved, state)
        assert saved.untyped_storage().nbytes() == state.numel() * state.element_size()
        state.add_(1)
        assert torch.equal(original, h)
        assert torch.equal(k(x, mask, h, scan=scan).values, y)


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
@pytest.mark.parametrize("depth", [1, 3])
def test_carry_gradients_cross_chunk_boundary(scan, depth):
    model = KernelStack(5, depth, dtype=torch.float64, seed=191)
    gen = torch.Generator().manual_seed(195)
    x = torch.randn(3, 17, 5, generator=gen, dtype=torch.float64).requires_grad_()
    h = torch.randn(depth, 3, 5, generator=gen, dtype=torch.float64).requires_grad_()
    mask = torch.rand(3, 17, generator=gen) > 0.25
    mask[:, 8] = True
    mask[0, 9:] = False

    def read(last):
        loss = last.values[:, -1].sum() + last.state.square().mean()
        return torch.autograd.grad(loss, (x, h, *model.parameters()))

    expected = model(x, mask, h, scan=scan)
    left = model(x[:, :9], mask[:, :9], h, scan=scan)
    actual = model(x[:, 9:], mask[:, 9:], left.state, scan=scan)
    torch.testing.assert_close(expected.state, actual.state)
    torch.testing.assert_close(expected.values[:, 9:], actual.values)
    full, split = read(expected), read(actual)
    assert split[0][:, :9].count_nonzero()
    for a, b in zip(full, split, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
