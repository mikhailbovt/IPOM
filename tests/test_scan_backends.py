"""Reference-level tests must run without a compiler or a prebuilt library."""

from pathlib import Path

import pytest
import torch

from ipom import CommonReason, KernelStack, NativeScan, build_scan
from ipom.core import affine_scan_serial, affine_scan_unbound


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("length", [1, 2, 5, 32, 97])
@pytest.mark.parametrize("width", [1, 9])
def test_ordered_adjoint(dtype, length, width):
    cpu = torch.Generator().manual_seed(993)
    a, b = [torch.randn((2, width, length), generator=cpu, dtype=dtype).mT for _ in range(2)]
    a[0, ::2] = 0
    a[1, 1::2] = 1
    h = torch.randn((2, width), generator=cpu, dtype=dtype)
    inputs = [v.requires_grad_() for v in (a, b, h)]

    def evaluate(scan):
        y, last = scan(*inputs)
        # In the kernel the last carry is read directly from the trajectory.
        loss = y.square().sum() + y[:, -1].sum()
        return y, last, *torch.autograd.grad(loss, inputs)

    reference = evaluate(affine_scan_serial)
    candidate = evaluate(affine_scan_unbound)
    for first, second in zip(reference, candidate, strict=True):
        assert torch.equal(first, second)


@pytest.mark.parametrize("scan", [affine_scan_serial, affine_scan_unbound])
def test_zero_length_carry_identity(scan):
    empty = torch.empty(3, 0, 7)
    before = torch.zeros(3, 7)
    y, last = scan(empty, empty, before)
    assert last is before
    assert y.shape == empty.shape


@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
def test_step_and_shared_bridge(scan):
    dtype = torch.float64
    stack = KernelStack(8, 3, dtype=dtype)
    bridge = CommonReason(8, 3, 2, 1, dtype=dtype)
    x = torch.arange(16, dtype=dtype).reshape(2, 8) / 16
    mask = torch.tensor([True, False])
    y, h = stack.step(x, valid=mask, scan=scan)
    ref = stack(x[:, None], mask[:, None])
    assert torch.equal(y, ref.values[:, 0])
    assert torch.equal(h, ref.state)
    args = (stack.layers[-1], x[:, :3], x[:, 3:5], h[-1])
    assert torch.equal(bridge(*args, scan=scan).value, bridge(*args).value)


def test_no_implicit_build_or_load(tmp_path):
    bad = tmp_path / "untrusted"
    bad.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="digest mismatch"):
        NativeScan(bad, expected="unknown")
    with pytest.raises(ValueError, match="absolute"):
        NativeScan(Path(bad.name), expected="unknown")
    target = tmp_path / "build"
    with pytest.raises(ValueError, match="digest mismatch"):
        build_scan(target, compiler=bad, expected="unknown")
    assert not target.exists()
    with pytest.raises(ValueError, match="absolute"):
        build_scan(Path("relative"), compiler=bad, expected="unknown")
    with pytest.raises(ValueError, match="unknown scan"):
        KernelStack(8, 1)(torch.ones(1, 2, 8), scan="native")
