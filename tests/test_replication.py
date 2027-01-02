import pytest
import torch

from ipom import CommonReason, Kernel, Replication


@pytest.mark.parametrize("factor", [2, 3, 5])
@pytest.mark.parametrize("scan", ["serial", "associative"])
@pytest.mark.parametrize("noise", [0.0, 0.65])
def test_lift_preserves_marked_stream_and_pulled_back_vjp(factor, scan, noise):
    gen = torch.Generator().manual_seed(37)
    x = torch.randn((4, 9, 7), generator=gen, dtype=torch.float64, requires_grad=True)
    h = torch.randn((4, 7), generator=gen, dtype=torch.float64, requires_grad=True)
    mask = torch.arange(36).view(4, 9) % 3 != 0
    mask[0] = False
    old = Kernel(7, hidden=11, rank=4, seed=9, dtype=x.dtype)
    with torch.no_grad():
        for name, parameter in old.weights.items():
            if name.endswith("_b"):
                parameter.normal_(generator=gen)
    op = Replication(7, factor, seed=77, noise=noise)
    new = op.kernel(old)
    raw = old.trace(x, mask, h, scan=scan)
    full = new.trace(op.lift(x), mask, op.lift(h), scan=scan)
    for a, b in zip(raw, full, strict=True):
        torch.testing.assert_close(op.lift(a), b, atol=1e-10, rtol=1e-10)
    a = torch.autograd.grad(sum(v.square().sum() for v in raw), (x, h))
    b = torch.autograd.grad(sum(op.contract(v).square().sum() for v in full), (x, h))
    torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-9)
    assert not any(p.grad is not None for p in old.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("noise", [0.0, 0.65])
def test_shared_and_private_paths(dtype, noise):
    k, p = Kernel(6, dtype=dtype), CommonReason(6, 4, 3, 2, seed=5, dtype=dtype)
    k.eval()
    p.weights["reason"].requires_grad_(False)
    op = Replication(6, 4, noise, 11)
    gen = torch.Generator().manual_seed(41)
    x, u, h = [torch.randn(2, 3, n, generator=gen, dtype=dtype) for n in (4, 3, 6)]
    g, q = op.kernel(k), op.bridge(p)
    a, b = p(k, x, u, h), q(g, x, u, op.lift(h))
    torch.testing.assert_close(a.value, b.value)
    for x1, y1 in zip(a[1:], b[1:], strict=True):
        torch.testing.assert_close(op.lift(x1), y1)
    assert not g.training and q.training and not q.weights["reason"].requires_grad
    assert g.weights["flow"].data_ptr() != k.weights["flow"].data_ptr()
    assert g.weights["flow"].equal(op.kernel(k).weights["flow"])
    assert g.weights["flow"][:6].equal(g.weights["flow"][6:12]) == (noise == 0)
    q(g, x, u, op.lift(h)).value.square().sum().backward()
    assert all(part.grad is None for part in list(p.parameters()) + list(k.parameters()))
    delta = q.weights["observe"].grad
    assert torch.allclose(delta[:, :6], delta[:, 6:12]) == (noise == 0)


@pytest.mark.parametrize(
    "bad",
    [
        dict(width=True),
        dict(factor=1),
        dict(factor=2.0),
        dict(noise=-1.0),
        dict(noise=float("nan")),
        dict(noise=True),
        dict(seed=-3),
        dict(seed=True),
        dict(seed=2**63 - 1),
        dict(profile="other"),
    ],
)
def test_invalid_embedding(bad):
    with pytest.raises(ValueError):
        Replication(**({"width": 5, "factor": 3} | bad))


@pytest.mark.parametrize(
    "x",
    [
        torch.empty(0, 5),
        torch.ones(4),
        torch.tensor(1.0),
        torch.arange(5),
        torch.full((5,), torch.inf),
        None,
    ],
)
def test_incompatible_carry(x):
    with pytest.raises(ValueError):
        Replication(5, 3).lift(x)


def test_incompatible_profile_and_poisoned_source():
    op = Replication(4, 2)
    k = Kernel(4)
    with pytest.raises(ValueError):
        op.bridge(CommonReason(6, 1, 1, 1))
    with pytest.raises(ValueError):
        op.kernel(Kernel(5))
    with pytest.raises(ValueError):
        op.contract(torch.ones(4))
    with torch.no_grad():
        k.weights["expand"][0, 0] = torch.nan
    with pytest.raises(ValueError):
        op.kernel(k)


def test_gate_and_value_must_stay_separate():
    op = Replication(5, 3)
    old = Kernel(5, seed=1)
    wrong = op.kernel(old)
    x = torch.arange(10, dtype=torch.float32).view(1, 2, 5)
    with torch.no_grad():
        wrong.weights["expand"].copy_(old.weights["expand"].repeat(3, 3) / 3)
    assert not torch.allclose(op.lift(old(x).values), wrong(op.lift(x)).values)
