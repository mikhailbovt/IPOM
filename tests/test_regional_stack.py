"""Flat carries, exact action alternatives and full-depth gradients."""

import pytest
import torch

import ipom

D = torch.double


def numbers(*shape, key=3, dtype=D):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(key), dtype=dtype)


@pytest.mark.parametrize("layers", [1, 2, 5])
@pytest.mark.parametrize("dtype", [torch.float32, D])
@pytest.mark.parametrize("scan", ["serial", "unbound", "associative"])
def test_all_lanes(layers, dtype, scan):
    base = ipom.KernelStack(8, layers, dtype=dtype, seed=18)
    net = base.regional()
    assert net.carry_width == 8 * layers
    assert all(p is q for p, q in zip(net.parameters(), base.parameters(), strict=True))
    x = numbers(3, 7, 8, dtype=dtype).requires_grad_()
    z = numbers(3, layers, 8, key=13, dtype=dtype).transpose(0, 1).requires_grad_()
    keep = numbers(3, 7) > 0
    seed = net.pack(z)
    for i in range(layers):
        assert torch.equal(seed[:, 8 * i : 8 * i + 8], z[i])
    assert torch.equal(net.unpack(seed), z)
    one, h = base(x, keep, z, scan=scan)
    other, g = net(x, keep, seed, scan=scan)
    assert torch.equal(one, other) and torch.equal(z, net.unpack(seed))
    assert torch.equal(g, net.pack(h))
    variables = (*base.parameters(), x, z)
    old = torch.autograd.grad(one.sum() + h.square().sum(), variables)
    new = torch.autograd.grad(other.sum() + g.square().sum(), variables)
    for a, b in zip(old, new, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("depth", [1, 3])
def test_common_requests(depth):
    k = ipom.KernelStack(8, depth, seed=9, dtype=D).regional()
    b = ipom.CommonReason(8, 2, 4, 3, seed=5, dtype=D)
    x, u = numbers(2, 3, 2), numbers(2, 3, 5, 4, key=11)
    h = numbers(2, 3, k.carry_width, key=14)
    all_results = b.alternatives(k, x, u, h)
    assert all_results.state.shape == (2, 3, 5, depth * 8)
    for i in range(5):
        single = b(k, x, u[:, :, i], state=h)
        for p, q in zip(all_results, single, strict=True):
            torch.testing.assert_close(p[:, :, i], q)
    with pytest.raises(ValueError):
        b.alternatives(k, x, u, h[..., :-1])
    with pytest.raises(ValueError):
        b(k, x, u[:, :, 0], h[..., :-1])


@pytest.mark.parametrize("depth", [1, 2, 6])
def test_messages(depth):
    k = ipom.KernelStack(8, depth, seed=10, dtype=D).regional()
    b = ipom.Endpoint(8, 4, 3, 2, opening=4, private=1, seed=8, dtype=D)
    x, u = numbers(7, 4), numbers(7, 1, key=11)
    first = b.begin(k, x, u)
    all_results = b.alternatives(k, first.state, limit=21)
    assert all_results.state.shape == (7, 3, depth * 8)
    for i in range(3):
        single = b.receive(k, first.state, torch.full((7,), i))
        torch.testing.assert_close(single.logits, all_results.logits[:, i])
        torch.testing.assert_close(single.state, all_results.state[:, i])
    if depth == 1:
        old = b.begin(k.stack.layers[0], x, u)
        assert all(torch.equal(a, z) for a, z in zip(first, old, strict=True))
        each = b.alternatives(k.stack.layers[0], old.state, limit=21)
        assert all(torch.equal(a, z) for a, z in zip(each, all_results, strict=True))
    with pytest.raises(ValueError):
        b.receive(k, first.state[:, :-1], torch.zeros(7, dtype=torch.long))
    with pytest.raises(ValueError):
        b.alternatives(None, first.state, limit=21)


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_roundtrip(depth):
    original = ipom.KernelStack(6, depth, seed=723, dtype=D).regional()
    package = ipom.Package.kernel(original, "1")
    data = ipom.decode(package.block)
    copied = ipom.RegionalStack.from_tensors(data)
    x = numbers(3, 4, 6)
    assert package.component.implementation == ipom.RegionalStack.profile
    assert torch.equal(original(x).values, copied(x).values)
    assert torch.equal(original(x).state, copied(x).state)
    for a, b in zip(original.parameters(), copied.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    with pytest.raises(ValueError):
        ipom.Kernel.from_tensors(data)
    with pytest.raises(ValueError):
        ipom.Package.kernel(original.stack, "1")
    with pytest.raises(ValueError):
        ipom.RegionalStack.from_tensors(data["layers"][0])


@pytest.mark.parametrize("field", ["layers", "width", "depth", "extra", "dtype", "bad", "bias"])
def test_bad_layout(field):
    net = ipom.KernelStack(8, 2, dtype=D).regional()
    p = ipom.decode(ipom.Package.kernel(net, "1").block)
    if field == "layers":
        p["layers"].pop()
    elif field == "width":
        p["width"] = 4
    elif field in ("depth", "extra"):
        p[field] = True
    elif field == "dtype":
        p["layers"][1] = {k: v.float() for k, v in p["layers"][1].items()}
    elif field == "bad":
        p["layers"][1]["write"][0, 0] = torch.nan
    else:
        del p["layers"][1]["expand_b"]
    with pytest.raises(ValueError):
        ipom.RegionalStack.from_tensors(p)


@pytest.mark.parametrize("bad", [None, torch.ones(3, 4), torch.ones(1, 3, 4), torch.ones(0, 16)])
def test_missing_layer(bad):
    net = ipom.KernelStack(8, 2).regional()
    with pytest.raises(ValueError):
        net.pack(bad)
    with pytest.raises(ValueError):
        net.unpack(bad)


def test_alias_is_not_a_deeper_network():
    raw = ipom.KernelStack(4, 2)
    raw.layers[1] = raw.layers[0]
    with pytest.raises(ValueError):
        raw.regional()
    raw = ipom.KernelStack(4, 2)
    raw.layers[1].weights["write"] = torch.nn.Parameter(raw.layers[0].weights["write"].detach())
    with pytest.raises(ValueError):
        raw.regional()
    with pytest.raises(ValueError):
        ipom.KernelStack(4, 2).half().regional()
