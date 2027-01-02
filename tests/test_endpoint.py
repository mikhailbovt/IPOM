import pytest
import torch

from ipom import Endpoint, Kernel, read_symbol


@pytest.mark.parametrize("kind", [torch.float, torch.double])
@pytest.mark.parametrize("count", [1, 2, 5, 8])
@pytest.mark.parametrize("side", [0, 2])
def test_private_side_and_discrete_interface(kind, count, side):
    g = torch.Generator().manual_seed(77)
    model = Endpoint(7, 3, count, 2, opening=4, private=side, seed=18, dtype=kind)
    kernel = Kernel(7, seed=911, dtype=kind)
    x = torch.randn(5, 3, generator=g, dtype=kind)
    extra = torch.randn(5, 2, generator=g, dtype=kind, requires_grad=True) if side else None
    start = model.begin(kernel, x, extra)
    if side:
        alt = model.begin(kernel, x, -extra)
        assert torch.equal(start.logits, alt.logits) and not torch.equal(start.state, alt.state)
        assert torch.autograd.grad(start.logits.sum(), extra, allow_unused=True) == (None,)
    assert start.select().shape == (5,)
    assert start.select().dtype == torch.long
    menu = model.alternatives(kernel, start.state, limit=count * len(x))
    assert menu.logits.shape == (5, count, 2) and menu.state.shape == (5, count, 7)
    for i in range(count):
        code = torch.full((5, 1), float(i), dtype=kind)
        actual = model.receive(kernel, start.state, read_symbol(code, count))
        torch.testing.assert_close(actual.state, menu.state[:, i])
        torch.testing.assert_close(actual.logits, menu.logits[:, i])
    params = (*kernel.parameters(), *model.parameters())
    grads = torch.autograd.grad(start.logits.square().mean() + menu.logits.sum(), params)
    assert all(v.isfinite().all() for v in grads)
    assert any(v.abs().sum() > 0 for v in grads[:10])
    assert any(v.abs().sum() > 0 for v in grads[10:])


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor([[1]]),
        torch.tensor([1.0]),
        torch.tensor([[1.0, 2.0]]),
        torch.empty(0, 1),
        torch.tensor([[float("nan")]]),
        torch.tensor([[float("inf")]]),
        torch.tensor([[-0.0]]),
        torch.tensor([[0.001]]),
        torch.tensor([[2.0]]),
        torch.tensor([[-1.0]]),
        None,
    ],
)
def test_no_alternative_spelling(value):
    with pytest.raises(ValueError):
        read_symbol(value, 2)


@pytest.mark.parametrize("count", [0, False, 1.5, -1, 65537])
def test_invalid_alphabet(count):
    with pytest.raises(ValueError):
        Endpoint(4, 1, count, 4)
    with pytest.raises(ValueError):
        read_symbol(torch.zeros(2, 1), count)


@pytest.mark.parametrize("variant", range(16))
def test_contract(variant):
    model = Endpoint(3, 4, 2, 5, private=1)
    k = Kernel(3)
    x = torch.zeros(2, 4)
    private = torch.zeros(2, 1)
    step = model.begin(k, x, private)
    assert torch.count_nonzero(step.select()) == 0
    state = step.state
    msg = torch.zeros(2, dtype=torch.long)
    op = (
        lambda: model.begin(k, x),
        lambda: model.begin(k, x, x),
        lambda: model.begin(k, x, private.double()),
        lambda: model.begin(k, x, private[:1]),
        lambda: model.begin(k, x, private * torch.inf),
        lambda: model.begin(k, x[0], private),
        lambda: model.begin(Kernel(4), x, private),
        lambda: model.receive(k, state, msg - 1),
        lambda: model.receive(k, state, msg + 2),
        lambda: model.receive(k, state, msg[:, None]),
        lambda: model.receive(k, state, msg.float()),
        lambda: model.receive(k, state[:1], msg),
        lambda: model.alternatives(k, state, limit=3),
        lambda: model.alternatives(k, state, limit=True),
        lambda: Endpoint(3, 4, 2, 1).begin(k, x, private),
        lambda: Endpoint(3, 4, 2, 2, private=True),
    )[variant]
    with pytest.raises(ValueError):
        op()


def test_distinct_carries_and_shared_kernel():
    core = Kernel(4, seed=114, dtype=torch.double)
    sender = Endpoint(4, 3, 5, 3, opening=2, dtype=torch.double)
    reader = Endpoint(4, 2, 2, 5, dtype=torch.double)
    sending = sender.begin(core, torch.ones(3, 3, dtype=torch.double))
    reading = reader.begin(core, torch.ones(3, 2, dtype=torch.double))
    symbols = sending.select()
    received = reader.receive(core, reading.state, symbols)
    assert sending.state.data_ptr() != reading.state.data_ptr()
    # No continuous gradient through a selected integer.
    assert torch.autograd.grad(received.logits.sum(), sending.logits, allow_unused=True) == (None,)
    local = Endpoint(4, 2, 2, 5, seed=985, dtype=torch.double)
    local.install(reader.weights)
    assert torch.equal(received.logits, local.receive(core, reading.state, symbols).logits)
    assert not set(local.parameters()).intersection(core.parameters())
