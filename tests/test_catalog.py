from hashlib import sha256
from io import BytesIO

import pytest
import torch

from ipom import Estimate, Matcher, Page, SplitCatalog, SplitOperator, decode, encode, ridge


def example(count=5, dtype=torch.float64):
    gen = torch.Generator().manual_seed(6093)
    ops = [
        SplitOperator(
            torch.randn(2, 3, generator=gen, dtype=dtype),
            torch.randn(4, 3, generator=gen, dtype=dtype),
        )
        for _ in range(count)
    ]
    stream = BytesIO()
    base = Page.append(stream, torch.eye(6, dtype=dtype))
    transform = Estimate(torch.eye(6, dtype=dtype), 25, 0.125)
    catalog = SplitCatalog.build(stream, iter(ops), calibration=transform)
    return stream, catalog, base, ops, transform


@pytest.mark.parametrize("left,right,d", [(2, 1, 1), (4, 5, 2), (4, 4, 4), (5, 3, 7)])
@pytest.mark.parametrize("count", [3, 32])
def test_joint_fit_and_input_derivatives(left, right, d, count):
    g = torch.Generator().manual_seed(912)
    x = torch.randn(count, left + right, dtype=torch.double, generator=g, requires_grad=True)
    y = torch.randn(count, d, dtype=x.dtype, generator=g, requires_grad=True)
    lam = 0.03125
    op = SplitOperator.fit(x[:, :left], x[:, left:], y, penalty=lam)
    control = ridge(x, y, penalty=lam, method="qr")
    torch.testing.assert_close(op.public, control.weights[:left])
    torch.testing.assert_close(op.private, control.weights[left:])
    got = op(x).square().sum()
    ref = (x @ control.weights).square().sum()
    for a, b in zip(
        torch.autograd.grad(got, (x, y)), torch.autograd.grad(ref, (x, y)), strict=True
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_catalog_ownership_recovery_and_sizes(dtype):
    stream, catalog, base, ops, transform = example(dtype=dtype)
    saved = catalog.to_bytes()
    torch.testing.assert_close(base.fetch(stream), torch.eye(6, dtype=dtype))
    rebuilt = SplitCatalog.restore(saved, expected=sha256(saved).hexdigest())
    assert rebuilt.to_bytes() == saved
    x = torch.eye(6, dtype=dtype)
    for slot, op in enumerate(ops):
        view = rebuilt.page(slot)
        assert view.offset == base.size + slot * view.size
        assert torch.equal(rebuilt.apply(slot, x, view.fetch(stream)), op(x))
        op.public.zero_()
    transform.weights.zero_()
    assert catalog.to_bytes() == saved
    assert catalog.tensor_bytes == (5 * 6 + 5 + 36) * x.element_size()
    assert catalog.reference_bytes == 5 * 32
    assert len(stream.getvalue()) == base.size + len(ops) * rebuilt.page(0).size


@pytest.mark.parametrize("n", [1, 2, 5])
def test_ranking_without_private_pages(n):
    stream, catalog, _, ops, model = example()
    stream.close()
    match = Matcher({f"op{i}": op.public.flatten() for i, op in enumerate(ops[:n])}, model)
    x = torch.arange(18, dtype=torch.double).reshape(3, 6)
    want = match.select(x, n)
    got = catalog.select(x, n, limit=n)
    assert got.slots == tuple(int(t[2:]) for t in want.names)
    assert got.scores == pytest.approx(want.scores)


def test_tie_order_and_immutable_replacement():
    stream, original, _, ops, model = example()
    same = SplitCatalog.build(stream, [ops[0]] * 3, calibration=model)
    query = ops[0].public.reshape(1, -1)
    assert same.select(query, 2).slots == (0, 1)
    second = same.replace(stream, 0, ops[1])
    third = second.replace(stream, 2, ops[3]).replace(stream, 0, ops[4])
    assert second.select(query, 2).slots == (1, 2)
    assert torch.equal(same.page(0).fetch(stream), ops[0].private)
    assert third.page(1) == same.page(1)
    assert (
        original.page(0).offset < same.page(0).offset < second.page(0).offset < third.page(0).offset
    )
    saved = third.to_bytes()
    check = SplitCatalog.restore(saved, expected=sha256(saved).hexdigest())
    assert torch.equal(check.page(0).fetch(stream), ops[4].private)
    assert torch.equal(check.page(2).fetch(stream), ops[3].private)


@pytest.mark.parametrize("slot", [True, -1, 5, 0.0, None])
def test_invalid_slot(slot):
    stream, catalog, _, ops, _ = example()
    with pytest.raises(ValueError):
        catalog.page(slot)
    with pytest.raises(ValueError):
        catalog.replace(stream, slot, ops[0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("revisions", {"0": 0}),
        ("revisions", {"01": 5000}),
        ("revisions", {"8": 3000}),
        ("revisions", {"3": 3000, "1": 3001}),
        ("start", False),
        ("start", 2**63 - 1),
        ("digests", b""),
        ("public", torch.zeros(5, 2, 3, dtype=torch.double)),
        ("rows", 0),
        ("observations", -1),
        ("profile", "split-v2"),
        ("extra", 8),
        ("transform", torch.eye(7, dtype=torch.double)),
    ],
)
def test_malformed_or_substituted_catalog(field, value):
    _, catalog, *_ = example()
    good = catalog.to_bytes()
    fields = decode(good)
    fields[field] = value
    damaged = encode(fields)
    for content in (good, damaged):
        with pytest.raises(ValueError):
            SplitCatalog.restore(damaged, expected=sha256(content).hexdigest())


@pytest.mark.parametrize("count,limit", [(True, 1), (2, 1), (1, 6), (0, None), (1, False)])
def test_bad_selection(count, limit):
    _, catalog, *_ = example()
    with pytest.raises(ValueError):
        catalog.select(torch.ones(1, 6, dtype=torch.double), count, limit=limit)


@pytest.mark.parametrize("penalty", [0.0, -1.0, True, float("nan"), float("inf"), 1.0e-210])
def test_regularizer_precision(penalty):
    x = torch.eye(3)
    with pytest.raises(ValueError):
        SplitOperator.fit(x, x, x, penalty=penalty)


def test_geometry_and_corruption():
    stream, catalog, _, ops, model = example()
    op = ops[0]
    x = torch.ones(6, dtype=torch.double)
    bad = SplitOperator(op.public, op.private[:2])
    for fn in [
        lambda: catalog.select(x, 1),
        lambda: catalog.select(torch.zeros_like(x)[None], 1),
        lambda: catalog.apply(0, x[:3], op.private),
        lambda: catalog.apply(0, x, op.private.float()),
        lambda: catalog.replace(BytesIO(), 1, op),
        lambda: catalog.replace(stream, 1, bad),
        lambda: op(x.float()),
        lambda: SplitOperator(op.public, op.private[:, :2]),
        lambda: SplitOperator.fit(op.public, op.private, x, penalty=1.0),
        lambda: SplitCatalog.build(BytesIO(), [op, bad], calibration=model),
        lambda: SplitCatalog.build(BytesIO(), [], calibration=model),
    ]:
        with pytest.raises(ValueError):
            fn()
    stream.seek(catalog.page(1).offset)
    stream.write(b"?")
    with pytest.raises(ValueError):
        catalog.page(1).fetch(stream)
