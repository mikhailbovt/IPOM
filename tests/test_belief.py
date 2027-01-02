"""Likelihood calibration, dependent citations, expiry, withdrawal and prices."""

import hashlib
from dataclasses import replace

import pytest
import torch

from ipom import Reading, SensorModel, encode

D = torch.double


def law():
    return SensorModel(
        torch.tensor([[[0.75, 0.25], [0.25, 0.75]], [[0.1, 0.9], [0.9, 0.1]]], dtype=D)
    )


def first():
    return Reading("event A", 0, torch.tensor([0, 1]), 4, 5, 8)


def prior():
    return torch.tensor([[0.5, 0.5], [0.1, 0.9]], dtype=D)


def test_time_and_provenance():
    before, b = first(), law()
    citation = replace(before, received=7)
    hit = b.condition(prior(), [before], now=5)
    assert hit.active == ("event A",)
    both = b.condition(prior(), [before, *([citation] * 10)], now=7)
    assert torch.equal(hit.probabilities, both.probabilities)
    expected = torch.tensor([[0.75, 0.25], [1.0 / 28, 27.0 / 28]], dtype=D)
    torch.testing.assert_close(hit.probabilities, expected)
    late = b.condition(prior(), [before, replace(before, received=9)], now=9)
    assert late.expired == ("event A",) and not late.active
    assert torch.equal(late.probabilities, prior())
    with pytest.raises(ValueError):
        b.condition(prior(), [citation], now=6)


def test_dependent_conflict_and_withdrawal():
    a = first()
    b = replace(a, root="event B", symbols=1 - a.symbols)
    m = law()
    joint = m.condition(prior(), [a, b], now=7)
    torch.testing.assert_close(joint.probabilities, prior())
    assert joint.active == ("event A", "event B")
    removed = m.condition(prior(), [a, a, b], now=7, withdrawn=frozenset([a.root]))
    assert removed.active == (b.root,) and removed.withdrawn == (a.root,)
    only = m.condition(prior(), [b], now=7)
    assert torch.equal(removed.probabilities, only.probabilities)
    for altered in (
        replace(a, symbols=b.symbols),
        replace(a, observed=3),
        replace(a, until=None),
        replace(a, channel=1),
    ):
        with pytest.raises(ValueError):
            m.condition(prior(), [a, altered], now=7)


def test_controlled_observation_is_worth_paying_for_on_one_item():
    losses = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.26, 0.26]], dtype=D)
    info = law().inquire(prior(), losses, channel=1, price=0.08)
    assert info.action.tolist() == [2, 1]
    assert info.request.tolist() == [True, False]
    torch.testing.assert_close(info.risk, torch.tensor([0.26, 0.1], dtype=D))
    torch.testing.assert_close(info.after_price, torch.tensor([0.18, 0.1368], dtype=D))
    assert not law().inquire(prior(), losses, channel=0, price=1.0).request.any()


def test_neutral_inquiry_and_tie():
    m = SensorModel(torch.full((1, 2, 2), 0.5, dtype=D))
    now = m.inquire(prior(), 1.0 - torch.eye(2, dtype=D), channel=0, price=0.0)
    assert now.action.tolist() == [0, 1] and not now.request.any()


def test_missing_measurement_isnt_a_state():
    empty = law().condition(prior(), [], now=0)
    assert not (empty.active or empty.expired or empty.withdrawn)
    assert torch.equal(empty.probabilities, prior())


def test_no_underflow_on_compatible_or_opposing_sets():
    rows = [replace(first(), root=str(j)) for j in range(1200)]
    m = law()
    above = m.condition(prior(), rows, now=5)
    assert torch.isfinite(above.probabilities).all() and above.probabilities[0, 0] == 1.0
    opposite = [replace(r, root=r.root + "b", symbols=1 - r.symbols) for r in rows]
    restored = m.condition(prior(), rows + opposite, now=5)
    torch.testing.assert_close(restored.probabilities, prior(), atol=1e-10, rtol=1e-10)


def test_fit_and_pin():
    x = torch.tensor([0, 0, 0, 0, 0, 0])
    m = SensorModel.fit(
        x, torch.tensor([0, 0, 0, 1, 1, 1]), torch.tensor([0, 0, 1, 1, 1, 1]), shape=(1, 2, 2)
    )
    torch.testing.assert_close(m.table, torch.tensor([[[0.625, 0.375], [0.125, 0.875]]], dtype=D))
    raw = m.to_bytes()
    pin = hashlib.sha256(raw).hexdigest()
    assert SensorModel.restore(raw, expected=pin).to_bytes() == raw
    m.table.zero_()
    assert raw == m.to_bytes()
    with pytest.raises(ValueError):
        SensorModel.restore(raw + b"x", expected=pin)
    wrong = encode({"profile": "sensor-v0", "response": m.table})
    with pytest.raises(ValueError):
        SensorModel.restore(wrong, expected=hashlib.sha256(wrong).hexdigest())


@pytest.mark.parametrize(
    "changes",
    [
        dict(root=""),
        dict(channel=True),
        dict(channel=-1),
        dict(symbols=torch.tensor([1.0])),
        dict(symbols=torch.tensor([-1])),
        dict(observed=6),
        dict(observed=-1),
        dict(received=2),
        dict(until=4),
        dict(until=False),
        dict(received=6.0),
    ],
)
def test_invalid_record(changes):
    with pytest.raises(ValueError):
        replace(first(), **changes)


@pytest.mark.parametrize(
    "reading",
    [
        None,
        replace(first(), channel=2),
        replace(first(), symbols=torch.tensor([0])),
        replace(first(), symbols=torch.tensor([0, 2])),
    ],
)
def test_incompatible_reading(reading):
    with pytest.raises(ValueError):
        law().condition(prior(), [reading], now=7)


@pytest.mark.parametrize(
    "context",
    [
        dict(now=4),
        dict(now=8, withdrawn=frozenset(["unseen"])),
        dict(now=5, withdrawn=set()),
        dict(now=True),
        dict(now=-1),
    ],
)
def test_incompatible_clock(context):
    with pytest.raises(ValueError):
        law().condition(prior(), [first()], **context)


@pytest.mark.parametrize(
    "wrong",
    [
        torch.ones(1, 2, 2),
        torch.ones(2, 2, 2, dtype=D),
        torch.ones(1, 2, 1, dtype=D),
        torch.eye(2, dtype=D)[None],
        torch.empty(0, 2, 2, dtype=D),
        torch.full((1, 2, 2), 0.5, dtype=D, requires_grad=True),
        torch.full((1, 2, 2), torch.nan, dtype=D),
        None,
    ],
)
def test_invalid_law(wrong):
    with pytest.raises(ValueError):
        SensorModel(wrong)


@pytest.mark.parametrize(
    "price,channel",
    [(-0.1, 0), (0.0, -1), (0.0, 2), (1.0, False), (float("inf"), 0), (float("nan"), 1), (True, 0)],
)
def test_invalid_charge(price, channel):
    with pytest.raises(ValueError):
        law().inquire(prior(), prior(), channel=channel, price=price)


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 3), (1, 0, 2), [1, 2, 2], (2**25, 2, 2)])
def test_insufficient_calibration(shape):
    col = torch.tensor([0, 0])
    with pytest.raises(ValueError):
        SensorModel.fit(col, col, col, shape=shape)
