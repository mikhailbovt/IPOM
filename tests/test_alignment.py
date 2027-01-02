"""A closed cycle can still reflect a physical coordinate."""

from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from ipom import Misalignment, PairedBridge, Schema, decode, encode


def dataset(dtype=torch.float64):
    left = Schema("pose", 2, "mm", "red", dtype=dtype)
    right = Schema("offset", 2, "ratio", "blue", dtype=dtype)
    x = torch.rand(55, 2, dtype=dtype, generator=torch.Generator().manual_seed(26)) * 2.0 - 1.0
    matrix = torch.tensor([[0.01, -0.7], [0.85, 0.2]], dtype=dtype)
    y = x @ matrix + 0.06
    return left, right, x, y, matrix


def train(data, **changes):
    a, b, x, y, _ = data
    kwargs = dict(
        source=a,
        destination=b,
        x=x[:30],
        y=y[:30],
        anchors=(x[30:45], y[30:45]),
        evidence="pairing 8",
        tolerance=2.0e-6,
        max_condition=30.0,
    )
    return PairedBridge.fit(**dict(kwargs, **changes))


@pytest.mark.parametrize("precision", [torch.float32, torch.float64])
def test_boundary(precision):
    data = dataset(precision)
    a, b, x, y, matrix = data
    model = train(data)
    saved = model.to_bytes()
    copy = PairedBridge.restore(saved, expected=model.digest)
    assert copy.report == model.report
    assert copy.report.validation_error <= 2.0e-6
    assert copy.report.condition > 1
    assert copy.to_bytes() == saved
    signal = x[45:].detach().clone().requires_grad_()
    out = copy(signal, source=a, destination=b)
    assert torch.equal(model(signal, source=a, destination=b), out)
    assert torch.allclose(out, y[45:], atol=1.0e-6, rtol=0.0)
    prior = copy(out, source=b, destination=a)
    assert torch.allclose(prior, x[45:], atol=1.0e-6, rtol=0.0)
    (grad,) = torch.autograd.grad(out.sum(), (signal,))
    assert torch.allclose(grad, matrix.sum(1).expand_as(grad), atol=1.0e-6, rtol=0.0)
    x.zero_()
    y.zero_()
    assert copy.to_bytes() == saved


def test_wrong_but_consistent():
    data = dataset()
    a, b, x, y, _ = data
    inverted = -y
    with pytest.raises(Misalignment):
        train(data, y=inverted[:30])
    wrong = train(data, y=inverted[:30], anchors=(x[30:45], inverted[30:45]))
    out = wrong(x, source=a, destination=b)
    assert torch.allclose(wrong(out, source=b, destination=a), x)
    assert (out - y).abs().mean() > 0.4


@pytest.mark.parametrize(
    "setting",
    [
        "shift",
        "self",
        "few",
        "repeat",
        "overlap",
        "small",
        "condition",
        "high",
        "rank",
        "flat",
        "ambiguous",
        "mismatch",
        "validation",
        "noise",
        "reverse",
    ],
)
def test_bad_correspondence(setting):
    data = dataset()
    a, _b, x, y, _ = data
    changes = {
        "shift": dict(y=y[:30].roll(1, 0)),
        "self": dict(destination=a),
        "few": dict(x=x[:2], y=y[:2]),
        "repeat": dict(x=x[:1].expand(30, -1)),
        "overlap": dict(anchors=(x[29:40], y[29:40])),
        "small": dict(anchors=(x[42:43], y[42:43])),
        "condition": dict(max_condition=1.01),
        "high": dict(max_condition=float("inf")),
        "rank": dict(x=x[:30, :1].expand(-1, 2)),
        "flat": dict(y=y[:30, :1].expand(-1, 2)),
        "ambiguous": dict(anchors=(x[32:46, :1].expand(-1, 2), y[32:46])),
        "mismatch": dict(x=x[:29]),
        "validation": dict(anchors=(x[30:44], y[30:45])),
        "noise": dict(anchors=(x[30:45], y[30:45] + 0.001)),
        "reverse": dict(x=x[:30].flip(0)),
    }
    with pytest.raises(ValueError):
        train(data, **changes[setting])


@pytest.mark.parametrize("key", ["unit", "revision", "quantity", "frame", "width", "dtype"])
def test_exact_roles(key):
    data = dataset()
    a, b, x, y, _ = data
    bridge = train(data)
    field = dict(
        unit="m", revision=9, quantity="speed", frame="earth", width=5, dtype=torch.float32
    )
    with pytest.raises(ValueError):
        bridge(x, source=replace(a, **{key: field[key]}), destination=b)
    with pytest.raises(ValueError):
        bridge(y, source=b, destination=replace(a, **{key: field[key]}))


@pytest.mark.parametrize(
    "key", ["rank", "shape", "error", "precision", "missing", "limit", "format", "count"]
)
def test_even_with_new_reference(key):
    bridge = train(dataset())
    data = decode(bridge.to_bytes())
    if key == "rank":
        data["forward"][0].zero_()
    if key == "shape":
        data["backward"] = data["backward"][:2]
    if key == "error":
        data["validation_error"] = 0.5
    if key == "precision":
        data["forward"] = data["forward"].float()
    if key == "missing":
        del data["source"]
    if key == "limit":
        data["tolerance"] = -1.0
    if key == "format":
        data["profile"] = "new"
    if key == "count":
        data["calibration_count"] = True
    payload = encode(data)
    with pytest.raises(ValueError):
        PairedBridge.restore(payload, expected=bridge.digest)
    with pytest.raises(ValueError):
        PairedBridge.restore(payload, expected=sha256(payload).hexdigest())
