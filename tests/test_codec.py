import math
import struct

import pytest
import torch

from ipom import decode, encode


@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
    ],
)
@pytest.mark.parametrize("view", ["scalar", "slice", "array", "empty"])
def test_layout(dtype, view):
    base = torch.arange(32).reshape(4, 8).to(dtype)
    x = {"scalar": base[2, 4], "slice": base[:, 2::2].T, "array": base[2:], "empty": base[:, :0]}[
        view
    ]
    record = encode(x)
    restored = decode(record)
    assert torch.equal(restored, x)
    assert restored.dtype == dtype
    assert restored.untyped_storage().nbytes() == x.nbytes
    assert len(record) == 8 + 4 * x.ndim + x.nbytes
    assert encode(restored) == record
    restored.zero_()
    assert encode(x) == record


def test_type_agreement():
    values = [False, True, None, -0.0, -(1 << 63), (1 << 63) - 1, "A\nλ", b"\xff", [], {}]
    raw = encode({"values": values, "extra": 1})
    other = encode({"extra": 1, "values": values})
    assert raw == other and decode(raw)["values"] == values
    assert math.copysign(1.0, decode(raw)["values"][3]) == -1.0
    for i in range(len(raw)):
        with pytest.raises(ValueError):
            decode(raw[:i])


@pytest.mark.parametrize(
    "unsupported",
    [
        object(),
        (),
        {2: "x"},
        {1},
        2**63,
        -(2**63) - 1,
        float("inf"),
        float("nan"),
        torch.tensor([float("-inf")]),
        torch.tensor(1j),
        torch.eye(2).to_sparse(),
    ],
)
def test_reject(unsupported):
    with pytest.raises((ValueError, TypeError)):
        encode(unsupported)


@pytest.mark.parametrize(
    "body",
    [
        b"?",
        b"yextra",
        b"f" + struct.pack(">d", float("-inf")),
        b"t\x0a\x00",
        b"t\x00\x00\x03",
        b"t\x01\x01\xff\xff\xff\xff",
        b"t\x09\x01\x08\x00\x00\x00",
        b"l\xff\xff\xff\xff",
        b"s\x00\x00\x00\x01\xff",
        b"d\x00\x00\x00\x01nn",
        b"d\x00\x00\x00\x02" + b"s\x00\x00\x00\x01an" * 2,
    ],
)
def test_corrupt(body):
    with pytest.raises(ValueError):
        decode(b"IPOM\x01" + body)


def test_excess_depth_and_cycles():
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        encode(cyclic)
    with pytest.raises(ValueError):
        decode(b"IPOM\x01" + b"l\x00\x00\x00\x01" * 60 + b"n")


def test_parameter_is_data():
    p = torch.nn.Parameter(torch.tensor([1.0, -0.25]))
    y = decode(encode(p))
    assert type(y) is torch.Tensor and not y.requires_grad and torch.equal(p, y)
