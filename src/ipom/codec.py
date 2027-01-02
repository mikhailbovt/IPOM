"""A bounded, data-only representation for portable CPU snapshots."""

import math
import struct
import sys
from collections.abc import Callable
from io import BytesIO
from typing import Any

import torch
from torch import Tensor

_MAGIC = b"IPOM\x01"
_KINDS = (
    torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
)
_WORDS = (1, 1, 1, 2, 4, 8, 2, 2, 4, 8)
_MAX_SIZE = 256 << 20
_MAX_NODES = 100_000
_MAX_DEPTH = 48
_MAX_DIM = 1 << 27
_UINT = struct.Struct(">I")
_FLOAT = struct.Struct(">d")
_LONG = struct.Struct(">q")


def _size(shape: tuple[int, ...], kind: int) -> int:
    if len(shape) > 16 or any(n > _MAX_DIM for n in shape) or not 0 <= kind < len(_KINDS):
        raise ValueError("unsupported tensor layout")
    capacity = math.prod(max(n, 1) for n in shape) * _WORDS[kind]
    if capacity > _MAX_SIZE:
        raise ValueError("tensor too large for one block")
    return math.prod(shape) * _WORDS[kind]


def _valid(t: Tensor) -> None:
    if t.is_floating_point() and not bool(torch.isfinite(t).all()):
        raise ValueError("non-finite tensor")


def encode(data: Any) -> bytes:
    """Encode owned data, stripping autograd and layout. Reject executable objects."""
    return _encode(data)


def _encode(
    data: Any,
    offsets: dict[str, tuple[int, int]] | None = None,
    *,
    on_tensor: Callable[[int, Tensor], None] | None = None,
) -> bytes:
    """Optionally locate outer fields and tensor bytes during canonical encoding."""
    if sys.byteorder != "little":
        raise RuntimeError("this codec requires a little-endian host")
    buf = BytesIO()
    count = 0

    def write(part: bytes) -> None:
        if buf.tell() + len(part) > _MAX_SIZE:
            raise ValueError("block is too large")
        buf.write(part)

    def visit(x: Any, depth: int) -> None:
        nonlocal count
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("container size limit")
        if x is None:
            write(b"n")
        elif type(x) is bool:
            write(b"y" if x else b"o")
        elif type(x) is int:
            if not -(1 << 63) <= x < (1 << 63):
                raise ValueError("expected a signed 64-bit integer")
            write(b"i" + _LONG.pack(x))
        elif type(x) is float:
            if not math.isfinite(x):
                raise ValueError("non-finite scalar")
            write(b"f" + _FLOAT.pack(x))
        elif type(x) in (str, bytes):
            value = x.encode("utf8") if type(x) is str else x
            if len(value) > _MAX_SIZE:
                raise ValueError("oversized string or byte sequence")
            write((b"s" if type(x) is str else b"b") + _UINT.pack(len(value)))
            write(value)
        elif type(x) in (list, dict):
            if len(x) > _MAX_NODES:
                raise ValueError("too many elements")
            if type(x) is list:
                write(b"l" + _UINT.pack(len(x)))
                for value in x:
                    visit(value, depth + 1)
            else:
                if any(type(k) is not str for k in x):
                    raise ValueError("only string keys are supported")
                write(b"d" + _UINT.pack(len(x)))
                for k in sorted(x):
                    visit(k, depth + 1)
                    if offsets is not None and depth == 0:
                        start = buf.tell()
                        visit(x[k], depth + 1)
                        offsets[k] = start, buf.tell()
                    else:
                        visit(x[k], depth + 1)
        elif type(x) in (Tensor, torch.nn.Parameter):
            if x.layout != torch.strided or x.dtype not in _KINDS or x.device.type != "cpu" or x.is_nested:
                raise ValueError("unsupported tensor")
            kind = _KINDS.index(x.dtype)
            n = _size(tuple(x.shape), kind)
            t = x.detach().resolve_neg().contiguous()
            if n and t.storage_offset() * t.element_size() + n > t.untyped_storage().nbytes():
                raise ValueError("insufficient backing storage")
            _valid(t)
            write(b"t" + bytes([kind, t.ndim]))
            for dim in t.shape:
                write(_UINT.pack(dim))
            if n:
                if t.dtype == torch.bool:
                    t = t.to(torch.uint8).ne(0).to(torch.uint8)
                # Copy only the visible, contiguous slice. Never serialize its parent storage.
                import ctypes

                if on_tensor is not None:
                    on_tensor(buf.tell(), t)
                write(ctypes.string_at(t.data_ptr(), n))
        else:
            raise TypeError("unsupported snapshot value")

    try:
        write(_MAGIC)
        visit(data, 0)
        return buf.getvalue()
    finally:
        # The recursive closure would otherwise own the buffer until cyclic GC.
        visit = None
        buf.close()


def decode(blob: bytes) -> Any:
    """Read one complete, versioned block. No pickle or user callbacks."""
    if sys.byteorder != "little":
        raise RuntimeError("this codec requires a little-endian host")
    if type(blob) is not bytes or len(blob) > _MAX_SIZE or not blob.startswith(_MAGIC):
        raise ValueError("invalid snapshot envelope")
    data = memoryview(blob)
    pos = len(_MAGIC)
    count = 0

    def take(n: int) -> memoryview:
        nonlocal pos
        if pos + n > len(data):
            raise ValueError("truncated snapshot")
        pos += n
        return data[pos - n:pos]

    def number() -> int:
        return _UINT.unpack(take(4))[0]

    def parse(depth: int) -> Any:
        nonlocal count
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("container size limit")
        tag = bytes(take(1))
        if tag == b"n":
            return None
        if tag in (b"y", b"o"):
            return tag == b"y"
        if tag == b"i":
            return _LONG.unpack(take(8))[0]
        if tag == b"f":
            scalar = _FLOAT.unpack(take(8))[0]
            if not math.isfinite(scalar):
                raise ValueError("non-finite scalar")
            return scalar
        if tag in (b"s", b"b"):
            raw = bytes(take(number()))
            return raw.decode("utf8") if tag == b"s" else raw
        if tag in (b"l", b"d"):
            size = number()
            if size > _MAX_NODES:
                raise ValueError("too many elements")
            if tag == b"l":
                return [parse(depth + 1) for _ in range(size)]
            result: dict[str, Any] = {}
            previous = None
            for _ in range(size):
                name = parse(depth + 1)
                if type(name) is not str or (previous is not None and previous >= name):
                    raise ValueError("invalid key order")
                previous = name
                result[name] = parse(depth + 1)
            return result
        if tag == b"t":
            kind, rank = take(2)
            shape = tuple(number() for _ in range(rank))
            n = _size(shape, kind)
            raw = bytearray(take(n))
            if kind == 0 and any(k > 1 for k in raw):
                raise ValueError("invalid boolean tensor")
            if not n:
                return torch.empty(shape, dtype=_KINDS[kind], device="cpu")
            t = torch.frombuffer(raw, dtype=_KINDS[kind]).view(shape)
            _valid(t)
            return t
        raise ValueError("unrecognized value type")

    try:
        value = parse(0)
        if pos != len(data):
            raise ValueError("trailing bytes")
        return value
    finally:
        # Restored tensors own their bytearrays and never borrow the input block.
        parse = None
        data.release()
