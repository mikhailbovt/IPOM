"""An explicit, checked capability for immutable CPU layers shared across images."""

import contextlib
import os
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .codec import decode, encode
from .stack import RegionalStack
from .stream import Kernel, _positive


class LayerUnavailable(RuntimeError):
    """An image is verifiable, but its external coefficients cannot be used."""


@lru_cache(maxsize=1)
def _overhead() -> int:
    # The codec stores the same number of bytes per dimension at every width.
    tensors = {}
    for key in ("expand", "project", "flow", "decay", "write"):
        tensors[key] = torch.empty((0, 0), dtype=torch.float32)
        tensors[key + "_b"] = torch.empty(0, dtype=torch.float32)
    return len(encode(tensors))


_KINDS = {"float32": torch.float32, "float64": torch.float64}


def _size(width: int, dtype: str) -> int:
    if type(dtype) is not str or dtype not in _KINDS:
        raise ValueError("unsupported layer precision")
    return 7 * width * (width + 1) * (4 if dtype == "float32" else 8) + _overhead()


def _index(data: dict) -> tuple[tuple[str, int], ...]:
    if type(data) is not dict or set(data) != {"width", "depth", "dtype", "blocks"}:
        raise ValueError("invalid layer descriptor")
    _positive(width=data["width"], depth=data["depth"])
    size = _size(data["width"], data["dtype"])
    blocks = data["blocks"]
    if size > 2**28 or type(blocks) is not list or len(blocks) != data["depth"]:
        raise ValueError("incorrect layer count or excessive width")
    result = []
    for row in blocks:
        if (
            type(row) is not list or len(row) != 2
            or type(row[1]) is not int or row[1] != size
            or type(row[0]) is not str or len(row[0]) != 64
            or any(letter not in "0123456789abcdef" for letter in row[0])
        ):
            raise ValueError("invalid layer digest or length")
        result.append((row[0], size))
    return tuple(result)


def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


@dataclass(frozen=True)
class LayerStore:
    """A caller-supplied directory and an upper bound on encoded bytes per stack.

    The owner controls the directory, credentials and file lifetime. The index
    contains no path. The limit includes repeated layers at each position.
    """

    root: Path
    limit: int
    profile = "regional-layer-store-v1"

    def __post_init__(self) -> None:
        path = Path(self.root)
        if not path.is_absolute() or _linked(path) or not path.is_dir():
            raise ValueError("use a trusted, existing, absolute directory")
        object.__setattr__(self, "root", path.resolve(strict=True))
        _positive(limit=self.limit)

    def _admit(self, size: int, depth: int) -> None:
        if size > 2**28 or size * depth > self.limit:
            raise LayerUnavailable("layer storage budget exceeded")
        if _linked(self.root) or not self.root.is_dir():
            raise LayerUnavailable("missing or linked storage directory")

    def _read(self, digest: str, size: int) -> bytes:
        path = self.root / digest
        try:
            if _linked(path) or not path.is_file() or path.stat().st_size != size:
                raise LayerUnavailable("missing, linked or truncated layer")
            with path.open("rb") as reader:
                raw = reader.read(size + 1)
        except OSError as exc:
            raise LayerUnavailable("cannot open layer") from exc
        if len(raw) != size or sha256(raw).hexdigest() != digest:
            raise LayerUnavailable("incorrect layer bytes")
        return raw

    def _put(self, raw: bytes) -> str:
        digest = sha256(raw).hexdigest()
        path = self.root / digest
        if path.exists() or _linked(path):
            self._read(digest, len(raw))
            return digest
        # Never replace a file. A competing writer must have produced identical bytes.
        with NamedTemporaryFile(dir=self.root, prefix=".ipom-", delete=False) as out:
            tmp = Path(out.name)
            try:
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
            except BaseException:
                out.close()
                tmp.unlink(missing_ok=True)
                raise
        try:
            with contextlib.suppress(FileExistsError):
                os.link(tmp, path)
            self._read(digest, len(raw))
        finally:
            tmp.unlink(missing_ok=True)
        return digest

    def save(self, stack: RegionalStack) -> dict:
        """Write once per unique layer. Return an ordered, data-only descriptor."""
        if type(stack) is not RegionalStack:
            raise ValueError("only a regional stack has this external representation")
        stack._validate()
        first = next(stack.parameters())
        if first.device.type != "cpu":
            raise ValueError("save CPU coefficients")
        kind = str(first.dtype).removeprefix("torch.")
        size = _size(stack.width, kind)
        self._admit(size, stack.depth)
        blocks = []
        for layer in stack.stack.layers:
            raw = encode(dict(layer.weights.items()))
            if len(raw) != size:
                raise ValueError("noncanonical layer size")
            blocks.append([self._put(raw), size])
            del raw
        return {"width": stack.width, "depth": stack.depth, "dtype": kind, "blocks": blocks}

    def _layers(self, data: dict):
        blocks = _index(data)
        width = data["width"]
        kind = _KINDS[data["dtype"]]
        self._admit(blocks[0][1], len(blocks))
        for digest, size in blocks:
            try:
                weights = decode(self._read(digest, size))
                layer = Kernel.from_tensors(weights)
            except (ValueError, TypeError, OverflowError) as exc:
                raise LayerUnavailable("invalid coefficient block") from exc
            if (
                layer.width != width or layer.hidden != width or layer.rank != width
                or next(layer.parameters()).dtype != kind
            ):
                raise LayerUnavailable("coefficient layout differs from the declaration")
            del weights
            yield layer
            del layer

    def verify(self, data: dict) -> int:
        """Check every layer and return the number of unique file bytes."""
        for layer in self._layers(data):
            del layer
        return sum(size for _, size in set(_index(data)))

    def load(self, data: dict) -> RegionalStack:
        """Verify every layer and return a private materialization of all coefficients."""
        layers = list(self._layers(data))
        return RegionalStack._from_layers(data["width"], layers)
