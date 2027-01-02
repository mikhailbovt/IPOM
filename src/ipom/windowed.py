"""Fast associations that support expiry and withdrawal of independent writes."""

from dataclasses import dataclass
from heapq import heappop, heappush
from typing import NamedTuple

import torch
from torch import Tensor

from ._segment import segment
from .associative import _rates
from .codec import decode, encode
from .manifest import _digest, _reference
from .ports import _identifier

_FORMAT = "ipom-association-v1"
_BLOCKED = "ipom-association-v2"
_TYPES = {"float32": torch.float32, "float64": torch.float64}


def _integer(x: int, lower: int, upper: int = 2**63 - 1) -> None:
    if type(x) is not int or not lower <= x <= upper:
        raise ValueError(f"expected an integer between {lower} and {upper}")


class _Product(NamedTuple):
    right: Tensor
    shift: Tensor


def _join(left: _Product | None, right: _Product | None) -> _Product | None:
    if left is None:
        return right
    if right is None:
        return left
    # Row operators act on the right. The later segment transforms the earlier shift.
    return _Product(
        left.right.bmm(right.right),
        left.shift.bmm(right.right) + right.shift,
    )


@dataclass(frozen=True)
class AssociationStorage:
    """Unique logical tensor bytes, excluding graphs, allocation and host metadata."""

    pairs: int
    products: int
    constant: int
    nodes: int


class AssociationWindow:
    """Editable, bounded history of externally observed key/value pairs for one owner.

    All lanes share sources and a clock. At a read, a source contributes iff
    it is still live and its exclusive deadline has not been reached.
    Deletion removes the entire write, including its decay. The caller must
    first identify downstream evidence that would also become invalid.

    Single writer, CPU, explicit ticks. Use a separate window per history.
    Snapshots preserve values and slot positions and detach the training graph.
    A larger block trades per-edit work for fewer intermediate maps.
    """

    def __init__(
        self, owner: str, *, keys: int, values: int, capacity: int, batch: int = 1,
        alpha: float = 0.0, eta: float = 1.0, dtype: torch.dtype = torch.float64,
        block: int = 1,
    ) -> None:
        _identifier(owner)
        _integer(keys, 1, 64)
        _integer(values, 1, 64)
        _integer(capacity, 1, 4096)
        _integer(batch, 1, 16)
        _integer(block, 1, 64)
        groups = (capacity + block - 1) // block
        _rates(alpha, eta)
        if type(dtype) is not torch.dtype or dtype not in _TYPES.values():
            raise ValueError("expected float32 or float64")
        row_bytes = batch * (keys + values) * (8 if dtype == torch.float64 else 4)
        if row_bytes * (capacity + keys * (2 * groups - 1)) + 8 * keys**2 > 256 << 20:
            raise ValueError("planned logical tensor storage exceeds 256 MiB")
        self._owner, self._keys, self._values, self._batch = owner, keys, values, batch
        self._capacity, self._alpha, self._eta, self._dtype = capacity, alpha, eta, dtype
        self._block = block
        self._start = 1 << (groups - 1).bit_length()
        self._tree: list[_Product | None] = [None] * (2 * self._start)
        self._rows: list[list] = []
        self._positions: dict[str, int] = {}
        self._due: list[tuple[int, int]] = []
        self._decay = (1 - alpha) * torch.eye(keys, device="cpu", dtype=dtype)
        self._clock = 0
        self._live: dict[str, None] = {}

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def clock(self) -> int:
        return self._clock

    @property
    def block(self) -> int:
        """Maximum number of consecutive source slots represented by one product."""
        return self._block

    @property
    def remaining(self) -> int:
        """Number of new sources that can still be inserted during this lifetime."""
        return self._capacity - len(self._rows)

    @property
    def sources(self) -> tuple[str, ...]:
        """Currently active sources in arrival order, at the current clock."""
        return tuple(self._live)

    def _vector(self, x: Tensor, width: int) -> None:
        if (
            type(x) not in (Tensor, torch.nn.Parameter) or x.layout != torch.strided
            or x.device.type != "cpu" or x.dtype != self._dtype or x.is_nested
            or x.shape != (self._batch, width) or not bool(torch.isfinite(x).all())
        ):
            raise ValueError("expected a matching finite CPU vector per lane")

    def _key(self, key: Tensor) -> None:
        self._vector(key, self._keys)
        if bool((key.square().sum(-1) > 1 + 16 * torch.finfo(self._dtype).eps).any()):
            raise ValueError("expected a key in the unit ball")

    def _check(self, key: Tensor, value: Tensor) -> None:
        self._key(key)
        self._vector(value, self._values)
        if bool((value.abs() > 1).any()):
            raise ValueError("expected values in [-1,1]")

    def _leaf(self, key: Tensor, value: Tensor) -> _Product:
        return _Product(
            self._decay - self._eta * key.unsqueeze(-1) * key.unsqueeze(1),
            self._eta * value.unsqueeze(-1) * key.unsqueeze(1),
        )

    def _group(self, group: int) -> _Product | None:
        start = group * self._block
        if self._block == 1:
            row = self._rows[start]
            return self._leaf(row[3], row[4]) if len(row) == 5 else None
        live = [row for row in self._rows[start:start + self._block] if len(row) == 5]
        if not live:
            return None
        return _Product(*segment(1 - self._alpha, self._eta, live))

    def _replace(self, group: int) -> None:
        node = self._start + group
        self._tree[node] = self._group(group)
        while node > 1:
            node //= 2
            self._tree[node] = _join(self._tree[2 * node], self._tree[2 * node + 1])

    def _remove(self, position: int) -> None:
        row = self._rows[position]
        del row[3:]
        del self._live[row[0]]

    def advance(self, at: int) -> None:
        """Expire due sources before an operation at the supplied logical tick."""
        _integer(at, self._clock)
        if self._due and self._due[0][0] <= at:
            dirty = set()
            while self._due and self._due[0][0] <= at:
                pos = heappop(self._due)[1]
                if len(self._rows[pos]) == 5:
                    self._remove(pos)
                    dirty.add(pos // self._block)
            with torch.autocast("cpu", enabled=False):
                for group in sorted(dirty):
                    self._replace(group)
        self._clock = at

    def write(self, source: str, key: Tensor, value: Tensor, *, at: int, until: int) -> None:
        _identifier(source)
        _integer(at, self._clock)
        _integer(until, at + 1)
        if source in self._positions or not self.remaining:
            raise ValueError("duplicate source or exhausted lifetime")
        with torch.autocast("cpu", enabled=False):
            self._check(key, value)
            row = [source, at, until, key.clone(), value.clone()]
            self.advance(at)
            pos = len(self._rows)
            self._positions[source] = pos
            self._rows.append(row)
            self._live[source] = None
            heappush(self._due, (until, pos))
            self._replace(pos // self._block)

    def withdraw(self, source: str, *, at: int) -> None:
        _identifier(source)
        _integer(at, self._clock)
        if source not in self._live or self._rows[self._positions[source]][2] <= at:
            raise KeyError(source)
        self.advance(at)
        with torch.autocast("cpu", enabled=False):
            pos = self._positions[source]
            self._remove(pos)
            self._replace(pos // self._block)

    def matrix(self, *, at: int) -> Tensor:
        """Return an owned copy of the current map, starting from an all-zero prior."""
        self.advance(at)
        root = self._tree[1]
        if root is None:
            return self._decay.new_zeros((self._batch, self._values, self._keys))
        return root.shift.clone()

    def read(self, key: Tensor, *, at: int) -> Tensor:
        with torch.autocast("cpu", enabled=False):
            self._key(key)
            self.advance(at)
            root = self._tree[1]
            if root is None:
                return self._decay.new_zeros((self._batch, self._values))
            return root.shift.bmm(key.unsqueeze(-1)).squeeze(-1)

    def storage(self) -> AssociationStorage:
        """Count each live product once even when combined with empty siblings."""
        nodes = {id(p) for p in self._tree if p is not None}
        size = self._decay.element_size()
        row = size * self._batch * (self._keys + self._values)
        return AssociationStorage(
            row * len(self._live), row * self._keys * len(nodes),
            size * self._keys**2, len(nodes),
        )

    def _rebuild_tree(self) -> None:
        """Recompute products from the current slot order in a fresh window."""
        for group in range((len(self._rows) + self._block - 1) // self._block):
            self._tree[self._start + group] = self._group(group)
        for i in range(self._start - 1, 0, -1):
            self._tree[i] = _join(self._tree[2 * i], self._tree[2 * i + 1])

    def _pack_for_write(self, at: int) -> "AssociationWindow":
        """Carry live rows into an empty tree without chaining clones across rebuilds."""
        if all(len(row) == 5 and row[2] > at for row in self._rows):
            raise OverflowError("all association slots are live")
        fresh = AssociationWindow(
            self.owner, keys=self._keys, values=self._values, capacity=self._capacity,
            batch=self._batch, alpha=self._alpha, eta=self._eta, dtype=self._dtype, block=self.block,
        )
        for row in self._rows:
            if len(row) == 5 and row[2] > at:
                source = row[0]
                index = len(fresh._rows)
                fresh._positions[source] = index
                fresh._live[source] = None
                heappush(fresh._due, (row[2], index))
                fresh._rows.append(row.copy())
        with torch.autocast("cpu", enabled=False):
            fresh._rebuild_tree()
        fresh._clock = at
        return fresh

    def to_bytes(self) -> bytes:
        payload = {
            "format": _FORMAT, "owner": self.owner, "at": self.clock, "rows": self._rows,
            "keys": self._keys, "values": self._values, "batch": self._batch,
            "alpha": self._alpha, "eta": self._eta, "capacity": self._capacity,
            "dtype": str(self._dtype).removeprefix("torch."),
        }
        if self._block > 1:
            payload.update(format=_BLOCKED, block=self._block)
        return encode(payload)

    @classmethod
    def restore(cls, raw: bytes, *, owner: str, expected: str) -> "AssociationWindow":
        """Rebuild the same product tree from canonical bytes and a trusted digest."""
        _identifier(owner)
        _reference(expected)
        if type(raw) is not bytes or len(raw) > 80 << 20 or _digest(raw) != expected:
            raise ValueError("invalid association payload or digest")
        data = decode(raw)
        if type(data) is not dict or type(data.get("format")) is not str:
            raise ValueError("invalid association format")
        block = 1
        if data["format"] == _BLOCKED:
            block = data.pop("block", None)
            _integer(block, 2, 64)
            data["format"] = _FORMAT
        if set(data) != {
            "format", "owner", "at", "rows", "keys", "values", "capacity",
            "batch", "alpha", "eta", "dtype",
        } or data["format"] != _FORMAT or data["owner"] != owner:
            raise ValueError("unexpected association format or owner")
        clock, rows, kind = data["at"], data["rows"], data["dtype"]
        _integer(clock, 0)
        if type(kind) is not str or kind not in _TYPES or type(rows) is not list:
            raise ValueError("unexpected association layout")
        window = cls(
            owner, keys=data["keys"], values=data["values"], capacity=data["capacity"],
            batch=data["batch"], alpha=data["alpha"], eta=data["eta"], dtype=_TYPES[kind],
            block=block,
        )
        if len(rows) > window.remaining:
            raise ValueError("write budget exceeded")
        previous = 0
        with torch.autocast("cpu", enabled=False):
            for pos, row in enumerate(rows):
                if type(row) is not list or len(row) not in (3, 5):
                    raise ValueError("unexpected association record")
                source, at, until = row[:3]
                _identifier(source)
                _integer(at, previous, clock)
                _integer(until, at + 1)
                if source in window._positions:
                    raise ValueError("duplicate association source")
                previous = at
                window._positions[source] = pos
                if len(row) == 5:
                    if until <= clock:
                        raise ValueError("expired source in active set")
                    window._check(row[3], row[4])
                    window._live[source] = None
                    heappush(window._due, (until, pos))
            window._rows = rows
            window._rebuild_tree()
        window._clock = clock
        if window.to_bytes() != raw:
            raise ValueError("noncanonical association record")
        return window


_STREAM = "ipom-association-stream-v1"


class AssociationStream:
    """One bounded bank for a strictly ordered feed of independent measurements.

    A sequence number is a position in a trusted source log, separate from
    the logical clock. A full bank can repack surviving rows when a slot is
    withdrawn or expires. No live row is silently evicted.
    """

    def __init__(
        self, owner: str, *, keys: int, values: int, capacity: int, batch: int = 1,
        alpha: float = 0.0, eta: float = 1.0, dtype: torch.dtype = torch.float64,
        block: int = 1,
    ) -> None:
        self._window = AssociationWindow(
            owner, keys=keys, values=values, capacity=capacity, batch=batch,
            alpha=alpha, eta=eta, dtype=dtype, block=block,
        )

    @property
    def owner(self) -> str:
        return self._window.owner

    @property
    def clock(self) -> int:
        return self._window.clock

    @property
    def sources(self) -> tuple[int, ...]:
        """Live positions in the source log, in order."""
        return tuple(map(int, self._window.sources))

    @property
    def latest(self) -> int | None:
        """Largest accepted sequence number, even after expiry or withdrawal."""
        rows = self._window._rows
        return int(rows[-1][0]) if rows else None

    @property
    def remaining(self) -> int:
        """Number of additional simultaneous live measurements at the current clock."""
        return self._window._capacity - len(self._window._live)

    @property
    def slots(self) -> int:
        """Physical row count including consumed positions awaiting the next repack."""
        return len(self._window._rows)

    def advance(self, at: int) -> None:
        self._window.advance(at)

    def write(self, sequence: int, key: Tensor, value: Tensor, *, at: int, until: int) -> None:
        """Admit one newer observation. If all slots will be live, leave the bank unchanged."""
        _integer(sequence, 0)
        _integer(at, self.clock)
        _integer(until, at + 1)
        previous = self.latest
        if previous is not None and sequence <= previous:
            raise ValueError("expected a strictly increasing sequence number")
        candidate = self._window
        if not candidate.remaining:
            candidate = candidate._pack_for_write(at)
        candidate.write(str(sequence), key, value, at=at, until=until)
        self._window = candidate

    def withdraw(self, sequence: int, *, at: int) -> None:
        _integer(sequence, 0)
        self._window.withdraw(str(sequence), at=at)

    def matrix(self, *, at: int) -> Tensor:
        return self._window.matrix(at=at)

    def read(self, key: Tensor, *, at: int) -> Tensor:
        return self._window.read(key, at=at)

    def storage(self) -> AssociationStorage:
        return self._window.storage()

    def to_bytes(self) -> bytes:
        """Preserve the precise product grouping and the last admitted position."""
        return encode({"format": _STREAM, "window": self._window.to_bytes()})

    @classmethod
    def restore(cls, raw: bytes, *, owner: str, expected: str) -> "AssociationStream":
        _identifier(owner)
        _reference(expected)
        if type(raw) is not bytes or len(raw) > 81 << 20 or _digest(raw) != expected:
            raise ValueError("invalid stream payload or digest")
        data = decode(raw)
        if (
            type(data) is not dict or set(data) != {"format", "window"}
            or type(data["format"]) is not str or data["format"] != _STREAM
            or type(data["window"]) is not bytes
        ):
            raise ValueError("unexpected association stream format")
        payload = data["window"]
        window = AssociationWindow.restore(payload, owner=owner, expected=_digest(payload))
        previous = -1
        for row in window._rows:
            position = row[0]
            if not position.isascii() or not position.isdecimal() or len(position) > 19:
                raise ValueError("invalid sequence number")
            number = int(position)
            _integer(number, previous + 1)
            if str(number) != position:
                raise ValueError("noncanonical sequence number")
            previous = number
        instance = cls.__new__(cls)
        instance._window = window
        if instance.to_bytes() != raw:
            raise ValueError("noncanonical stream record")
        return instance
