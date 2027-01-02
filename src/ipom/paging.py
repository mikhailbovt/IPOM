"""Synchronous CPU page management for pure inference over passive regions."""

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import BinaryIO

import torch
from torch import Tensor

from .codec import decode, encode
from .exchange import Pending, Session
from .groups import _compatible, _Member, _together
from .ports import Call, Change, Region

Key = tuple[str, str]
PageFunction = Callable[[Mapping[str, Tensor], Tensor | None, Mapping[str, Tensor]], Change]


@dataclass(frozen=True)
class Page:
    """An immutable location in a caller-owned, append-only tensor archive."""

    offset: int
    shape: tuple[int, ...]
    kind: str
    digest: str

    def __post_init__(self) -> None:
        if (
            type(self.offset) is not int or not 0 <= self.offset < 2**63
            or type(self.shape) is not tuple or not 1 <= len(self.shape) <= 16
            or any(type(n) is not int or not 0 < n <= 1 << 27 for n in self.shape)
            or self.kind not in ("float32", "float64")
            or type(self.digest) is not str or len(self.digest) != 64
            or any(k not in "0123456789abcdef" for k in self.digest)
            or self.size > 256 << 20 or self.offset + self.size >= 2**63
        ):
            raise ValueError("invalid page descriptor")

    @property
    def payload(self) -> int:
        n = 8 if self.kind == "float64" else 4
        for width in self.shape:
            n *= width
        return n

    @property
    def size(self) -> int:
        return 8 + 4 * len(self.shape) + self.payload

    @classmethod
    def append(cls, stream: BinaryIO, data: Tensor) -> "Page":
        """Append a single dense tensor at the end. The caller commits the archive."""
        if (
            not isinstance(data, Tensor) or not data.numel() or not data.ndim
            or data.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("expected a nonempty floating-point tensor")
        raw = encode(data)
        at = stream.seek(0, 2)
        page = cls(at, tuple(data.shape), str(data.dtype)[6:], sha256(raw).hexdigest())
        if page.size != len(raw) or stream.write(raw) != page.size:
            raise OSError("incomplete tensor page")
        return page

    def fetch(self, stream: BinaryIO) -> Tensor:
        """Check the exact range, byte identity and representation before use."""
        stream.seek(self.offset)
        raw = stream.read(self.size)
        if (
            len(raw) != self.size or sha256(raw).hexdigest() != self.digest
            or raw[:6] != b"IPOM\x01t" or raw[7] != len(self.shape)
        ):
            raise ValueError("damaged tensor page")
        value = decode(raw)
        if tuple(value.shape) != self.shape or str(value.dtype)[6:] != self.kind:
            raise ValueError("tensor disagrees with its descriptor")
        return value


@dataclass(frozen=True)
class Allowance:
    """Logical page budget. Application activations and OS allocations are extra."""

    active: int
    bytes: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 1 for n in (self.active, self.bytes)):
            raise ValueError("invalid page allowance")


@dataclass(frozen=True)
class Traffic:
    """Measured archive work plus the admission charge for one coalition."""

    active: tuple[Key, ...]
    fetched: tuple[Key, ...]
    evicted: tuple[Key, ...]
    read_bytes: int
    payload_bytes: int
    reserve_bytes: int
    held_bytes: int
    bind_seconds: float
    load_seconds: float
    prepare_seconds: float


class _Dispatch:
    def __init__(self, pager: "Pager", function: PageFunction, keys: tuple[Key, ...]) -> None:
        self.pager, self.function, self.keys = pager, function, keys

    def __call__(self, x: Mapping[str, Tensor], h: Tensor | None) -> Change:
        if self not in self.pager._leases:
            raise RuntimeError("the regional handler requires an active page lease")
        # The function may inspect only its own dependency closure.
        matrices = {key[0]: self.pager._cache[key].clone() for key in self.keys}
        return self.function(x, h, MappingProxyType(matrices))


class Pager:
    """Bind one archive to one session. Published states remain in the session.

    Keep the archive immutable while in use. Use fresh version IDs for all
    replacements. Only passive, trusted functions with no retained references
    or external side effects may be installed. Calls run without autograd.
    """

    def __init__(self, session: Session, archive: Path, limit: Allowance) -> None:
        if (
            not isinstance(session, Session) or session.branch is not None
            or session._device.type != "cpu" or not isinstance(limit, Allowance)
        ):
            raise ValueError("expected a CPU owner and a page allowance")
        self._owner = session
        self._archive = Path(archive).resolve()
        self._limit = limit
        self._pages: dict[Key, Page] = {}
        self._cache: OrderedDict[Key, Tensor] = OrderedDict()
        self._leases: frozenset[_Dispatch] = frozenset()
        self._busy = False

    @property
    def resident(self) -> tuple[Key, ...]:
        """Retained tensor keys from least to most recently used."""
        return tuple(self._cache)

    def clear(self) -> None:
        if self._busy:
            raise RuntimeError("an invocation is in progress")
        self._cache.clear()

    def install(
        self, spec: Region, page: Page, function: PageFunction, *, replaces: str | None = None
    ) -> tuple[str, ...]:
        if self._busy or not isinstance(page, Page) or not isinstance(spec, Region) or not callable(function):
            raise ValueError("invalid or busy page registration")
        if type(function) is _Member:
            function.validate(spec)
        own = (spec.name, spec.version)
        closure = {own}
        for name in spec.requires:
            entry = self._owner._regions[name]
            if not isinstance(entry.apply, _Dispatch) or entry.apply.pager is not self:
                raise ValueError("dependencies must belong to the same archive")
            closure.update(entry.closure)
        gate = _Dispatch(self, function, tuple(sorted(closure)))
        removed = self._owner.install(spec, gate, replaces=replaces)
        self._pages[own] = page
        if replaces is not None:
            self.prune()
        return removed

    def prune(self) -> None:
        """Drop obsolete entries, for example after evidence revocation."""
        if self._busy:
            raise RuntimeError("an invocation is in progress")
        versions = self._owner.versions()
        for key in tuple(self._pages):
            if versions.get(key[0]) != key[1]:
                self._cache.pop(key, None)
                del self._pages[key]

    def _load(self, active: tuple[Key, ...], payload: int, reserve: int):
        wanted = set(active)
        evicted = []
        fetched = []
        held = sum(self._pages[k].payload for k in self._cache if k not in wanted)
        idle = len(self._cache.keys() - wanted)
        for key in self.resident:
            if held + payload + reserve <= self._limit.bytes and idle + len(wanted) <= self._limit.active:
                break
            if key in wanted:
                continue
            held -= self._pages[key].payload
            idle -= 1
            evicted.append(key)
            del self._cache[key]
        missing = [k for k in active if k not in self._cache]
        if missing:
            with self._archive.open("rb", buffering=0) as stream:
                for key in missing:
                    self._cache[key] = self._pages[key].fetch(stream)
                    fetched.append(key)
        for key in active:
            self._cache.move_to_end(key)
        return tuple(fetched), tuple(evicted), held + payload

    def prepare(
        self, calls: Sequence[Call], *, branch: Session | None = None
    ) -> tuple[Pending, Traffic]:
        """Check all access and budgets before reads. Publication remains explicit."""
        if self._busy:
            raise RuntimeError("nested page invocation")
        owner = self._owner
        target = owner if branch is None else branch
        return self._prepare(target, calls, frozenset(), frozenset())

    def prepare_group(
        self, calls: Sequence[Call], *, max_rows: int, branch: Session | None = None
    ) -> tuple[Pending, Traffic]:
        """Batch one homogeneous group, preserving each member's own state and lineage."""
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("expected a positive lane budget")
        target = self._owner if branch is None else branch
        return self._prepare(target, calls, frozenset(), frozenset(), max_rows=max_rows)

    def _prepare(
        self,
        target: Session,
        calls: Sequence[Call],
        required: frozenset[Key],
        support: frozenset[str],
        *,
        max_rows: int | None = None,
    ) -> tuple[Pending, Traffic]:
        if self._busy:
            raise RuntimeError("nested page invocation")
        owner = self._owner
        if target is not owner and (
            not isinstance(target, Session) or not target._parent or target._parent[0] is not owner
        ):
            raise ValueError("foreign branch")
        start = perf_counter()
        token = target._token
        target._current(token)
        self._busy = True
        try:
            bound = tuple(calls)
            target._current(token)
            active, reads = target._bind(bound, required)
            if len(active) > self._limit.active:
                raise MemoryError("too many active packages")
            gates = []
            for name, version in active:
                entry = target._regions[name]
                gate = entry.apply
                if (
                    not isinstance(gate, _Dispatch) or gate.pager is not self
                    or entry.spec.version != version or (name, version) not in self._pages
                ):
                    raise ValueError("foreign or obsolete registry entry")
                gates.append(gate)
            if max_rows is not None:
                _compatible(target, bound, self._pages, max_rows)
            payload = sum(self._pages[k].payload for k in active)
            # Account for an owned handler view and one conservative decoding buffer.
            reserve = payload + 4 * max(self._pages[k].size for k in active)
            if payload + reserve > self._limit.bytes:
                raise MemoryError("insufficient memory for a whole active closure")
            granted = perf_counter()
            fetched, evicted, held = self._load(active, payload, reserve)
            target._current(token)
            loaded = perf_counter()
            self._leases = frozenset(gates)
            with torch.no_grad():
                if max_rows is None:
                    request = target._prepare(bound, required, support)
                else:
                    request = _together(
                        target, bound, self._cache, active, reads, required, support
                    )
            done = perf_counter()
            return request, Traffic(
                active, fetched, evicted, sum(self._pages[k].size for k in fetched),
                payload, reserve, held, granted - start, loaded - granted, done - loaded,
            )
        finally:
            self._leases = frozenset()
            self._busy = False
