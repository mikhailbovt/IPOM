"""Connection-local parse results. Never a substitute for reading committed data."""

import sys
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import is_dataclass
from types import MappingProxyType

from .codec import decode

_COUNT = 4096
_MIB = 1 << 20
_FIELDS = {"kind", "schema", "source", "branch", "body", "parents", "name", "at", "life"}


def _account(obj, seen: set[int]) -> int:
    """Approximate Python storage, unique by object identity. Excludes allocator overhead."""
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, Mapping):
        if isinstance(obj, MappingProxyType):
            total += sys.getsizeof(dict(obj))
        total += sum(_account(k, seen) + _account(v, seen) for k, v in obj.items())
    elif isinstance(obj, (tuple, list, set, frozenset)):
        total += sum(_account(item, seen) for item in obj)
    elif is_dataclass(obj) or isinstance(obj, (_Pool, Prepared)):
        total += _account(vars(obj), seen)
    return total


class _Pool:
    """FIFO bounded both by keys and by charged bytes."""

    def __init__(self, limit: int):
        self.rows = OrderedDict()
        self.used = self.hits = self.misses = 0
        self.limit = limit

    def take(self, key):
        row = self.rows.get(key)
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return row[1]

    def put(self, key, value, charge: int):
        if charge > self.limit or key in self.rows:
            return
        while len(self.rows) >= _COUNT or self.used + charge > self.limit:
            self.used -= self.rows.popitem(last=False)[1][0]
        self.rows[key] = (charge, value)
        self.used += charge


class Prepared:
    """One journal handle, one lifecycle. Only metadata and validated body digests."""

    def __init__(self):
        self.headers = _Pool(4 * _MIB)
        self.expanded = _Pool(4 * _MIB)
        self.bodies = _Pool(64 * _COUNT)
        self.feedback = _Pool(2 * _MIB)
        self.system = None
        self.reuses = 0

    def entry(self, digest: str, raw: bytes):
        # The journal has just verified the content key against the bytes on disk.
        parsed = self.headers.take(digest)
        if parsed is None:
            parsed = decode(raw)
            if (
                type(parsed) is dict and parsed.keys() == _FIELDS
                and type(parsed["parents"]) is dict and type(parsed["at"]) is int
                and all(type(v) is str for v in parsed["parents"].values())
                and all(parsed[k] is None or type(parsed[k]) is str
                        for k in _FIELDS - {"at", "parents"})
            ):
                self.headers.put(digest, parsed, len(raw))
        return parsed

    def checked(self, digest: str, raw: bytes, copy: bool):
        # Raw bytes, including all tensors, are always read and hashed by _block.
        # Only publication's structural checks may omit a redundant conversion.
        if not copy and self.bodies.take(digest):
            return None
        value = decode(raw)
        self.bodies.put(digest, True, 64)
        return value

    def manifest(self, raw: bytes, digest: str):
        from .manifest import SystemManifest, environment

        spec = self.system
        if (
            spec is not None and type(raw) is bytes
            and spec._prepared[0] == environment()
            and raw == spec._prepared[1] and digest == spec.digest
        ):
            self.reuses += 1
            return spec
        spec = SystemManifest.restore(raw, expected=digest)
        self.system = None
        if len(raw) <= 8 * _MIB:
            # Only restored, canonical, frozen declarations are eligible.
            object.__setattr__(spec, "_prepared", (
                MappingProxyType(environment()), raw, MappingProxyType(spec.identities()),
            ))
            self.system = spec
        return spec

    def report(self) -> dict[str, int]:
        size = len(self.system._prepared[1]) if self.system is not None else 0
        result = {"manifest_bytes": size, "manifest_hits": self.reuses, "python_bytes": _account(self, set())}
        for name in ("headers", "expanded", "bodies", "feedback"):
            pool = getattr(self, name)
            result[name] = len(pool.rows)
            result[name + "_bytes"] = pool.used
            result[name + "_hits"] = pool.hits
            result[name + "_misses"] = pool.misses
        return result
