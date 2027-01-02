"""Immutable declarations for a portable single-kernel deployment."""

import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from types import MappingProxyType

import torch

from .codec import decode, encode
from .journal import _order
from .ports import Access, Region, Schema, _identifier, _names
from .stack import RegionalStack
from .store import LayerStore
from .stream import Kernel
from .workspace import check_name

_KINDS = {"region", "kernel", "bridge", "codec", "operator", "index", "asset", "training"}
_F32 = "float32"
_F64 = "float64"
_FLOAT = {_F32: torch.float32, _F64: torch.float64}


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _reference(value: str) -> None:
    if type(value) is not str or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise ValueError("expected a lowercase SHA-256 reference")


def _sources(root: Traversable) -> dict[str, str]:
    """Inventory package resources in both installed and ZIP-backed modules."""
    names: dict[str, str] = {}
    pending = [(root, "")]
    seen: set[str] = set()
    while pending:
        parent, prefix = pending.pop()
        for child in parent.iterdir():
            name = child.name
            if not name or name in {".", ".."} or "/" in name or "\\" in name:
                raise ValueError("invalid engine resource name")
            key = prefix + name
            if key in seen:
                raise ValueError("duplicate engine resource")
            seen.add(key)
            if isinstance(child, Path) and child.is_symlink():
                raise ValueError("linked engine resource")
            if child.is_dir():
                if name != "__pycache__":
                    pending.append((child, key + "/"))
            elif name.endswith((".py", ".cpp")):
                if not child.is_file():
                    raise ValueError("missing engine source")
                names[key] = _digest(child.read_bytes())
    required = {"__init__.py", "manifest.py", "core/__init__.py", "affine.cpp"}
    if not required.issubset(names):
        raise ValueError("incomplete engine resources")
    return names


@lru_cache(maxsize=1)
def engine_digest() -> str:
    """Pin all engine sources once per immutable process, independent of location."""
    return _digest(encode(_sources(files(__package__))))


def environment() -> dict:
    return {
        "engine": engine_digest(),
        "python": platform.python_implementation() + "/" + platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "device": "cpu",
        "torch": str(torch.__version__),
        "byteorder": sys.byteorder,
    }


def _schema(s: Schema) -> list:
    return [
        s.quantity, s.width, s.unit, s.frame, s.revision,
        _F32 if s.dtype == torch.float32 else _F64,
    ]


def _restore_schema(values: list) -> Schema:
    quantity, width, unit, frame, revision, precision = values
    return Schema(quantity, width, unit, frame, revision, _FLOAT[precision])


def _port(a: Access) -> dict:
    return {
        "entity": a.entity, "schema": _schema(a.schema), "readers": sorted(a.readers),
        "writers": sorted(a.writers), "observed": a.observed,
    }


def _capability(spec: Region) -> dict:
    return {
        "reads": {k: _schema(v) for k, v in spec.reads.items()},
        "writes": {k: _schema(v) for k, v in spec.writes.items()},
        "requires": sorted(spec.requires), "support": sorted(spec.support),
        "carry": _schema(spec.carry) if spec.carry is not None else None,
    }


def _region(name: str, revision: str, data: dict) -> Region:
    carry = data["carry"]
    return Region(
        name, revision,
        {k: _restore_schema(v) for k, v in data["reads"].items()},
        {k: _restore_schema(v) for k, v in data["writes"].items()},
        tuple(data["support"]), tuple(data["requires"]),
        _restore_schema(carry) if carry is not None else None,
    )


@dataclass(frozen=True)
class RuntimePolicy:
    """Resource ceilings and the explicit route, clock and memory contracts."""

    capacity: int = 64
    batch_limit: int = 256
    memory: str = "delta-v1"
    router: str = "explicit-v1"
    clock: str = "passive-v1"

    def __post_init__(self) -> None:
        if not all(type(v) is int and 0 < v < 2**31 for v in (self.capacity, self.batch_limit)):
            raise ValueError("invalid activation or batch limit")
        if (
            self.memory not in ("journal-v1", "delta-v1")
            or self.router != "explicit-v1"
            or self.clock != "passive-v1"
        ):
            raise ValueError("unsupported runtime policy")

    def declaration(self) -> dict:
        return {
            "capacity": self.capacity, "batch_limit": self.batch_limit, "memory": self.memory,
            "router": self.router, "clock": self.clock,
        }


@dataclass(frozen=True)
class Component:
    """One descriptor. A region also declares all of its external ports."""

    name: str
    kind: str
    version: str
    implementation: str
    digest: str
    size: int
    requires: tuple[str, ...] = ()
    region: Region | None = None

    def __post_init__(self) -> None:
        check_name(self.name)
        _identifier(self.version)
        _identifier(self.implementation)
        _reference(self.digest)
        _names(self.requires)
        if type(self.kind) is not str or self.kind not in _KINDS:
            raise ValueError("unsupported component kind")
        if self.name in self.requires or type(self.size) is not int or not 0 < self.size <= 2**28:
            raise ValueError("invalid dependency or artifact length")
        if (self.name == "kernel") != (self.kind == "kernel"):
            raise ValueError("kernel is reserved for the common operator")
        if self.kind == "kernel" and (
            self.requires or self.implementation not in (Kernel.profile, RegionalStack.profile, LayerStore.profile)
        ):
            raise ValueError("incompatible native operator")
        if (self.kind == "region") != (self.region is not None):
            raise ValueError("each region requires a port specification")
        if self.region is not None and (
            type(self.region) is not Region
            or (self.name, self.version) != (self.region.name, self.region.version)
        ):
            raise ValueError("role and release declaration disagree")
        object.__setattr__(self, "requires", tuple(sorted(self.requires)))

    def declaration(self) -> dict:
        return {
            "kind": self.kind, "version": self.version, "implementation": self.implementation,
            "digest": self.digest, "size": self.size, "requires": list(self.requires),
            "ports": None if self.region is None else _capability(self.region),
        }


def _table(values, expected) -> Mapping:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("empty manifest section")
    _names(tuple(values))
    if not all(type(obj) is expected for obj in values.values()):
        raise ValueError("incorrect manifest section")
    return MappingProxyType({name: values[name] for name in sorted(values)})


@dataclass(frozen=True)
class SystemManifest:
    """Static deployment contract. Personal revisions live in the owner's journal."""

    name: str
    revision: str
    components: Mapping[str, Component]
    ports: Mapping[str, Access]
    policy: RuntimePolicy = RuntimePolicy()

    def __post_init__(self) -> None:
        _identifier(self.name)
        _identifier(self.revision)
        if type(self.policy) is not RuntimePolicy:
            raise ValueError("missing runtime policy")
        entries = _table(self.components, Component)
        ports = _table(self.ports, Access)
        object.__setattr__(self, "components", entries)
        object.__setattr__(self, "ports", ports)
        if "kernel" not in entries or any(key != part.name for key, part in entries.items()):
            raise ValueError("missing kernel or mismatched component name")
        ordered = _order({name: item.requires for name, item in entries.items()})
        regions = {k for k, v in entries.items() if v.kind == "region"}
        if not regions:
            raise ValueError("missing regional implementation")
        for access in ports.values():
            if not set(access.readers + access.writers) <= regions:
                raise ValueError("unknown regional permission")
            for ident in access.readers:
                if access.schema not in entries[ident].region.reads.values():
                    raise ValueError("permission lacks compatible input")
            for ident in access.writers:
                if access.schema not in entries[ident].region.writes.values():
                    raise ValueError("permission lacks compatible output")
        closure = {}
        for key in ordered:
            item = entries[key]
            dependencies = set(item.requires)
            linked = dependencies & regions
            if item.region is None:
                if linked:
                    raise ValueError("assets cannot take a dependency on a live handler")
                continue
            spec = item.region
            if linked != set(spec.requires):
                raise ValueError("hidden or missing hard dependency")
            closure[key] = {key}.union(*(closure[k] for k in linked))
            if len(closure[key]) > self.policy.capacity:
                raise ValueError("dependency closure exceeds capacity")
            for field in spec.reads.values():
                if not any(key in a.readers and field == a.schema for a in ports.values()):
                    raise ValueError("unbound input role")
            for field in spec.writes.values():
                if not any(key in a.writers and field == a.schema for a in ports.values()):
                    raise ValueError("unbound output role")
        if not any("kernel" in self.dependencies(k) for k in regions):
            raise ValueError("no regional path to the shared kernel")

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(_order({n: c.requires for n, c in self.components.items()}))

    def dependencies(self, name: str) -> tuple[str, ...]:
        needed = set()
        queue = list(self.components[name].requires)
        while queue:
            item = queue.pop()
            if item not in needed:
                queue.extend(self.components[item].requires)
                needed.add(item)
        return tuple(sorted(needed))

    def to_bytes(self) -> bytes:
        prepared = getattr(self, "_prepared", None)
        if prepared is not None and environment() == prepared[0]:
            return prepared[1]
        return encode({
            "format": "ipom-system-v1", "name": self.name, "revision": self.revision,
            "environment": environment(), "policy": self.policy.declaration(),
            "components": {k: c.declaration() for k, c in self.components.items()},
            "ports": {k: _port(a) for k, a in self.ports.items()},
        })

    @property
    def digest(self) -> str:
        return _digest(self.to_bytes())

    def identities(self) -> dict[str, str]:
        """Compute the static identity of each part, including what it actually requires."""
        prepared = getattr(self, "_prepared", None)
        if prepared is not None and environment() == prepared[0]:
            return dict(prepared[2])
        stamps = {}
        for key in self.order:
            obj = self.components[key]
            control = None
            if obj.region is not None:
                control = {
                    "policy": self.policy.declaration(),
                    "ports": {
                        k: _port(a) for k, a in self.ports.items()
                        if key in a.readers or key in a.writers
                    },
                }
            stamps[key] = _digest(encode({
                "environment": environment(), "name": key, "part": obj.declaration(),
                "parents": {p: stamps[p] for p in obj.requires}, "control": control,
            }))
        return stamps

    def affected(self, other: "SystemManifest") -> tuple[str, ...]:
        if not isinstance(other, SystemManifest) or self.name != other.name:
            raise ValueError("different application")
        old, new = self.identities(), other.identities()
        return tuple(sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n)))

    @classmethod
    def restore(cls, data: bytes, *, expected: str) -> "SystemManifest":
        _reference(expected)
        if type(data) is not bytes or _digest(data) != expected:
            raise ValueError("unexpected manifest digest")
        try:
            parsed = decode(data)
            if parsed["format"] != "ipom-system-v1" or parsed["environment"] != environment():
                raise ValueError("incompatible environment")
            parts = {}
            for name, row in parsed["components"].items():
                spec = row["ports"]
                parts[name] = Component(
                    name, row["kind"], row["version"], row["implementation"],
                    row["digest"], row["size"], tuple(row["requires"]),
                    None if spec is None else _region(name, row["version"], spec),
                )
            ports = {
                name: Access(
                    item["entity"], _restore_schema(item["schema"]),
                    tuple(item["readers"]), tuple(item["writers"]), item["observed"],
                )
                for name, item in parsed["ports"].items()
            }
            result = cls(
                parsed["name"], parsed["revision"], parts, ports, RuntimePolicy(**parsed["policy"])
            )
            if result.to_bytes() != data:
                raise ValueError("noncanonical manifest")
            return result
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, RuntimeError) as err:
            raise ValueError("incompatible manifest or environment") from err
