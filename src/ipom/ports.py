"""Contracts for the synchronous, versioned exchange of typed observations."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, NamedTuple

import torch
from torch import Tensor

from .workspace import check_name


def _identifier(value: str) -> None:
    if type(value) is not str or not value or len(value) > 256 or not value.isprintable():
        raise ValueError("expected a nonempty, printable identifier of up to 256 characters")


def _names(values: tuple[str, ...]) -> None:
    if type(values) is not tuple:
        raise ValueError("expected a tuple of unique names")
    for name in values:
        check_name(name)
    if len(set(values)) != len(values):
        raise ValueError("duplicate name")


@dataclass(frozen=True)
class Schema:
    """Meaning and layout of one batch of vectors, with an explicit revision."""

    quantity: str
    width: int
    unit: str
    frame: str
    revision: int = 1
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        for name in (self.quantity, self.unit, self.frame):
            _identifier(name)
        if any(type(n) is not int or n < 1 for n in (self.width, self.revision)):
            raise ValueError("width and revision must be positive integers")
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("expected floating-point coordinates")

    def check(self, value: Tensor, batch: int, device: torch.device) -> None:
        if (
            type(value) is not Tensor
            or value.layout != torch.strided
            or value.shape != (batch, self.width)
            or value.dtype != self.dtype
            or value.device != device
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError("tensor incompatible with the declared port")


@dataclass(frozen=True)
class Access:
    """An address, described by its owner, schema and permitted producers and readers."""

    entity: str
    schema: Schema
    readers: tuple[str, ...] = ()
    writers: tuple[str, ...] = ()
    observed: bool = False

    def __post_init__(self) -> None:
        _identifier(self.entity)
        _names(self.readers)
        _names(self.writers)
        if not isinstance(self.schema, Schema) or type(self.observed) is not bool:
            raise ValueError("invalid port")
        if self.observed == bool(self.writers):
            raise ValueError("an address must be either an observation or a regional output")


def _roles(fields: Mapping[str, Schema]) -> Mapping[str, Schema]:
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("a contract needs at least one field per side")
    _names(tuple(fields))
    if not all(isinstance(v, Schema) for v in fields.values()):
        raise ValueError("invalid schema")
    return MappingProxyType(dict(fields))


@dataclass(frozen=True)
class Region:
    """A versioned capability. A passive region changes only on a successful invocation."""

    name: str
    version: str
    reads: Mapping[str, Schema]
    writes: Mapping[str, Schema]
    support: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    carry: Schema | None = None

    def __post_init__(self) -> None:
        check_name(self.name)
        _identifier(self.version)
        object.__setattr__(self, "reads", _roles(self.reads))
        object.__setattr__(self, "writes", _roles(self.writes))
        _names(self.requires)
        if self.name in self.requires or (self.carry is not None and not isinstance(self.carry, Schema)):
            raise ValueError("invalid region dependency or carry contract")
        if type(self.support) is not tuple or len(set(self.support)) != len(self.support):
            raise ValueError("support must list distinct sources")
        for source in self.support:
            _identifier(source)


def _addresses(fields: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("empty binding")
    _names(tuple(fields))
    for address in fields.values():
        check_name(address)
    return MappingProxyType(dict(fields))


@dataclass(frozen=True)
class Call:
    """Bind logical ports. Optionally require current dependencies of private carry."""

    region: str
    reads: Mapping[str, str]
    writes: Mapping[str, str]
    resume_from: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        check_name(self.region)
        object.__setattr__(self, "reads", _addresses(self.reads))
        object.__setattr__(self, "writes", _addresses(self.writes))
        if self.resume_from is not None:
            if type(self.resume_from) is not tuple or not self.resume_from:
                raise ValueError("a continuation needs a nonempty tuple of addresses")
            _names(self.resume_from)


class Change(NamedTuple):
    writes: Mapping[str, Tensor]
    state: Tensor | None = None


Handler = Callable[[Mapping[str, Tensor], Tensor | None], Change]


@dataclass(frozen=True)
class Lineage:
    owner: str
    entity: str
    producer: str
    origin: Literal["observed", "inferred", "imagined"]
    revision: int
    branch: str | None
    sources: frozenset[str]
    mechanisms: frozenset[tuple[str, str]]
    ancestors: frozenset[tuple[str, int]]


@dataclass(frozen=True, eq=False)
class _Cell:
    value: Tensor = field(repr=False)
    lineage: Lineage


@dataclass(frozen=True, eq=False)
class _Entry:
    spec: Region
    apply: Handler = field(repr=False)
    closure: frozenset[tuple[str, str]]
    evidence: frozenset[str]
