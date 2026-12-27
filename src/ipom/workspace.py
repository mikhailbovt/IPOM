"""Named tensor slots and branch-local publication for a single in-memory caller."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

from torch import Tensor

from .core import CoreState, CoreTrace, GraphTrace
from .core.scans import require_tensor
from .module import ModuleState


def check_name(name: str) -> None:
    if type(name) is not str or not name.isidentifier() or name.startswith("_"):
        raise ValueError("names must be public identifiers")


@dataclass(frozen=True)
class ModuleSpec:
    """Read one named slot plus shared context. Propose one named write."""

    name: str
    read: str
    write: str

    def __post_init__(self) -> None:
        for label in (self.name, self.read, self.write):
            check_name(label)
        if self.name in {"kernel", "input", "intervention"}:
            raise ValueError("reserved producer name")
        if "context" in (self.read, self.write):
            raise ValueError("context is reserved for the shared kernel")


@dataclass(frozen=True, eq=False)
class Slot:
    """A workspace value and the provenance of its last write."""

    _value: Tensor = field(repr=False)
    origin: Literal["observed", "inferred", "imagined"]
    producer: str
    version: int

    @property
    def value(self) -> Tensor:
        """Keep a consumer's in-place edits out of shared workspace storage."""
        return self._value.clone()


@dataclass(frozen=True, eq=False)
class IPOMState:
    """A snapshot. Treat shared tensors as read-only, including across branches."""

    core: CoreState
    modules: Mapping[str, ModuleState]
    workspace: Mapping[str, Slot]
    _model: object = field(repr=False)
    version: int = 0
    branch: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "modules", MappingProxyType(dict(self.modules)))
        object.__setattr__(self, "workspace", MappingProxyType(dict(self.workspace)))

    def read(self, address: str) -> Tensor:
        """Return a differentiable copy. An absent slot raises KeyError."""
        return self.workspace[address].value

    def imagine(self, branch: str, /, **changes: Tensor) -> "IPOMState":
        """Fork a named hypothesis with optional replacements of existing values.

        Pass the branch label positionally. Every keyword names a workspace slot.
        Other slots and recurrent states stay fixed until explicitly advanced.
        """
        check_name(branch)
        if self.branch is not None:
            raise ValueError("fork from the original snapshot to compare alternatives")
        workspace = dict(self.workspace)
        for name, value in changes.items():
            original = workspace[name].value
            require_tensor(value, tuple(original.shape), like=original, name=name)
            workspace[name] = Slot(value.clone(), "imagined", "intervention", self.version + 1)
        return replace(self, workspace=workspace, branch=branch, version=self.version + 1)


@dataclass(frozen=True, eq=False)
class Proposal:
    """A pure transition tied to its exact input snapshot, including the branch."""

    _base: IPOMState = field(repr=False)
    _next: IPOMState = field(repr=False)
    writes: tuple[str, ...]
    traces: Mapping[str, CoreTrace | GraphTrace]
    logits: Tensor | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "traces", MappingProxyType(dict(self.traces)))

    def preview(self, address: str) -> Tensor:
        """Inspect a proposed write without advancing the caller's current state."""
        if address not in self.writes:
            raise KeyError(address)
        return self._next.read(address)

    def commit(self, current: IPOMState) -> IPOMState:
        """Return the successor only if the caller still holds the base snapshot."""
        if current is not self._base:
            raise ValueError("stale or foreign snapshot")
        return self._next
