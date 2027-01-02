"""One-owner rounds over a typed workspace. Eager publication, explicit lineage."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import torch
from torch import Tensor

from .ports import (
    Access,
    Call,
    Change,
    Handler,
    Lineage,
    Region,
    _Cell,
    _Entry,
    _identifier,
    _names,
)
from .workspace import check_name


class MissingContext(RuntimeError):
    """The requested history is absent from the current private carry."""


@dataclass(frozen=True)
class Receipt:
    revision: int
    branch: str | None
    requested: tuple[str, ...]
    active: tuple[tuple[str, str], ...]
    reads: tuple[tuple[str, int], ...]
    writes: tuple[str, ...]
    invalidated: tuple[str, ...]


class Pending:
    """A private set of proposed changes. Only its original session can publish it."""

    def __init__(self, session, token, writes, states, calls, closure, reads):
        self._session = session
        self._token = token
        self._writes = writes
        self._states = states
        self._calls = calls
        self._closure = closure
        self._reads = reads

    def preview(self, address: str) -> Tensor:
        self._session._current(self._token)
        return self._writes[address].value.clone()

    def commit(self) -> Receipt:
        return self._session.commit(self)


class Session:
    """A synchronous coordinator for trusted, pure regional functions.

    The caller owns all ingress, package admission and observation sources.
    One round cannot read any address it writes. A revision change makes all
    pending proposals and outstanding branches of that revision unusable.
    """

    def __init__(
        self,
        owner: str,
        ports: Mapping[str, Access],
        *,
        batch: int = 1,
        capacity: int = 64,
        device: str | torch.device = "cpu",
    ) -> None:
        _identifier(owner)
        if not isinstance(ports, Mapping) or not ports or not all(isinstance(x, Access) for x in ports.values()):
            raise ValueError("expected named access declarations")
        _names(tuple(ports))
        if any(type(n) is not int or n < 1 for n in (batch, capacity)):
            raise ValueError("batch size and coalition capacity must be positive")
        self._owner = owner
        self._ports = MappingProxyType(dict(ports))
        self._batch = batch
        self._device = torch.device(device)
        self._capacity = capacity
        self._revision = 0
        self._token = object()
        self._branch: str | None = None
        self._parent: tuple[Session, object] | None = None
        self._working = False
        self._closed = False
        self._visible: dict[str, _Cell] = {}
        self._private: dict[str, _Cell] = {}
        self._regions: dict[str, _Entry] = {}
        self._used: set[tuple[str, str]] = set()
        self._live: set[str] = set()
        self._retired: set[str] = set()

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def branch(self) -> str | None:
        return self._branch

    @property
    def ports(self) -> Mapping[str, Access]:
        return self._ports

    def _current(self, token: object | None = None) -> None:
        if self._closed or self._working or (token is not None and token is not self._token):
            raise RuntimeError("cancelled, reentrant or stale operation")
        if self._parent:
            parent, expected = self._parent
            parent._current(expected)

    def _real(self) -> None:
        self._current()
        if self.branch is not None:
            raise RuntimeError("an alternative cannot publish real events or change a package")

    def _advance(self) -> None:
        self._token = object()
        self._revision += 1

    def _new(self, source: str) -> None:
        _identifier(source)
        if source in self._live or source in self._retired:
            raise ValueError("source already used in this life")

    def cite(self, source: str) -> None:
        """Register a distinct, externally verified evidence identifier for a package."""
        self._real()
        self._new(source)
        self._live.add(source)
        self._advance()

    def _remove(self, *, addresses=(), mechanisms=(), sources=()) -> tuple[str, ...]:
        overwritten = {(k, self._visible[k].lineage.revision) for k in addresses if k in self._visible}

        def obsolete(cell: _Cell) -> bool:
            info = cell.lineage
            return (
                not info.sources.isdisjoint(sources)
                or not info.mechanisms.isdisjoint(mechanisms)
                or not info.ancestors.isdisjoint(overwritten)
            )

        stale = tuple(sorted(k for k, cell in self._visible.items() if obsolete(cell)))
        private = [k for k, cell in self._private.items() if obsolete(cell)]
        for k in stale:
            del self._visible[k]
        for k in private:
            del self._private[k]
        return stale

    def _put(self, address: str, value: Tensor, source: str | None) -> tuple[str, ...]:
        port = self.ports[address]
        if not port.observed:
            raise PermissionError("cannot inject a regional output")
        port.schema.check(value, self._batch, self._device)
        if source is None:
            prior = self._visible[address]
            record = Lineage(self.owner, port.entity, "intervention", "imagined", self.revision + 1,
                             self.branch, prior.lineage.sources, frozenset(), frozenset())
        else:
            record = Lineage(self.owner, port.entity, "ingress", "observed", self.revision + 1,
                             None, frozenset([source]), frozenset(), frozenset())
        new = _Cell(value.clone(), record)
        removed = self._remove(addresses=[address])
        self._visible[address] = new
        self._advance()
        return removed

    def observe(self, address: str, value: Tensor, *, source: str) -> tuple[str, ...]:
        """Replace an observation, invalidating the descendants of the previous value."""
        self._real()
        self._new(source)
        removed = self._put(address, value, source)
        self._live.add(source)
        return removed

    def revoke(self, source: str) -> tuple[str, ...]:
        """Revoke all computation and learned packages that use this evidence."""
        self._real()
        if source not in self._live:
            raise KeyError(source)
        self._live.remove(source)
        self._retired.add(source)
        self._regions = {n: entry for n, entry in self._regions.items() if source not in entry.evidence}
        removed = self._remove(sources=[source])
        self._advance()
        return removed

    def install(self, spec: Region, apply: Handler, *, replaces: str | None = None) -> tuple[str, ...]:
        """Admit a new version with dependencies that are already present.

        Replacements retire dependents. Reinstall them explicitly after review.
        """
        self._real()
        if not isinstance(spec, Region) or not callable(apply):
            raise ValueError("invalid region")
        name = spec.name
        previous = self._regions.get(name)
        if replaces != (previous.spec.version if previous else None):
            raise ValueError("expected version does not match current version")
        key = (name, spec.version)
        if key in self._used:
            raise ValueError("a retired identity cannot be reused")
        if not self._live.issuperset(spec.support):
            raise ValueError("missing or revoked support")
        closure = {key}
        evidence = set(spec.support)
        for parent in spec.requires:
            entry = self._regions[parent]
            if any(n == name for n, _ in entry.closure):
                raise ValueError("cyclic dependency")
            closure.update(entry.closure)
            evidence.update(entry.evidence)
        candidate = _Entry(spec, apply, frozenset(closure), frozenset(evidence))
        removed = self._retire(name) if previous else ()
        self._regions[name] = candidate
        self._used.add(key)
        self._advance()
        return removed

    def _retire(self, name: str) -> tuple[str, ...]:
        key = (name, self._regions[name].spec.version)
        self._regions = {n: e for n, e in self._regions.items() if key not in e.closure}
        return self._remove(mechanisms=[key])

    def retire(self, name: str) -> tuple[str, ...]:
        self._real()
        removed = self._retire(name)
        self._advance()
        return removed

    def versions(self) -> dict[str, str]:
        self._current()
        return {n: e.spec.version for n, e in self._regions.items()}

    def read(self, address: str) -> Tensor:
        self._current()
        return self._visible[address].value.clone()

    def explain(self, address: str) -> Lineage:
        self._current()
        return self._visible[address].lineage

    def addresses(self) -> tuple[str, ...]:
        self._current()
        return tuple(sorted(self._visible))

    def imagine(self, name: str, **changes: Tensor) -> "Session":
        """Share the starting view. Changes remain private to this one alternative."""
        self._real()
        check_name(name)
        copy = Session(self.owner, self.ports, batch=self._batch, capacity=self._capacity, device=self._device)
        copy._parent = self, self._token
        copy._branch = name
        copy._revision = self.revision
        copy._regions = self._regions
        copy._live = self._live
        copy._visible = self._visible.copy()
        copy._private = self._private.copy()
        for address, value in changes.items():
            copy._put(address, value, None)
        return copy

    def cancel(self) -> None:
        if self.branch is None:
            raise RuntimeError("only alternatives can be cancelled")
        if self._working:
            raise RuntimeError("cannot cancel inside an active call")
        self._visible.clear()
        self._private.clear()
        self._closed = True

    def _bind(self, calls: tuple[Call, ...], required: frozenset[tuple[str, str]]):
        if not calls or not all(isinstance(c, Call) for c in calls):
            raise ValueError("expected at least one call")
        _names(tuple(c.region for c in calls))
        closure = set(required)
        reads: set[tuple[str, int]] = set()
        ancestors: set[tuple[str, int]] = set()
        writes: set[str] = set()
        for call in calls:
            entry = self._regions[call.region]
            spec = entry.spec
            closure.update(entry.closure)
            if len(closure) > self._capacity:
                raise RuntimeError("coalition exceeds the declared limit")
            if spec.reads.keys() != call.reads.keys() or spec.writes.keys() != call.writes.keys():
                raise ValueError("incomplete or unexpected binding")
            if call.resume_from is not None:
                if spec.carry is None:
                    raise ValueError("a stateless region cannot resume")
                for address in call.resume_from:
                    port = self.ports.get(address)
                    if port is None or call.region not in port.readers:
                        raise PermissionError("unauthorized history dependency")
                carry = self._private.get(call.region)
                if carry is None or any(
                    key not in self._visible
                    or (key, self._visible[key].lineage.revision) not in carry.lineage.ancestors
                    for key in call.resume_from
                ):
                    raise MissingContext("required prior observations are unavailable")
            if call.region in self._private:
                ancestors.update(self._private[call.region].lineage.ancestors)
            for role, address in call.reads.items():
                access = self.ports[address]
                if call.region not in access.readers or access.schema != spec.reads[role]:
                    raise PermissionError("unauthorized or incompatible read")
                info = self._visible[address].lineage
                reads.add((address, info.revision))
                ancestors.update(info.ancestors)
            for role, address in call.writes.items():
                access = self.ports[address]
                if call.region not in access.writers or access.schema != spec.writes[role]:
                    raise PermissionError("unauthorized or incompatible write")
                if address in writes:
                    raise ValueError("write conflict")
                writes.add(address)
        if any(a in writes for a, _ in reads | ancestors):
            raise ValueError("read/write conflict, including a transitive dependency")
        return tuple(sorted(closure)), tuple(sorted(reads))

    def _invoke(
        self,
        call: Call,
        writes: dict[str, _Cell],
        states: dict[str, _Cell],
        required: frozenset[tuple[str, str]],
        support: frozenset[str],
    ) -> None:
        name = call.region
        private = self._private.get(name)
        entry = self._regions[name]
        inputs = {role: self._visible[a].value.clone() for role, a in call.reads.items()}
        outcome = entry.apply(MappingProxyType(inputs), None if private is None else private.value.clone())
        self._stage(call, outcome, writes, states, required, support)

    def _stage(
        self,
        call: Call,
        outcome: Change,
        writes: dict[str, _Cell],
        states: dict[str, _Cell],
        required: frozenset[tuple[str, str]],
        support: frozenset[str],
    ) -> None:
        name = call.region
        private = self._private.get(name)
        entry = self._regions[name]
        if not isinstance(outcome, Change) or not isinstance(outcome.writes, Mapping):
            raise ValueError("a handler must return a Change")
        if outcome.writes.keys() != call.writes.keys():
            raise ValueError("undeclared or missing output")
        requirements = entry.spec.carry
        if (requirements is None) != (outcome.state is None):
            raise ValueError("carry contract violated")
        sources = set(entry.evidence | support)
        mechanisms = set(entry.closure | required)
        dependencies = {(a, self._visible[a].lineage.revision) for a in call.reads.values()}
        prior = [self._visible[a] for a in call.reads.values()]
        if private is not None:
            prior.append(private)
        for cell in prior:
            sources.update(cell.lineage.sources)
            mechanisms.update(cell.lineage.mechanisms)
            dependencies.update(cell.lineage.ancestors)

        def created(entity: str, x: Tensor) -> _Cell:
            info = Lineage(
                self.owner, entity, name, "inferred" if self.branch is None else "imagined",
                self.revision + 1, self.branch, frozenset(sources), frozenset(mechanisms),
                frozenset(dependencies),
            )
            return _Cell(x.clone(), info)

        for role, address in call.writes.items():
            value = outcome.writes[role]
            access = self.ports[address]
            access.schema.check(value, self._batch, self._device)
            writes[address] = created(access.entity, value)
        if requirements is not None and outcome.state is not None:
            requirements.check(outcome.state, self._batch, self._device)
            states[name] = created(name, outcome.state)

    def prepare(self, calls: Sequence[Call]) -> Pending:
        """Validate the entire coalition, then compute proposals against one snapshot."""
        return self._prepare(calls, frozenset(), frozenset())

    def _prepare(
        self,
        calls: Sequence[Call],
        required: frozenset[tuple[str, str]],
        support: frozenset[str],
    ) -> Pending:
        self._current()
        token = self._token
        calls = tuple(calls)
        self._current(token)
        active, reads = self._bind(calls, required)
        writes: dict[str, _Cell] = {}
        states: dict[str, _Cell] = {}
        self._working = True
        try:
            for call in calls:
                self._invoke(call, writes, states, required, support)
        finally:
            self._working = False
        self._current(token)
        return Pending(self, token, writes, states, tuple(c.region for c in calls), active, reads)

    def commit(self, proposal: Pending) -> Receipt:
        if not isinstance(proposal, Pending) or proposal._session is not self:
            raise ValueError("foreign proposal")
        self._current(proposal._token)
        removed = self._remove(addresses=proposal._writes)
        self._visible.update(proposal._writes)
        self._private.update(proposal._states)
        self._advance()
        return Receipt(self.revision, self.branch, proposal._calls, proposal._closure,
                       proposal._reads, tuple(sorted(proposal._writes)), removed)

    def run(self, *calls: Call) -> Receipt:
        return self.prepare(calls).commit()
