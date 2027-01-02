"""Fit and interrupt a finite ordered composition of versioned regional operations."""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .exchange import Receipt, Session
from .paging import Pager, Traffic
from .ports import Call, Schema, _identifier, _names
from .workspace import check_name


@dataclass(frozen=True)
class Primitive:
    version: str
    compute: Callable[[Tensor, Tensor], Tensor]

    def __post_init__(self) -> None:
        _identifier(self.version)
        if not callable(self.compute):
            raise ValueError("a primitive needs a function")


@dataclass(frozen=True)
class Program:
    """An ordered action, valid only for a specific catalog, support and port schema."""

    steps: tuple[str, ...]
    catalog: tuple[tuple[str, str], ...]
    support: tuple[str, ...]
    value: Schema
    action: Schema

    def __post_init__(self) -> None:
        if (
            type(self.steps) is not tuple
            or not self.steps
            or type(self.catalog) is not tuple
            or any(type(row) is not tuple or len(row) != 2 for row in self.catalog)
            or type(self.support) is not tuple
            or not self.support
            or len(set(self.support)) != len(self.support)
            or not isinstance(self.value, Schema)
            or not isinstance(self.action, Schema)
        ):
            raise ValueError("invalid program contract")
        entries = dict(self.catalog)
        _names(tuple(name for name, _ in self.catalog))
        for key in (*entries.values(), *self.support):
            _identifier(key)
        for step in self.steps:
            check_name(step)
            if step not in entries:
                raise ValueError("missing primitive version")

    def start(
        self,
        session: Session,
        initial: str,
        commands: Sequence[str],
        outputs: Sequence[str],
        *,
        pager: Pager | None = None,
    ) -> "Cursor":
        """Validate the complete binding before executing the first step."""
        session._current()
        commands, outputs = tuple(commands), tuple(outputs)
        if len(commands) != len(self.steps) or len(outputs) != len(self.steps):
            raise ValueError("expected one command and one result per step")
        _names(outputs)
        if set(outputs).intersection((initial, *commands)):
            raise ValueError("program outputs must not alias program inputs")
        if not session._live.issuperset(self.support):
            raise ValueError("missing program evidence")
        required = set()
        evidence = set(self.support)
        for name, version in self.catalog:
            entry = session._regions.get(name)
            if entry is None or entry.spec.version != version:
                raise ValueError("program depends on another catalog version")
            required.update(entry.closure)
            evidence.update(entry.evidence)
        if len(required) > session._capacity:
            raise RuntimeError("program exceeds the dependency budget")
        calls = []
        previous = initial
        for step, command, result in zip(self.steps, commands, outputs, strict=True):
            spec = session._regions[step].spec
            if (
                spec.reads != {"value": self.value, "action": self.action}
                or spec.writes != {"value": self.value}
                or spec.carry is not None
            ):
                raise ValueError("incompatible primitive contract")
            for address, role in ((previous, self.value), (command, self.action)):
                port = session.ports[address]
                if port.schema != role or step not in port.readers:
                    raise PermissionError("missing program read access")
            output = session.ports[result]
            if output.schema != self.value or step not in output.writers:
                raise PermissionError("missing program write access")
            calls.append(Call(step, {"value": previous, "action": command}, {"value": result}))
            previous = result
        for name in (initial, *commands):
            source = session.explain(name)
            if any(key in outputs for key, _ in source.ancestors):
                raise ValueError("program overwrites an ancestor of its inputs")
        if pager is not None and not isinstance(pager, Pager):
            raise ValueError("invalid archive reader")
        return Cursor(session, tuple(calls), frozenset(required), frozenset(evidence), pager)


class Cursor:
    """An interruptible cursor tied to the exact version at the last successful step."""

    def __init__(self, session, calls, required, support, pager=None):
        self._pager = pager
        self._last: Traffic | None = None
        self._session = session
        self._token = session._token
        self._calls = calls
        self._required = required
        self._support = support
        self._index = 0
        self._cancelled = False

    @property
    def traffic(self) -> Traffic | None:
        """The last successfully committed step's archive charge."""
        return self._last

    @property
    def remaining(self) -> int:
        return len(self._calls) - self._index

    def cancel(self) -> None:
        self._cancelled = True

    def advance(self) -> Receipt:
        """Publish one step. A changed observed state requires a newly authorized plan."""
        if self._cancelled or not self.remaining:
            raise RuntimeError("program cancelled or completed")
        self._session._current(self._token)
        inputs = ((self._calls[self._index],), self._required, self._support)
        if self._pager is None:
            result = self._session._prepare(*inputs).commit()
        else:
            proposal, traffic = self._pager._prepare(self._session, *inputs)
            result = proposal.commit()
            self._last = traffic
        self._index += 1
        self._token = self._session._token
        return result


@dataclass(frozen=True)
class Selection:
    program: Program | None
    candidates: tuple[tuple[str, ...], ...]
    losses: tuple[float, ...]
    margin: float


@torch.no_grad()
def infer_sequence(
    bank: Mapping[str, Primitive],
    candidates: Sequence[tuple[str, ...]],
    initial: Tensor,
    commands: Sequence[Tensor],
    outcomes: Tensor,
    *,
    value: Schema,
    action: Schema,
    support: tuple[str, ...],
    max_loss: float,
    min_margin: float,
    budget: int,
) -> Selection:
    """Score entire trajectories by their final observation. Abstain on unresolved ties."""
    if (
        type(budget) is not int
        or budget < 1
        or any(type(n) is not float or not math.isfinite(n) or n < 0 for n in (max_loss, min_margin))
        or not isinstance(initial, Tensor)
        or initial.ndim != 2
        or not initial.numel()
        or not isinstance(value, Schema)
        or not isinstance(action, Schema)
    ):
        raise ValueError("invalid search request")
    candidates, commands = tuple(candidates), tuple(commands)
    if (
        not commands
        or len(candidates) < 2
        or any(type(row) is not tuple or len(row) != len(commands) for row in candidates)
        or len(set(candidates)) != len(candidates)
        or len(candidates) * len(commands) > budget
        or not all(isinstance(v, Primitive) for v in bank.values())
    ):
        raise ValueError("invalid candidates or insufficient primitive budget")
    names = {name for row in candidates for name in row}
    catalog = tuple((name, bank[name].version) for name in sorted(names))
    programs = [Program(row, catalog, support, value, action) for row in candidates]
    n, device = len(initial), initial.device
    value.check(initial, n, device)
    value.check(outcomes, n, device)
    for u in commands:
        action.check(u, n, device)
    losses = []
    for candidate in programs:
        y = initial.clone()
        for name, u in zip(candidate.steps, commands, strict=True):
            y = bank[name].compute(y, u.clone())
            value.check(y, n, device)
        loss = float((y.double() - outcomes.double()).square().mean())
        if not math.isfinite(loss):
            raise ValueError("non-finite loss")
        losses.append(loss)
    first, second = sorted(range(len(losses)), key=losses.__getitem__)[:2]
    gap = losses[second] - losses[first]
    admitted = losses[first] <= max_loss and gap > 0 and gap >= min_margin
    return Selection(programs[first] if admitted else None, candidates, tuple(losses), gap)



@dataclass(frozen=True)
class Search:
    """A candidate decision and the measured reads from its isolated trials."""

    selection: Selection
    traffic: tuple[Traffic, ...]


@torch.no_grad()
def infer_in_session(
    session: Session,
    candidates: Sequence[tuple[str, ...]],
    initial: str,
    commands: Sequence[str],
    outputs: Sequence[str],
    outcomes: Tensor,
    *,
    support: tuple[str, ...],
    max_loss: float,
    min_margin: float,
    budget: int,
    pager: Pager | None = None,
) -> Search:
    """Identify a program from whole outcomes. Evaluate each order on a private branch.

    The application supplies independently observed terminal targets. No outcome
    address is added to W. Aborted or unsuccessful searches cannot publish.
    """
    session._real()
    token = session._token
    candidates, commands, outputs = tuple(candidates), tuple(commands), tuple(outputs)
    if (
        type(budget) is not int or budget < 1 or not commands or len(candidates) < 2
        or any(type(c) is not tuple or len(c) != len(commands) for c in candidates)
        or len(set(candidates)) != len(candidates) or len(candidates) * len(commands) > budget
        or any(type(x) is not float or not math.isfinite(x) or x < 0 for x in (max_loss, min_margin))
    ):
        raise ValueError("invalid search or incomplete primitive budget")
    value = session.ports[initial].schema
    action = session.ports[commands[0]].schema
    value.check(outcomes, session._batch, session._device)
    versions = session.versions()
    names = sorted({key for order in candidates for key in order})
    entries = tuple((n, versions[n]) for n in names)
    plans = [Program(row, entries, support, value, action) for row in candidates]
    losses = []
    traffic = []
    for index, plan in enumerate(plans):
        session._current(token)
        branch = session.imagine(f"order_{index}")
        try:
            cursor = plan.start(branch, initial, commands, outputs, pager=pager)
            while cursor.remaining:
                cursor.advance()
                if cursor.traffic is not None:
                    traffic.append(cursor.traffic)
            final = branch.read(outputs[-1])
            loss = float((final.double() - outcomes.double()).square().mean())
            if not math.isfinite(loss):
                raise ValueError("non-finite loss")
            losses.append(loss)
        finally:
            branch.cancel()
    session._current(token)
    first, second = sorted(range(len(losses)), key=losses.__getitem__)[:2]
    gap = losses[second] - losses[first]
    found = losses[first] <= max_loss and gap > 0 and gap >= min_margin
    selected = Selection(plans[first] if found else None, candidates, tuple(losses), gap)
    return Search(selected, tuple(traffic))
