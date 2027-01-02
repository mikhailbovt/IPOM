"""An exact, interruptible binding of a learned program to a real working set."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .codec import encode
from .induction import _selection
from .journal import Conflict, Record
from .ports import _names
from .workspace import check_name

if TYPE_CHECKING:
    from ._continuation import Frame


@dataclass(frozen=True)
class Execution:
    """The committed prefix. No executable object is read from storage."""

    owner: str
    initial: str
    actions: tuple[str, ...]
    outputs: tuple[str, ...]
    started: int
    completed: int = 0

    def __post_init__(self) -> None:
        check_name(self.owner)
        check_name(self.initial)
        _names(self.actions)
        _names(self.outputs)
        if (
            self.initial in self.actions or len(self.actions) != len(self.outputs)
            or not set(self.outputs).isdisjoint((self.initial, *self.actions))
            or type(self.started) is not int or self.started < 1
            or type(self.completed) is not int or not 0 <= self.completed < len(self.outputs)
        ):
            raise ValueError("invalid committed prefix")

    @property
    def remaining(self) -> int:
        return len(self.outputs) - self.completed

    def _data(self) -> dict:
        return {
            "owner": self.owner, "initial": self.initial, "actions": list(self.actions),
            "outputs": list(self.outputs), "started": self.started, "completed": self.completed,
        }

    @classmethod
    def _read(cls, payload: dict) -> "Execution":
        plan = cls(**dict(payload, actions=tuple(payload["actions"]), outputs=tuple(payload["outputs"])))
        if encode(payload) != encode(plan._data()):
            raise ValueError("noncanonical continuation")
        return plan

    def _record(self) -> Record:
        inputs = (self.initial, *self.actions, *self.outputs[:self.completed])
        parents = ["enabled_" + self.owner, "training_" + self.owner]
        parents.extend("slot_" + name for name in inputs)
        return Record("intent", "ipom-execution-v1", self._data(), tuple(sorted(parents)))

    def _bind(self, frame: "Frame", *, opening: bool = False):
        view = frame.view
        view._real()
        if self.started + self.completed != view.revision + int(opening):
            raise Conflict("the program no longer owns this revision")
        selected = _selection(frame, self.owner)
        program = selected.program
        cursor = program.start(view, self.initial, self.actions, self.outputs)
        owner = view._regions[self.owner]
        if not (cursor._required <= owner.closure and cursor._support <= owner.evidence):
            raise Conflict("unaccounted program dependencies")
        if len(owner.closure) > view._capacity:
            raise Conflict("capacity exceeded")
        for k in (self.initial, *self.actions):
            edge = view.explain(k)
            if edge.revision >= self.started:
                raise Conflict("input changed since execution began")
        for i, address in enumerate(self.outputs):
            if i >= self.completed:
                if address in view._visible:
                    raise Conflict("program destinations must be free")
                continue
            info = view.explain(address)
            previous = self.initial if not i else self.outputs[i - 1]
            dependencies = {(k, view.explain(k).revision) for k in (previous, self.actions[i])}
            if (
                info.origin != "inferred" or info.revision != self.started + i + 1
                or info.producer != program.steps[i] or not owner.closure <= info.mechanisms
                or not owner.evidence <= info.sources or not dependencies <= info.ancestors
            ):
                raise Conflict("wrong program prefix")
        return cursor._calls[self.completed], owner

    def _advance(self, frame: "Frame"):
        call, owner = self._bind(frame)
        result = frame.view._prepare((call,), owner.closure, owner.evidence).commit()
        frame.clocks[call.region] += 1
        frame.execution = replace(self, completed=self.completed + 1) if self.remaining > 1 else None
        return call, result

    def _interrupt(self, frame: "Frame") -> tuple[str, ...]:
        view = frame.view
        self._bind(frame)
        slots = self.outputs[:self.completed]
        stale = set(view._remove(addresses=slots))
        for key in slots:
            view._visible.pop(key, None)
        frame.execution = None
        view._advance()
        return tuple(sorted(stale.union(slots)))
