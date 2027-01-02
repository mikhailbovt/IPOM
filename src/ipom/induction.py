"""Learn an ordered composition by evaluating terminal outcomes on private copies."""

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .codec import decode, encode
from .exchange import Session
from .experience import Learner, Personal
from .journal import Conflict
from .manifest import _digest, _reference
from .ports import _names
from .program import Program, Selection, infer_in_session
from .workspace import check_name

if TYPE_CHECKING:
    from ._continuation import Frame


_RULE = "ipom-order-v1"


class Unresolved(Conflict):
    """The public order family cannot be uniquely identified at this tolerance."""

    def __init__(self, assessment: Selection):
        super().__init__("program unresolved, no update")
        self.assessment = assessment


@dataclass(frozen=True)
class ProgramStudy:
    """A bounded search. Inputs are port roles of the region that issued the question.

    Outputs are temporary addresses authorized for the primitives. Loss is the
    mean of the per-issue terminal mean squared errors. Budget counts batched
    primitive invocations, including every issue and unsuccessful alternative.
    """

    initial: str
    actions: tuple[str, ...]
    outputs: tuple[str, ...]
    candidates: tuple[tuple[str, ...], ...]
    max_loss: float
    min_margin: float
    budget: int

    def __post_init__(self) -> None:
        check_name(self.initial)
        _names(self.actions)
        _names(self.outputs)
        if (
            not self.actions or self.initial in self.actions or len(self.actions) != len(self.outputs)
            or type(self.budget) is not int or not 0 < self.budget < 2**63
            or type(self.candidates) is not tuple or len(self.candidates) < 2
            or any(type(c) is not tuple or len(c) != len(self.actions) for c in self.candidates)
            or any(type(n) is not float or not math.isfinite(n) or n < 0 for n in (self.max_loss, self.min_margin))
        ):
            raise ValueError("invalid search specification")
        for sequence in self.candidates:
            for part in sequence:
                check_name(part)
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("program candidates must differ")

    def _data(self) -> dict:
        return {
            "initial": self.initial, "actions": list(self.actions), "outputs": list(self.outputs),
            "candidates": [list(seq) for seq in self.candidates],
            "max_loss": self.max_loss, "min_margin": self.min_margin, "budget": self.budget,
        }

    def _work(self, count: int) -> int:
        steps = len(self.candidates) * len(self.actions) * count
        if not count or steps > self.budget:
            raise Conflict("insufficient primitive budget or missing measurements")
        return steps

    def _contract(self, view, owner):
        spec = view._regions[owner].spec
        names = sorted({name for row in self.candidates for name in row})
        if (
            set(names) != set(spec.requires) or spec.carry is not None
            or set(spec.reads) != {self.initial, *self.actions} or len(spec.writes) != 1
        ):
            raise ValueError("declare the exact primitive set and measurement layout")
        value = spec.reads[self.initial]
        action = spec.reads[self.actions[0]]
        if (
            value != next(iter(spec.writes.values()))
            or any(spec.reads[k] != action for k in self.actions)
        ):
            raise ValueError("inconsistent value or action role")
        if len(view._regions[owner].closure) > view._capacity:
            raise Conflict("owner and dependencies exceed the capacity")
        return tuple((n, view.versions()[n]) for n in names), value, action

    def _select(self, view, owner, support, losses) -> Selection:
        catalog, value, action = self._contract(view, owner)
        if (
            len(losses) != len(self.candidates)
            or any(type(v) is not float or v < 0 or not math.isfinite(v) for v in losses)
        ):
            raise ValueError("incomplete or invalid evidence")
        first, second = sorted(range(len(losses)), key=losses.__getitem__)[:2]
        margin = losses[second] - losses[first]
        winner = None
        if losses[first] <= self.max_loss and margin > 0 and margin >= self.min_margin:
            winner = Program(self.candidates[first], catalog, support, value, action)
        return Selection(winner, self.candidates, tuple(losses), margin)

    def _material(self, image: str) -> bytes:
        return encode({"profile": _RULE, "image": image, "study": self._data()})

    def _learner(self, frame: "Frame", region: str) -> Learner:
        view = frame.view
        self._contract(view, region)
        if region in frame.practice.personal:
            raise Conflict("this search requires an untrained program owner")
        claims = frame.practice.questions

        def train(ctx, examples):
            work = self._work(len(examples))
            combined = []
            labels = tuple(e.source for e in examples)
            for example in examples:
                # Never carry the latest W into a trial of a past question.
                case = Session(view.owner, view.ports, batch=view._batch,
                               capacity=view._capacity, device=view._device)
                case._regions = view._regions.copy()
                case._live = view._live.copy()
                addresses = claims[example.request]["bindings"]
                if len(set(addresses.values())) != len(addresses):
                    raise Conflict("ambiguous input bindings")
                for i, (key, sample) in enumerate(example.inputs.items()):
                    name = f"trial-input-{i}"
                    nonce = 0
                    while name in case._live or name in view._retired:
                        nonce += 1
                        name = f"trial-input-{i}-{nonce}"
                    case.observe(addresses[key], sample, source=name)
                result = infer_in_session(
                    case, self.candidates, addresses[self.initial],
                    tuple(addresses[n] for n in self.actions), self.outputs, example.target,
                    support=(example.source,), max_loss=self.max_loss,
                    min_margin=self.min_margin, budget=self.budget,
                )
                combined.append(result.selection.losses)
            losses = [math.fsum(group) / len(examples) for group in zip(*combined, strict=True)]
            selection = self._select(view, region, labels, losses)
            plan = selection.program
            if plan is None:
                raise Unresolved(selection)
            return Personal(programs={
                "profile": _RULE, "study": self._data(), "spent": work,
                "steps": list(plan.steps), "catalog": dict(plan.catalog), "support": list(labels),
                "losses": losses, "margin": selection.margin, "image": frame.image.digest,
            })

        return Learner.bind(_RULE, self._material(frame.image.digest), train)


def _selection(frame: "Frame", owner: str) -> Selection:
    frame.view._current()
    item = frame.practice.personal.get(owner)
    if item is None or item["rule"] != _RULE:
        raise Conflict("no authorized program for this region")
    private = Personal.restore(item["state"])
    data = private.programs
    cfg = data["study"]
    study = ProgramStudy(
        cfg["initial"], tuple(cfg["actions"]), tuple(cfg["outputs"]),
        tuple(tuple(order) for order in cfg["candidates"]),
        cfg["max_loss"], cfg["min_margin"], cfg["budget"],
    )
    support = tuple(data["support"])
    _reference(data["image"])
    facts = [decode(frame.proofs[source])["question"] for source in support]
    choice = study._select(frame.view, owner, support, data["losses"])
    program = choice.program
    if (
        program is None or any(v is not None for v in (
            private.associative, private.optimizer, private.parameters))
        or item["code"] != _digest(study._material(data["image"]))
        or sorted(support) != item["support"]
        or [v["request"] for v in facts] != item["requests"]
        or any(v["version"] != item["version"] for v in facts)
        or any(a["issued"] >= b["issued"] for a, b in itertools.pairwise(facts))
        or set(data) != {"profile", "image", "study", "spent", "steps", "catalog", "support", "losses", "margin"}
        or data["profile"] != _RULE
        or encode(data["study"]) != encode(study._data())
        or data["steps"] != list(program.steps)
        or data["catalog"] != dict(program.catalog)
        or type(data["spent"]) is not int or data["spent"] != study._work(len(support))
        or type(data["margin"]) is not float or data["margin"] != choice.margin
    ):
        raise ValueError("program does not match the approved evidence")
    return choice
