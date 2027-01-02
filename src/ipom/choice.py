"""A bounded choice over hypothetical executions of an approved regional program."""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor

from .codec import decode, encode
from .exchange import Pending, Receipt
from .image import Driver, Package, RegionContext
from .journal import Conflict
from .life import Window
from .manifest import _digest, _reference
from .ports import Call, Change, Region, Schema, _identifier, _names
from .workspace import check_name


@dataclass(frozen=True)
class Decision:
    """Private diagnostics and the receipt for the inferred controls in W.

    No forecast becomes a fact or a published observation. The score table has
    shape (options, batch). Ties select the first option in caller order.
    """

    receipt: Receipt
    index: Tensor
    scores: Tensor
    calls: int


@dataclass(frozen=True)
class DecisionBand:
    """A simultaneous bound on option distance error, fitted on independent cases."""

    image: str
    region: str
    source: str
    observations: str
    options: int
    cases: int
    alpha: float
    radius: float

    def __post_init__(self) -> None:
        _reference(self.image)
        _reference(self.observations)
        _identifier(self.source)
        check_name(self.region)
        if (
            type(self.options) is not int or not 2 <= self.options <= 4096
            or type(self.radius) is not float or not math.isfinite(self.radius) or self.radius < 0
        ):
            raise ValueError("invalid simultaneous band")
        self._rank(self.alpha, self.cases)

    @staticmethod
    def _rank(alpha: float, count: int) -> int:
        if (
            type(alpha) is not float or not 0 < alpha < 1
            or type(count) is not int or not 1 <= count < 2**63
        ):
            raise ValueError("expected alpha in (0, 1) and a positive number of cases")
        # Use integer arithmetic on the supplied probability at quantile boundaries.
        num, den = alpha.as_integer_ratio()
        k = count + 1 - ((count + 1) * num // den)
        if k > count:
            raise ValueError("too few independent cases for this error rate")
        return k

    @staticmethod
    def _distances(cost: Tensor) -> Tensor:
        if (
            not isinstance(cost, Tensor) or cost.layout != torch.strided or cost.is_nested
            or cost.device.type == "meta" or cost.ndim != 2 or not cost.numel() or cost.size(0) < 2
            or cost.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(cost).all()) or bool((cost < 0).any())
        ):
            raise ValueError("expected finite nonnegative option MSEs [options, cases]")
        return cost.detach().to(torch.float64).sqrt()

    @classmethod
    def fit(
        cls, predicted: Tensor, realized: Tensor, *, image: str, region: str, source: str, alpha: float
    ) -> "DecisionBand":
        """Use one column per independent calibration case, in common option order."""
        first, second = cls._distances(predicted), cls._distances(realized)
        if first.shape != second.shape or first.device != second.device:
            raise ValueError("expected paired calibration tables")
        n = first.size(1)
        k = cls._rank(alpha, n)
        errors = (first - second).abs().amax(0)
        radius = errors.sort().values[k - 1].item()
        raw = encode([predicted.detach().cpu(), realized.detach().cpu()])
        return cls(image, region, source, _digest(raw), first.size(0), n, alpha, radius)

    def possible(self, scores: Tensor) -> Tensor:
        """Mask of possible winners. A tie remains ambiguous even at zero radius."""
        distance = self._distances(scores)
        if distance.size(0) != self.options:
            raise ValueError("wrong number of alternatives")
        return (distance - distance.amin(0)) / 2 <= self.radius

    def to_bytes(self) -> bytes:
        return encode({"type": "ipom-decision-band-v1", "fields": asdict(self)})

    @property
    def digest(self) -> str:
        return _digest(self.to_bytes())

    @classmethod
    def restore(cls, raw: bytes, *, expected: str) -> "DecisionBand":
        if type(raw) is not bytes or _digest(raw) != expected:
            raise ValueError("unrecognized decision band")
        body = decode(raw)
        try:
            band = cls(**body["fields"])
        except (KeyError, TypeError) as error:
            raise ValueError("malformed decision band") from error
        if raw != band.to_bytes():
            raise ValueError("noncanonical decision band")
        return band


class AmbiguousChoice(Conflict):
    """At least one lane needs more evidence. No control was published."""

    def __init__(self, possible: Tensor, scores: Tensor, calls: int):
        super().__init__("multiple actions remain plausible")
        self.possible = possible
        self.scores = scores.detach().clone()
        self.calls = calls


@dataclass(frozen=True)
class Planner:
    """Choose a sequence per independent lane by the final mean squared error.

    The dependency is a program owner. The caller must grant the planner access
    to every input and to the terminal forecast. The primitives must be pure,
    stateless and independent across batch lanes.
    """

    program: str
    options: int
    steps: int

    def __post_init__(self) -> None:
        check_name(self.program)
        if (
            type(self.options) is not int or self.options < 2
            or type(self.steps) is not int or self.steps < 1
            or self.work > 4096
        ):
            raise ValueError("expected 2+ alternatives and 1 to 4096 total transitions")

    @property
    def work(self) -> int:
        return self.options * self.steps

    def _region(self, name, revision, state, control):
        reads = {"initial": state, "target": state}
        reads.update({f"action{i}": control for i in range(self.work)})
        writes = {f"selected{i}": control for i in range(self.steps)}
        return Region(name, revision, reads, writes, requires=(self.program,))

    def package(
        self, name: str, revision: str, state: Schema, control: Schema, *, baseline: bool = False,
    ) -> Package:
        """Pin a fixed first-option baseline or a policy requiring a learned order."""
        if type(baseline) is not bool:
            raise ValueError("expected a boolean baseline flag")
        region = self._region(name, revision, state, control)
        return self.driver().package(region, {
            "program": self.program, "options": self.options, "steps": self.steps,
            "baseline": baseline,
        })

    @staticmethod
    def driver() -> Driver:
        """Register once for an image with one or more planning regions."""
        return Driver.bind("ipom-terminal-mse-v1", Path(__file__).read_bytes(), _load)

    def __call__(self, inputs, state):
        raise Conflict("a planner requires an explicit choice and a work limit")


def _load(ctx: RegionContext):
    if ctx.personal is not None or ctx.kernel is not None or ctx.assets:
        raise Conflict("this policy has no private parameters or extra assets")
    options = dict(ctx.parameters)
    first = options.pop("baseline")
    if type(first) is not bool:
        raise ValueError("missing baseline declaration")
    policy = Planner(**options)
    spec = ctx.specification
    if policy._region(spec.name, spec.version, spec.reads["initial"], spec.reads["action0"]) != spec:
        raise ValueError("wrong planner declaration")
    if first:
        def baseline(inputs, state):
            return Change({f"selected{j}": inputs[f"action{j}"] for j in range(policy.steps)})
        return baseline
    return policy


def choose_program(
    window: Window, region: str, initial: str, target: str, options: Sequence[Sequence[str]],
    scratch: Sequence[str], selected: Sequence[str], *, limit: int,
    band: DecisionBand | None = None,
) -> Decision:
    """Compare existing command sequences and infer new commands on a draft.

    All names refer to ports, including each action of each option. Use fresh
    scratch ports and separate output ports. Reading the result does not run
    the selected plan. Use begin_program to start the real execution.
    An optional fitted band can veto the whole batch before publication.
    """
    if not isinstance(window, Window):
        raise TypeError("a living draft or a review window is required")
    frame = window._frame
    frame.require_idle()
    view = frame.view
    token = view._token
    check_name(region)
    entry = view._regions[region]
    policy = entry.apply
    if type(policy) is not Planner:
        raise Conflict("this region is not a planning policy")
    if band is not None and (
        type(band) is not DecisionBand or band.image != frame.image.digest
        or band.region != region or band.options != policy.options
    ):
        raise Conflict("calibration does not match this image and planning region")
    if type(limit) is not int or policy.work > limit:
        raise Conflict("insufficient simulation budget")
    if (
        type(options) not in (tuple, list) or len(options) != policy.options
        or any(type(row) not in (tuple, list) or len(row) != policy.steps for row in options)
        or type(scratch) not in (tuple, list) or len(scratch) != policy.steps
        or type(selected) not in (tuple, list) or len(selected) != policy.steps
    ):
        raise ValueError("wrong number of options, actions or destinations")
    actions = tuple(tuple(row) for row in options)
    names = tuple(slot for row in actions for slot in row)
    scratch, selected = tuple(scratch), tuple(selected)
    _names((initial, target, *scratch, *selected))
    for row in actions:
        _names(row)
    if not set(names).isdisjoint((initial, target, *scratch, *selected)):
        raise ValueError("aliased action or output")
    if not set(scratch).isdisjoint(window.addresses()):
        raise Conflict("scratch ports must be free")
    plan = window.program(policy.program).program
    if len(plan.steps) != policy.steps:
        raise Conflict("a different order length was acquired")
    terminal = view.ports[scratch[-1]]
    if (
        region not in terminal.readers or terminal.schema != plan.value
        or entry.spec.reads["initial"] != plan.value
        or entry.spec.reads["action0"] != plan.action
    ):
        raise PermissionError("missing terminal access or incompatible planning schema")
    call = Call(
        region, dict(initial=initial, target=target, **{f"action{i}": k for i, k in enumerate(names)}),
        {f"selected{i}": k for i, k in enumerate(selected)},
    )
    active, reads = view._bind((call,), frozenset())
    # Reject even a bad last alternative before running the first primitive.
    for row in actions:
        plan.start(view, initial, row, scratch)
    for name, address in zip(plan.steps, selected, strict=True):
        if name not in view.ports[address].readers:
            raise PermissionError("a primitive cannot read the selected control")
    view._current(token)
    goal = view.read(target)
    losses = []
    for i, row in enumerate(actions):
        branch = window.imagine_program(f"trial{i}", policy.program, initial, row, scratch)
        try:
            if branch.explain(scratch[-1]).origin != "imagined":
                raise Conflict("a simulation must produce an imagined forecast")
            score = (branch.read(scratch[-1]) - goal).square().mean(-1)
            if not bool(score.isfinite().all()):
                raise ArithmeticError("unrepresentable terminal error")
            losses.append(score)
        finally:
            branch.cancel()
        view._current(token)
    scores = torch.stack(losses)
    if band is not None:
        possible = band.possible(scores)
        if bool((possible.sum(0) != 1).any()):
            raise AmbiguousChoice(possible, scores, policy.work)
    best = scores.argmin(0)
    rows = torch.arange(len(best), device=best.device)
    outcome = Change({
        f"selected{j}": torch.stack([view.read(row[j]) for row in actions])[best, rows]
        for j in range(policy.steps)
    })
    view._current(token)
    writes = {}
    view._stage(call, outcome, writes, {}, frozenset(), frozenset())
    receipt = Pending(view, token, writes, {}, (region,), active, reads).commit()
    frame.clocks[region] += 1
    window._events.append({
        "op": "choice", "at": receipt.revision, "region": region, "owner": policy.program,
        "versions": dict(receipt.active), "read": dict(call.reads), "write": dict(call.writes),
        "reads": dict(reads), "scratch": list(scratch), "removed": list(receipt.invalidated),
        "calls": policy.work, "index": best.detach().cpu().clone(),
        **({"band": band.digest} if band is not None else {}),
    })
    return Decision(receipt, best, scores, policy.work)
