"""One shared kernel invocation across homogeneous, independently authorized pages."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import torch
from torch import Tensor

from .accelerator import NativeScan
from .core.scans import _mapped_checks, require_tensor
from .exchange import Pending, Session
from .ports import Call, Change, Region
from .stack import RegionalStack
from .workspace import check_name

Fields = Mapping[str, Tensor]
Inlet = Callable[[Fields, Tensor, Fields], tuple[Tensor, Tensor]]
Outlet = Callable[[Tensor, Tensor, Fields], Fields]


def _signature(stack: RegionalStack) -> tuple:
    params = tuple(stack.parameters())
    if any(m.training for m in stack.modules()) or any(
        p.requires_grad or p.is_inference() for p in params
    ):
        raise ValueError("a group requires a frozen evaluation stack with tracked versions")
    return (
        stack.depth, stack.width,
        tuple((id(p), p._version, p.data_ptr(), p.device, p.dtype, p.shape) for p in params),
    )


def _map(function, *data):
    """Preserve scan failures even when an adapter discards its own scan result."""
    def checked(*items):
        with _mapped_checks() as checks:
            out = function(*items)
            flag = torch.stack(checks).all() if checks else ()
        return out, flag

    result, flag = torch.vmap(checked, randomness="error")(*data)
    if isinstance(flag, Tensor) and not bool(flag.all()):
        raise ValueError("non-finite scan inside a regional adapter")
    return result


@dataclass(frozen=True, eq=False)
class StreamGroup:
    """Shared frozen stack and pure, tensor-only local adapters for one schema.

    A member's inlet sees (inputs, own_page, dependencies) and returns a
    [batch, steps, width] tensor and [batch, steps] boolean validity.
    Its outlet receives (sequence, own_page, dependencies) and returns the
    declared write mapping. The shared stack executes the independent lanes.
    Use an immutable stack, adapters and scan implementation for the entire
    lifetime of an installed version. The host is responsible for their identity.
    """

    stack: RegionalStack
    inlet: Inlet
    outlet: Outlet
    steps: int
    scan: str | NativeScan = "unbound"
    _expected: tuple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.stack) is not RegionalStack or type(self.steps) is not int or self.steps < 1
            or not callable(self.inlet) or not callable(self.outlet)
            or not (isinstance(self.scan, NativeScan) or (
                type(self.scan) is str and self.scan in ("serial", "unbound", "associative")
            ))
        ):
            raise ValueError("invalid shared stream")
        self.stack._validate()
        if next(self.stack.parameters()).device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA stack")
        object.__setattr__(self, "_expected", _signature(self.stack))

    def member(self, name: str) -> "_Member":
        """Bind a function to the name of its own tensor in the pager."""
        check_name(name)
        return _Member(self, name)

    def _check(self) -> None:
        if _signature(self.stack) != self._expected:
            raise RuntimeError("shared stack changed after binding")
        if torch.is_autocast_enabled(next(self.stack.parameters()).device.type):
            raise RuntimeError("use explicit full precision in a stream group")

    def _run(
        self,
        positions: dict[str, Tensor],
        carry: Tensor,
        pages: Tensor,
        shared: Fields,
        *,
        mapped: bool,
    ) -> tuple[Change, ...]:
        self._check()
        anchor = next(self.stack.parameters())
        device = anchor.device
        count, batch = carry.shape[:2]
        tables = MappingProxyType({k: v.to(device) for k, v in shared.items()})
        own = pages.to(device)
        x = {k: v.to(device) for k, v in positions.items()}

        def enter(fields, page):
            stream, mask = self.inlet(MappingProxyType(fields), page, tables)
            if (
                type(stream) is not Tensor or type(mask) is not Tensor
                or stream.shape != (batch, self.steps, self.stack.width)
                or mask.shape != (batch, self.steps) or mask.dtype != torch.bool
                or mask.device != device or mask.layout != torch.strided
                or stream.layout != torch.strided
            ):
                raise ValueError("unexpected adapter output or mask")
            return stream, mask

        def leave(features, page):
            values = self.outlet(features, page, tables)
            if not isinstance(values, Mapping) or not values or any(
                type(t) is not Tensor or t.device != device for t in values.values()
            ):
                raise ValueError("expected a mapping of tensors on the stack device")
            return dict(values)

        if mapped:
            stream, mask = _map(enter, x, own)
        else:
            first, visible = enter({k: t[0] for k, t in x.items()}, own[0])
            stream, mask = first.unsqueeze(0), visible.unsqueeze(0)
        shape = (count, batch, self.steps, self.stack.width)
        require_tensor(stream, shape, like=anchor, name="regional input")
        history = carry.flatten(0, 1).to(device)
        features, updated = self.stack(
            stream.flatten(0, 1), mask.flatten(0, 1), history, scan=self.scan
        )
        full = features.view(shape)
        require_tensor(full, shape, like=anchor, name="regional output")
        if mapped:
            outputs = _map(leave, full, own)
        else:
            outputs = {k: t.unsqueeze(0) for k, t in leave(full[0], own[0]).items()}
        tensors = {k: t.cpu() for k, t in outputs.items()}
        end = updated.reshape(count, batch, self.stack.carry_width).cpu()
        self._check()
        return tuple(
            Change({k: v[i] for k, v in tensors.items()}, end[i]) for i in range(count)
        )


@dataclass(frozen=True, eq=False)
class _Member:
    group: StreamGroup
    name: str

    def validate(self, spec: Region) -> None:
        if (
            self.name != spec.name or spec.carry is None
            or spec.carry.width != self.group.stack.carry_width
            or spec.carry.dtype != next(self.group.stack.parameters()).dtype
        ):
            raise ValueError("the member must own this page and the complete stack carry")
        self.group._check()

    def __call__(self, x: Fields, h: Tensor | None, pages: Fields) -> Change:
        if h is None:
            h = torch.zeros(
                len(next(iter(x.values()))), self.group.stack.carry_width,
                dtype=next(self.group.stack.parameters()).dtype, device="cpu",
            )
        return self.group._run(
            {k: v.unsqueeze(0) for k, v in x.items()},
            h.unsqueeze(0), pages[self.name].unsqueeze(0),
            {k: v for k, v in pages.items() if k != self.name}, mapped=False,
        )[0]


def _compatible(target, calls, pages, max_rows):
    """Check the group before loading a single page."""
    if type(max_rows) is not int or max_rows < len(calls) * target._batch:
        raise ValueError("combined lane budget exceeded")
    signature = None
    for call in calls:
        entry = target._regions[call.region]
        member = entry.apply.function
        if type(member) is not _Member:
            raise ValueError("all calls must use a shared stream group")
        spec = entry.spec
        member.validate(spec)
        key = (call.region, spec.version)
        page = pages[key]
        one = (
            member.group, spec.reads, spec.writes, spec.carry,
            entry.closure - {key}, spec.requires, page.kind, page.shape,
        )
        if signature is None:
            signature = one
        elif signature != one:
            raise ValueError("the calls have different groups, contracts or dependencies")


def _together(
    target: Session, calls: tuple[Call, ...], cache, active, reads, required, support
) -> Pending:
    """Use an already authorized and loaded set of pages for exactly one proposal."""
    target._current()
    token = target._token
    first = target._regions[calls[0].region]
    group = first.apply.function.group
    writes, states = {}, {}
    target._working = True
    try:
        positions = {
            role: torch.stack([target._visible[q.reads[role]].value for q in calls])
            for role in first.spec.reads
        }
        pages = torch.stack([
            cache[(q.region, target._regions[q.region].spec.version)] for q in calls
        ])
        dependencies = {k[0]: cache[k].clone() for k in first.closure if k[0] != first.spec.name}
        initial = torch.zeros(
            target._batch, first.spec.carry.width, dtype=first.spec.carry.dtype, device="cpu"
        )
        carry = torch.stack([
            target._private[q.region].value if q.region in target._private else initial
            for q in calls
        ])
        outcomes = group._run(positions, carry, pages, dependencies, mapped=True)
        for call, change in zip(calls, outcomes, strict=True):
            target._stage(call, change, writes, states, required, support)
    finally:
        target._working = False
    target._current(token)
    return Pending(target, token, writes, states, tuple(q.region for q in calls), active, reads)
