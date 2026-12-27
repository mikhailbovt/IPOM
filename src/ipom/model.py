"""Shared token ingress and explicitly selected modules over one snapshot."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import cast

import torch
from torch import Tensor, nn

from .core import GraphTrace, NativeCore
from .core.scans import require_tensor
from .module import SHARED, WIDTH, NativeModule
from .workspace import IPOMState, ModuleSpec, Proposal, Slot, check_name


class IPOM(nn.Module):
    """A shared kernel and independently parameterized modules with 16-wide ports.

    The caller selects a set of modules before the forward pass. Each selected
    module reads the same workspace version. The caller decides whether to keep
    the proposed successor, including both its public and private state.
    """

    width = WIDTH

    def __init__(
        self, modules: Sequence[ModuleSpec], *, seed: int = 0, dtype: torch.dtype = torch.float64
    ) -> None:
        super().__init__()
        if not isinstance(modules, Sequence):
            raise ValueError("modules must be an ordered sequence")
        specs = tuple(modules)
        if not specs or any(type(s) is not ModuleSpec for s in specs):
            raise ValueError("provide at least one ModuleSpec")
        names = {s.name for s in specs}
        if len(names) != len(specs) or any(hasattr(nn.ModuleDict(), key) for key in names):
            raise ValueError("module names must be unique and cannot shadow container attributes")
        self.specs = specs
        self._binding = object()
        self.kernel = NativeCore(SHARED, seed=seed, dtype=dtype)
        self.units = nn.ModuleDict(
            {
                spec.name: NativeModule(seed=(seed + i + 1) % (2**63), dtype=dtype)
                for i, spec in enumerate(specs)
            }
        )

    def unit(self, name: str) -> NativeModule:
        """Return one registered module, including its capsule and memory."""
        return cast(NativeModule, self.units[name])

    def initial_state(self, observations: Mapping[str, Tensor]) -> IPOMState:
        """Copy named inputs of shape [batch, 16] into a fresh, independent state."""
        if "context" in observations:
            raise ValueError("provide observations without the reserved context slot")
        workspace = {}
        batch = None
        for name, value in observations.items():
            check_name(name)
            if not isinstance(value, Tensor) or value.ndim != 2 or not 1 <= value.shape[0] <= 16:
                raise ValueError("expected a tensor with 1 to 16 batch lanes")
            if batch is None:
                batch = value.shape[0]
            require_tensor(value, (batch, WIDTH), like=self.kernel.embedding.weight, name=name)
            workspace[name] = Slot(value.clone(), "observed", "input", 0)
        if batch is None:
            raise ValueError("empty observations")
        states = {name: self.unit(name).initial_state(batch) for name in self.units}
        return IPOMState(self.kernel.initial_state(batch), states, workspace, self._binding)

    def _check(self, state: IPOMState) -> None:
        if type(state) is not IPOMState or state._model is not self._binding:
            raise ValueError("state belongs to a different model")

    def ingest(self, token_ids: Tensor, state: IPOMState, *, read: str) -> Proposal:
        """Close a token block and propose the context for subsequent module rounds."""
        self._check(state)
        if not isinstance(token_ids, Tensor) or token_ids.ndim != 2 or not token_ids.shape[1]:
            raise ValueError("ingress requires a nonempty token sequence")
        if read == "context":
            raise ValueError("ingress needs an explicit input slot")
        result = self.kernel(token_ids, state.core, state.read(read), ("common",), flush=True)
        v = state.version + 1
        context = Slot(
            result.workspace_proposals["common"],
            "imagined" if state.branch is not None else "inferred",
            "kernel",
            v,
        )
        after = replace(
            state, core=result.state, version=v, workspace={**state.workspace, "context": context}
        )
        return Proposal(state, after, ("context",), {"kernel": result.trace}, result.logits)

    def _select(self, state: IPOMState, active: Sequence[str]) -> tuple[ModuleSpec, ...]:
        if (
            not isinstance(active, Sequence)
            or isinstance(active, str)
            or not active
            or any(type(name) is not str for name in active)
        ):
            raise ValueError("active must be a nonempty sequence of module names")
        names = set(active)
        if len(names) != len(active) or not names.issubset(self.units):
            raise ValueError("unknown or duplicate module")
        selected = tuple(spec for spec in self.specs if spec.name in names)
        # Check the entire plan before executing any module. A module may update
        # its own input slot, but peers cannot read or overwrite that slot here.
        writes = {spec.write for spec in selected}
        if len(writes) != len(selected):
            raise ValueError("write/write conflict")
        if any(spec.read in writes and spec.read != spec.write for spec in selected):
            raise ValueError("read/write conflict: separate the modules into two rounds")
        missing = ({"context"} | {s.read for s in selected}) - state.workspace.keys()
        if missing:
            raise KeyError(f"missing slots: {sorted(missing)}")
        for spec in selected:
            memory = self.unit(spec.name).memory
            if state.modules[spec.name].association.steps >= memory.config.max_writes:
                raise ValueError(f"association lifetime exhausted for {spec.name}")
        return selected

    def forward(self, state: IPOMState, *, active: Sequence[str]) -> Proposal:
        """Propose one synchronous round, leaving inactive modules untouched."""
        self._check(state)
        selected = self._select(state, active)
        v = state.version + 1
        context = state.read("context")
        modules = dict(state.modules)
        writes: dict[str, Slot] = {}
        traces: dict[str, GraphTrace] = {}
        for spec in selected:
            value, private, trace = self.unit(spec.name)(
                state.read(spec.read), context, state.modules[spec.name]
            )
            writes[spec.write] = Slot(
                value, "imagined" if state.branch is not None else "inferred", spec.name, v
            )
            modules[spec.name] = private
            traces[spec.name] = trace
        after = replace(state, version=v, modules=modules, workspace={**state.workspace, **writes})
        return Proposal(state, after, tuple(writes), traces)
