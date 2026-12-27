"""A private Common/Reason graph, fast associations and a local operator."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .associative import AssociativeState, NativeAssociativeMemory
from .core import CoreConfig, Edge, GraphTrace, NativeStreamBlock, NonlinearCapsule, RegionalGraph
from .core.scans import require_tensor

WIDTH = 16
SHARED = CoreConfig(
    width=WIDTH,
    ffn_width=32,
    rank=4,
    stream_layers=1,
    workspace_width=WIDTH,
    vocab_size=64,
    regional_block=32,
    region_names=("common",),
    edges=(),
)
PRIVATE = CoreConfig(
    width=WIDTH,
    ffn_width=32,
    rank=4,
    stream_layers=1,
    workspace_width=WIDTH,
    vocab_size=64,
    regional_block=32,
    region_names=("common", "reason"),
    edges=(Edge("common", "reason", "context"), Edge("reason", "common", "result")),
)


@dataclass(frozen=True, eq=False)
class ModuleState:
    """One module's private state. All tensors have an independent batch axis."""

    stream: Tensor
    regions: Tensor
    association: AssociativeState


class NativeModule(nn.Module):
    """Compute a proposed workspace value and the matching private state."""

    def __init__(self, *, seed: int, dtype: torch.dtype) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.input_bridge = nn.Linear(WIDTH, WIDTH)
            self.shared_bridge = nn.Linear(WIDTH, WIDTH)
            self.stream = NativeStreamBlock(PRIVATE)
            self.graph = RegionalGraph(PRIVATE)
            self.output_bridge = nn.Linear(WIDTH, WIDTH)
            self.capsule = NonlinearCapsule(WIDTH, (0, 1, 2, 3), (0, 1), hidden=8)
            self.to(dtype=dtype)
        self.memory = NativeAssociativeMemory(seed=(seed + 101) % (2**63), dtype=dtype)

    def initial_state(self, batch: int) -> ModuleState:
        memory = self.memory.initial_state(batch)
        zeros = self.input_bridge.weight.new_zeros
        return ModuleState(zeros(batch, WIDTH), zeros(batch, 2, WIDTH), memory)

    def forward(
        self, features: Tensor, context: Tensor, state: ModuleState
    ) -> tuple[Tensor, ModuleState, GraphTrace]:
        """Read old memory, exchange messages once, then propose a delta write."""
        weight = self.input_bridge.weight
        batch = features.shape[0]
        require_tensor(context, (batch, WIDTH), like=weight, name="shared context")
        require_tensor(state.stream, (batch, WIDTH), like=weight, name="private stream")
        require_tensor(state.regions, (batch, 2, WIDTH), like=weight, name="private regions")
        recalled = self.memory.read(features, state.association)
        local = self.input_bridge(features + recalled)
        event, stream = self.stream(local.unsqueeze(1), self.shared_bridge(context), state.stream)
        regions, trace = self.graph(
            state.regions,
            {"common": local, "reason": local},
            {"common": event[:, 0]},
            PRIVATE.region_names,
        )
        port = (
            self.graph.cell("common").output_port(regions[:, 0])
            + self.graph.cell("reason").output_port(regions[:, 1])
        ) / 2
        value = self.capsule(self.output_bridge(port))
        memory = self.memory.write(features, value, state.association)
        return value, ModuleState(stream, regions, memory), trace
