"""A causal token stream coupled to a synchronous graph of recurrent regions."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .components import (
    GraphTrace,
    NativeStreamBlock,
    NonlinearCapsule,
    RegionalGraph,
    WorkspaceBridges,
)
from .config import CoreConfig
from .scans import require_tensor
from .state import CoreState


@dataclass(frozen=True)
class CoreTrace:
    tokens: int
    regional_ticks: int
    phase_transitions: int
    graph_steps: tuple[GraphTrace, ...]
    active_regions: tuple[str, ...]
    scan: str


@dataclass(frozen=True)
class CoreOutput:
    logits: Tensor
    state: CoreState
    workspace_proposals: dict[str, Tensor]
    trace: CoreTrace


class NativeCore(nn.Module):
    """IPOM kernel with tied output weights and caller-owned recurrent state.

    The workspace argument is a compact read port. Bridges return proposals,
    leaving publication and branch selection to the caller.
    """

    def __init__(
        self, config: CoreConfig | None = None, *, seed: int = 0, dtype: torch.dtype = torch.float64
    ) -> None:
        super().__init__()
        self.config = CoreConfig() if config is None else config
        if type(self.config) is not CoreConfig:
            raise ValueError("config must be CoreConfig")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("the kernel supports float32 and float64")
        # Constructors use the CPU generator; restore it on success and failure.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            c = self.config
            self.embedding = nn.Embedding(c.vocab_size, c.width)
            self.stream = nn.ModuleList([NativeStreamBlock(c) for _ in range(c.stream_layers)])
            self.graph = RegionalGraph(c)
            self.bridges = WorkspaceBridges(c)
            self.context_projection = nn.Linear(c.width, c.width)
            self.final_norm = nn.LayerNorm(c.width, eps=c.norm_epsilon)
            # Only this proposal passes through the coordinate-local operator.
            self.capsule = NonlinearCapsule(
                c.workspace_width,
                tuple(range(min(4, c.workspace_width))),
                tuple(range(min(2, c.workspace_width))),
                hidden=c.rank * 2,
            )
            self.to(dtype=dtype)

    @property
    def dtype(self) -> torch.dtype:
        return self.embedding.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def initial_state(self, batch_size: int = 1) -> CoreState:
        """Allocate an independent zero state on the kernel's device."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        c = self.config

        def zeros(*shape: int) -> Tensor:
            return self.embedding.weight.new_zeros(shape)

        return CoreState(
            zeros(c.stream_layers, batch_size, c.width),
            zeros(batch_size, len(c.region_names), c.width),
            zeros(batch_size, c.width),
            zeros(batch_size, c.width),
            zeros(batch_size, c.workspace_width),
        )

    def validate_state(self, state: CoreState, batch_size: int) -> None:
        if type(state) is not CoreState:
            raise ValueError("state must be CoreState")
        c, p = self.config, self.embedding.weight
        shapes = {
            "stream_states": (c.stream_layers, batch_size, c.width),
            "region_states": (batch_size, len(c.region_names), c.width),
            "block_sum": (batch_size, c.width),
            "block_context": (batch_size, c.width),
            "block_workspace": (batch_size, c.workspace_width),
        }
        for name, shape in shapes.items():
            require_tensor(getattr(state, name), shape, like=p, name=name)
        for name in ("token_clock", "regional_clock", "phase_clock", "block_tokens"):
            if type(getattr(state, name)) is not int or getattr(state, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if state.block_tokens >= c.regional_block or state.block_tokens > state.token_clock:
            raise ValueError("invalid pending regional block length")
        if type(state.block_active_regions) is not tuple:
            raise ValueError("state active regions must be a tuple")
        if state.block_tokens:
            if self.graph.active_names(state.block_active_regions) != state.block_active_regions:
                raise ValueError("noncanonical region order in state")
        elif state.block_active_regions or any(
            bool(torch.count_nonzero(tensor))
            for tensor in (state.block_sum, state.block_context, state.block_workspace)
        ):
            raise ValueError(
                "empty regional blocks must have empty coalition and zero pending buffers"
            )
        completed_tokens = state.token_clock - state.block_tokens
        minimum_ticks = (completed_tokens + c.regional_block - 1) // c.regional_block
        if not minimum_ticks <= state.regional_clock <= completed_tokens:
            raise ValueError("regional clock is incompatible with completed token count")

    def parameter_ledger(self) -> dict:
        """Unique nn.Parameter storage is listed once, including all biases/norms."""
        rows = []
        groups: dict[str, int] = {}
        for name, parameter in self.named_parameters():
            group = name.split(".")[0]
            groups[group] = groups.get(group, 0) + parameter.numel()
            rows.append(
                {
                    "name": name,
                    "shape": list(parameter.shape),
                    "count": parameter.numel(),
                    "dtype": str(parameter.dtype),
                    "requires_grad": parameter.requires_grad,
                }
            )
        return {
            "parameters": rows,
            "groups": groups,
            "total": sum(groups.values()),
            "tied_head": "embedding.weight",
            "reserved_parameters": 0,
        }

    def _context(self, regions: Tensor, workspace: Tensor, names: tuple[str, ...]) -> Tensor:
        indices = {name: index for index, name in enumerate(self.config.region_names)}
        # Only selected regions contribute to next block context.
        views = [
            self.graph.cell(name).output_port(regions[:, indices[name]])
            + self.bridges.inputs[name](workspace)
            for name in names
        ]
        return self.context_projection(torch.stack(views, dim=0).mean(dim=0))

    def _regional_tick(
        self,
        regions: Tensor,
        workspace: Tensor,
        block_sum: Tensor,
        block_tokens: int,
        names: tuple[str, ...],
    ) -> tuple[Tensor, GraphTrace]:
        inputs = {name: self.bridges.inputs[name](workspace) for name in names}
        events = {"common": block_sum / block_tokens} if "common" in names else {}
        return self.graph(regions, inputs, events, names)

    def forward(
        self,
        token_ids: Tensor,
        state: CoreState,
        workspace: Tensor,
        active_regions: tuple[str, ...],
        *,
        flush: bool = False,
        phase_transition: bool = False,
        scan: str = "serial",
    ) -> CoreOutput:
        """Advance one chunk, optionally closing the remaining partial block.

        A pending block uses its saved workspace and region set. A new workspace
        takes effect when the next block starts. Phase changes occur at entry.
        """
        c = self.config
        if (
            not isinstance(token_ids, Tensor)
            or token_ids.ndim != 2
            or token_ids.dtype != torch.int64
        ):
            raise ValueError("token_ids must be int64 [batch, time]")
        if token_ids.device != self.device or token_ids.shape[0] < 1:
            raise ValueError("token IDs must use model device and a nonempty batch")
        if token_ids.numel() and (
            bool((token_ids < 0).any()) or bool((token_ids >= c.vocab_size).any())
        ):
            raise ValueError("token ID outside the configured vocabulary")
        if type(flush) is not bool or type(phase_transition) is not bool:
            raise ValueError("flush and phase_transition must be booleans")
        if scan not in ("serial", "associative"):
            raise ValueError("unknown affine scan implementation")
        names = self.graph.active_names(active_regions)
        batch, length = token_ids.shape
        self.validate_state(state, batch)
        require_tensor(
            workspace, (batch, c.workspace_width), like=self.embedding.weight, name="workspace"
        )
        if state.block_tokens and names != state.block_active_regions:
            raise ValueError("coalition changes require a completed or explicitly flushed block")
        if state.block_tokens and phase_transition:
            raise ValueError("phase transitions require an empty block boundary")
        stream_states, regions = state.stream_states, state.region_states
        block_sum, context, block_workspace = (
            state.block_sum,
            state.block_context,
            state.block_workspace,
        )
        pending, cursor = state.block_tokens, 0
        graph_steps: list[GraphTrace] = []
        outputs = []
        embedded = self.embedding(token_ids)
        while cursor < length:
            if pending == 0:
                block_workspace = workspace.clone()
                context = self._context(regions, block_workspace, names)
            take = min(length - cursor, c.regional_block - pending)
            value = embedded[:, cursor : cursor + take]
            next_stream = []
            for layer, previous in zip(self.stream, stream_states, strict=True):
                value, final = layer(value, context, previous, scan=scan)
                next_stream.append(final)
            stream_states = torch.stack(next_stream, dim=0)
            outputs.append(F.linear(self.final_norm(value), self.embedding.weight))
            block_sum = block_sum + value.sum(dim=1)
            pending += take
            cursor += take
            if pending == c.regional_block:
                regions, trace = self._regional_tick(
                    regions, block_workspace, block_sum, pending, names
                )
                graph_steps.append(trace)
                pending = 0
                block_sum = torch.zeros_like(block_sum)
                context = torch.zeros_like(context)
                block_workspace = torch.zeros_like(block_workspace)
        if flush and pending:
            regions, trace = self._regional_tick(
                regions, block_workspace, block_sum, pending, names
            )
            graph_steps.append(trace)
            pending = 0
            block_sum = torch.zeros_like(block_sum)
            context = torch.zeros_like(context)
            block_workspace = torch.zeros_like(block_workspace)
        next_state = CoreState(
            stream_states,
            regions,
            block_sum,
            context,
            block_workspace,
            state.token_clock + length,
            state.regional_clock + len(graph_steps),
            state.phase_clock + int(phase_transition),
            pending,
            names if pending else (),
        )
        logits = (
            torch.cat(outputs, dim=1)
            if outputs
            else self.embedding.weight.new_empty((batch, 0, c.vocab_size))
        )
        proposals = {
            name: self.bridges.outputs[name](regions[:, c.region_names.index(name)])
            for name in names
        }
        if "common" in proposals:
            proposals["common"] = self.capsule(proposals["common"])
        self.validate_state(next_state, batch)
        require_tensor(
            logits, (batch, length, c.vocab_size), like=self.embedding.weight, name="logits"
        )
        for name, value in proposals.items():
            require_tensor(
                value,
                (batch, c.workspace_width),
                like=self.embedding.weight,
                name=f"proposal {name}",
            )
        return CoreOutput(
            logits,
            next_state,
            proposals,
            CoreTrace(
                length, len(graph_steps), int(phase_transition), tuple(graph_steps), names, scan
            ),
        )
