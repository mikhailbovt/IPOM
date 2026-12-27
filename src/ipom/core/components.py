"""Native stream, synchronous typed regional graph, bridges and local capsule."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import CoreConfig
from .scans import affine_scan_associative, affine_scan_serial, require_tensor


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(width, hidden)
        self.value = nn.Linear(width, hidden)
        self.output = nn.Linear(hidden, width)

    def forward(self, value: Tensor) -> Tensor:
        return self.output(F.silu(self.gate(value)) * self.value(value))


class NativeStreamBlock(nn.Module):
    """Predict affine scan coefficients from the input and frozen context."""

    def __init__(self, config: CoreConfig) -> None:
        super().__init__()
        self.width = config.width
        self.norm = nn.LayerNorm(config.width, eps=config.norm_epsilon)
        self.ffn = SwiGLU(config.width, config.ffn_width)
        self.a_down = nn.Linear(config.width, config.rank, bias=False)
        self.a_up = nn.Linear(config.rank, config.width, bias=False)
        self.b_down = nn.Linear(config.width, config.rank, bias=False)
        self.b_up = nn.Linear(config.rank, config.width, bias=False)

    def forward(
        self, value: Tensor, context: Tensor, initial: Tensor, *, scan: str = "serial"
    ) -> tuple[Tensor, Tensor]:
        parameter = self.norm.weight
        if not isinstance(value, Tensor) or value.ndim != 3:
            raise ValueError("stream input must be [batch, time, width]")
        require_tensor(
            value, (value.shape[0], value.shape[1], self.width), like=parameter, name="stream input"
        )
        require_tensor(context, (value.shape[0], self.width), like=parameter, name="block context")
        require_tensor(initial, (value.shape[0], self.width), like=parameter, name="stream state")
        if scan not in ("serial", "associative"):
            raise ValueError("unknown affine scan implementation")
        u = self.ffn(self.norm(value + context.unsqueeze(1)))
        a = torch.sigmoid(self.a_up(self.a_down(u)))
        b = self.b_up(self.b_down(u))
        implementation = affine_scan_serial if scan == "serial" else affine_scan_associative
        states, final = implementation(a, b, initial)
        output = states + u
        require_tensor(output, tuple(value.shape), like=parameter, name="stream output")
        return output, final


class RegionCell(nn.Module):
    """A bounded candidate, two native FFNs, and explicit recurrent/gate maps."""

    def __init__(self, config: CoreConfig) -> None:
        super().__init__()
        d = config.width
        self.input_port = nn.Linear(d, d)
        self.output_port = nn.Linear(d, d)
        self.input_norm = nn.LayerNorm(d, eps=config.norm_epsilon)
        self.middle_norm = nn.LayerNorm(d, eps=config.norm_epsilon)
        self.ffn1 = SwiGLU(d, config.ffn_width)
        self.ffn2 = SwiGLU(d, config.ffn_width)
        self.recurrent = nn.Linear(d, d)
        self.gate = nn.Linear(d, d)

    def forward(
        self, previous: Tensor, message: Tensor, workspace: Tensor, event: Tensor
    ) -> Tensor:
        combined = previous + self.input_port(message) + workspace + event
        candidate = torch.tanh(
            self.recurrent(previous)
            + self.ffn2(self.middle_norm(self.ffn1(self.input_norm(combined))))
        )
        gate = torch.sigmoid(self.gate(combined))
        return (1 - gate) * previous + gate * candidate


@dataclass(frozen=True)
class GraphTrace:
    executed_regions: tuple[str, ...]
    executed_edges: tuple[tuple[str, str, str], ...]


class RegionalGraph(nn.Module):
    def __init__(self, config: CoreConfig) -> None:
        super().__init__()
        self.config = config
        self.cells = nn.ModuleDict({name: RegionCell(config) for name in config.region_names})
        self.channels = nn.ModuleDict(
            {
                "channel_" + name: nn.Linear(config.width, config.width, bias=False)
                for name in sorted({edge.channel for edge in config.edges})
            }
        )
        self.edge_logits = nn.Parameter(torch.zeros(len(config.edges)))

    def cell(self, name: str) -> RegionCell:
        """Access one of the declared regional cells."""
        return cast(RegionCell, self.cells[name])

    def active_names(self, names: tuple[str, ...]) -> tuple[str, ...]:
        if type(names) is not tuple or not names or any(type(name) is not str for name in names):
            raise ValueError("active_regions must be a nonempty tuple of names")
        if len(set(names)) != len(names) or not set(names).issubset(self.config.region_names):
            raise ValueError("unknown or duplicate active region")
        return tuple(name for name in self.config.region_names if name in names)

    def forward(
        self,
        previous: Tensor,
        workspace_inputs: Mapping[str, Tensor],
        events: Mapping[str, Tensor],
        active_regions: tuple[str, ...],
    ) -> tuple[Tensor, GraphTrace]:
        names = self.active_names(active_regions)
        parameter = self.edge_logits
        if not isinstance(previous, Tensor) or previous.ndim != 3:
            raise ValueError("region states must be [batch, regions, width]")
        batch = previous.shape[0]
        require_tensor(
            previous,
            (batch, len(self.config.region_names), self.config.width),
            like=parameter,
            name="region states",
        )
        if set(workspace_inputs) != set(names) or not set(events).issubset(names):
            raise ValueError("regional inputs must be explicitly scoped to active regions")
        zero = previous.new_zeros((batch, self.config.width))
        for declared_inputs in (workspace_inputs, events):
            for name, value in declared_inputs.items():
                require_tensor(
                    value, tuple(zero.shape), like=parameter, name=f"regional input {name}"
                )
        indices = {name: index for index, name in enumerate(self.config.region_names)}
        enabled = [
            (index, edge)
            for index, edge in enumerate(self.config.edges)
            if edge.source in names and edge.target in names
        ]
        # Read exclusively old states: two graph hops always require two ticks.
        ports = {
            name: self.cell(name).output_port(previous[:, indices[name]])
            for name in names
            if any(edge.source == name for _, edge in enabled)
        }
        messages = {name: zero for name in names}
        for index, edge in enabled:
            message = torch.sigmoid(self.edge_logits[index]) * self.channels[
                "channel_" + edge.channel
            ](ports[edge.source])
            messages[edge.target] = messages[edge.target] + message
        next_states = [
            self.cells[name](
                previous[:, index], messages[name], workspace_inputs[name], events.get(name, zero)
            )
            if name in names
            else previous[:, index]
            for index, name in enumerate(self.config.region_names)
        ]
        result = torch.stack(next_states, dim=1)
        require_tensor(result, tuple(previous.shape), like=parameter, name="regional result")
        return result, GraphTrace(
            names, tuple((edge.source, edge.target, edge.channel) for _, edge in enabled)
        )


class WorkspaceBridges(nn.Module):
    def __init__(self, config: CoreConfig) -> None:
        super().__init__()
        self.inputs = nn.ModuleDict(
            {name: nn.Linear(config.workspace_width, config.width) for name in config.region_names}
        )
        self.outputs = nn.ModuleDict(
            {name: nn.Linear(config.width, config.workspace_width) for name in config.region_names}
        )


class NonlinearCapsule(nn.Module):
    """Trainable operator with explicit read and write coordinates.

    Only the selected inputs reach the body. Output replacement is exact on
    the complement of the write set, including signed zeros.
    """

    read_indices: Tensor
    write_indices: Tensor

    def __init__(
        self,
        width: int,
        read_indices: tuple[int, ...],
        write_indices: tuple[int, ...],
        hidden: int = 16,
    ) -> None:
        super().__init__()
        if type(width) is not int or width < 1 or type(hidden) is not int or hidden < 1:
            raise ValueError("capsule dimensions must be positive integers")
        for name, indices in (("read", read_indices), ("write", write_indices)):
            if type(indices) is not tuple or not indices:
                raise ValueError(f"{name} indices must be nonempty and unique")
            if any(type(index) is not int or index < 0 or index >= width for index in indices):
                raise ValueError(f"{name} index out of range")
            if len(set(indices)) != len(indices):
                raise ValueError(f"{name} indices must be unique")
        self.width = width
        self.register_buffer("read_indices", torch.tensor(read_indices, dtype=torch.int64))
        self.register_buffer("write_indices", torch.tensor(write_indices, dtype=torch.int64))
        self.register_load_state_dict_pre_hook(self._check_layout)
        self.body = nn.Sequential(
            nn.Linear(len(read_indices), hidden), nn.SiLU(), nn.Linear(hidden, len(write_indices))
        )

    @staticmethod
    def _check_layout(
        module: nn.Module, weights: dict[str, Tensor], prefix: str, *_: object
    ) -> None:
        # Equal shapes do not imply equal read and write permissions.
        for name in ("read_indices", "write_indices"):
            key = prefix + name
            if key in weights:
                saved = weights[key]
                current = getattr(module, name)
                if (
                    not isinstance(saved, Tensor)
                    or saved.dtype != torch.int64
                    or not torch.equal(saved.to(current.device), current)
                ):
                    raise RuntimeError(f"checkpoint changes the declared {key}")

    def forward(self, value: Tensor) -> Tensor:
        if not isinstance(value, Tensor) or value.ndim != 2:
            raise ValueError("capsule input must be [batch, width]")
        require_tensor(
            value,
            (value.shape[0], self.width),
            like=next(self.body.parameters()),
            name="capsule input",
        )
        replacement = self.body(value.index_select(1, self.read_indices))
        # Replacement avoids the cancellation error of z+(new-z) on written coordinates.
        result = value.scatter(
            1, self.write_indices.unsqueeze(0).expand(value.shape[0], -1), replacement
        )
        require_tensor(result, tuple(value.shape), like=value, name="capsule result")
        return result
