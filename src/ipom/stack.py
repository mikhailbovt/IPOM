"""A shared causal stack with one private carry per layer and lane."""

import math

import torch
from torch import Tensor, nn

from .accelerator import NativeScan
from .stream import Kernel, StreamOutput, _positive


class KernelStack(nn.Module):
    """Sequential residual-affine kernels of equal width.

    Layers own independent parameters. The caller supplies and receives
    [depth, batch, width] state. Inputs are [batch, time, width]. The optional
    initial scale is applied once at construction and never at load time.
    """

    profile = "stacked-residual-affine-v1"

    def __init__(
        self,
        width: int,
        depth: int,
        *,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
        initial_scale: float = 1.0,
    ) -> None:
        super().__init__()
        _positive(width=width, depth=depth)
        if type(seed) is not int or not 0 <= seed <= 2**63 - depth:
            raise ValueError("seed range cannot identify every layer")
        if type(initial_scale) is not float or not math.isfinite(initial_scale) or not 0 < initial_scale <= 1:
            raise ValueError("initial scale must be a positive float at most one")
        self.width, self.depth = width, depth
        self.layers = nn.ModuleList(
            Kernel(width, seed=seed + level, dtype=dtype) for level in range(depth)
        )
        if initial_scale != 1.0:
            with torch.no_grad():
                for parameter in self.parameters():
                    parameter.mul_(initial_scale)

    @staticmethod
    def parameter_count(width: int, depth: int) -> int:
        """Physical scalar count including all ten weights and biases per layer."""
        _positive(width=width, depth=depth)
        return 7 * width * (width + 1) * depth

    def forward(
        self,
        x: Tensor,
        valid: Tensor | None = None,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> StreamOutput:
        if (
            not isinstance(x, Tensor)
            or x.ndim != 3
            or not x.numel()
            or x.shape[-1] != self.width
            or x.layout != torch.strided
        ):
            raise ValueError("expected a nonempty batch of streams")
        if state is not None and (
            not isinstance(state, Tensor)
            or state.shape != (self.depth, len(x), self.width)
            or state.dtype != x.dtype
            or state.device != x.device
            or state.layout != torch.strided
        ):
            raise ValueError("expected one state per layer and batch item")
        tail = []
        for index, layer in enumerate(self.layers):
            h = None if state is None else state[index]
            x, next_state = layer(x, valid, h, scan=scan)
            tail.append(next_state)
        return StreamOutput(x, torch.stack(tail))

    def step(
        self,
        x: Tensor,
        valid: Tensor | None = None,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> StreamOutput:
        """Accept one [batch, width] step, with an optional [batch] activity mask."""
        if not isinstance(x, Tensor) or x.ndim != 2:
            raise ValueError("expected one time step")
        if valid is not None and (not isinstance(valid, Tensor) or valid.shape != (len(x),)):
            raise ValueError("expected one activity flag per lane")
        out, h = self(x.unsqueeze(1), None if valid is None else valid.unsqueeze(1), state, scan=scan)
        return StreamOutput(out[:, 0], h)

    def regional(self) -> "RegionalStack":
        """Bind all layers to one regional interface without copying parameters."""
        return RegionalStack(self)


class RegionalStack(nn.Module):
    """An ordered stack with one flat carry per lane for deployment and bridges.

    Each contiguous slice of width W belongs to one layer. The raw KernelStack
    uses [layers, batch, width]. Here the shape is [batch, layers * width].
    """

    profile = "regional-stack-v1"

    def __init__(self, stack: KernelStack) -> None:
        super().__init__()
        if type(stack) is not KernelStack or not stack.layers:
            raise ValueError("expected a kernel stack")
        self.stack = stack
        self._validate()

    def _validate(self) -> None:
        stack = self.stack
        _positive(width=stack.width, depth=stack.depth)
        if len(stack.layers) != stack.depth:
            raise ValueError("missing kernel layer")
        first = next(stack.parameters(), None)
        if first is None or first.dtype not in (torch.float32, torch.float64):
            raise ValueError("a floating-point stack is required")
        for layer in stack.layers:
            if (
                type(layer) is not Kernel or layer.width != self.width
                or layer.hidden != self.width or layer.rank != self.width
                or any(p.dtype != first.dtype or p.device != first.device for p in layer.parameters())
            ):
                raise ValueError("expected the full-rank stack layout")
        if len({p.untyped_storage().data_ptr() for p in stack.parameters()}) != stack.depth * 10:
            raise ValueError("each level must have distinct parameters")

    @property
    def width(self) -> int:
        return self.stack.width

    @property
    def depth(self) -> int:
        return self.stack.depth

    @property
    def carry_width(self) -> int:
        return self.width * self.depth

    def _payload(self) -> dict:
        self._validate()
        return {
            "depth": self.depth, "width": self.width,
            "layers": [dict(layer.weights.items()) for layer in self.stack.layers],
        }

    @classmethod
    def from_tensors(cls, data: dict) -> "RegionalStack":
        """Restore a full-rank stack. Each layer has exactly ten typed tensors."""
        if type(data) is not dict or set(data) != {"layers", "width", "depth"}:
            raise ValueError("expected a regional stack payload")
        w, depth, layers = data["width"], data["depth"], data["layers"]
        _positive(width=w, depth=depth)
        if type(layers) is not list or len(layers) != depth:
            raise ValueError("incomplete regional stack")
        return cls._from_layers(w, [Kernel.from_tensors(row) for row in layers])

    @classmethod
    def _from_layers(cls, width: int, layers: list[Kernel]) -> "RegionalStack":
        stack = KernelStack.__new__(KernelStack)
        nn.Module.__init__(stack)
        stack.depth, stack.width = len(layers), width
        stack.layers = nn.ModuleList(layers)
        return cls(stack)

    def unpack(self, state: Tensor) -> Tensor:
        """Return the raw layer-major layout for the given regional state."""
        if (
            not isinstance(state, Tensor) or state.layout != torch.strided or state.ndim != 2
            or state.size(1) != self.carry_width or not state.numel()
        ):
            raise ValueError("expected one complete regional carry per lane")
        return state.reshape(-1, self.depth, self.width).transpose(0, 1)

    def pack(self, state: Tensor) -> Tensor:
        """Put all layers of a lane together in depth order."""
        if (
            not isinstance(state, Tensor) or state.layout != torch.strided or state.ndim != 3
            or state.size(0) != self.depth or state.size(2) != self.width or not state.numel()
        ):
            raise ValueError("expected a complete layer-major carry")
        return state.transpose(0, 1).reshape(-1, self.carry_width)

    def forward(
        self, x: Tensor, valid: Tensor | None = None, state: Tensor | None = None, *,
        scan: str | NativeScan = "serial",
    ) -> StreamOutput:
        previous = self.unpack(state) if state is not None else None
        values, end = self.stack(x, valid, previous, scan=scan)
        return StreamOutput(values, self.pack(end))
