"""A shared, causal operator with private recurrent state and explicit carry masks."""

from collections.abc import Mapping
from contextlib import AbstractContextManager
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._precision import promotion, working
from .accelerator import NativeScan
from .core.scans import affine_scan_associative, affine_scan_serial, affine_scan_unbound


class StreamOutput(NamedTuple):
    values: Tensor
    state: Tensor


def _positive(**dimensions: int) -> None:
    for name, value in dimensions.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def _floating(dtype: torch.dtype) -> None:
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("expected float32 or float64")


def _linear(weights: Mapping[str, Tensor], name: str, x: Tensor) -> Tensor:
    return x @ weights[name] + weights[name + "_b"]


def _norm(x: Tensor) -> Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def _create(
    layers: Mapping[str, tuple[int, int]], seed: int, dtype: torch.dtype
) -> nn.ParameterDict:
    _floating(dtype)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    result = nn.ParameterDict()
    for name, (n, m) in layers.items():
        w = torch.randn((n, m), generator=rng, dtype=dtype) * (2 / (n + m)) ** 0.5
        result[name] = nn.Parameter(w)
        result[name + "_b"] = nn.Parameter(torch.zeros(m, dtype=dtype))
    return result


def _install(dest: nn.ParameterDict, source: Mapping[str, Tensor]) -> None:
    if set(source) != set(dest):
        raise ValueError("incorrect tensor names")
    for name, param in dest.items():
        value = source[name]
        if (
            type(value) not in (Tensor, nn.Parameter)
            or value.layout != torch.strided
            or value.shape != param.shape
            or value.dtype != param.dtype
            or value.device != param.device
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"invalid tensor for {name}")
    with torch.no_grad():
        for name, param in dest.items():
            param.copy_(source[name])


def _typed(params: nn.ParameterDict, dtype: torch.dtype) -> dict[str, Tensor]:
    _floating(dtype)
    return {name: p.to(dtype=dtype) for name, p in params.items()}


class Kernel(nn.Module):
    """Diagonal affine stream with gated residual input and RMS normalization.

    The same instance can serve many regions. The caller supplies each region's
    carry explicitly. Input rows have shape [batch, time, width]. A false bit
    freezes the carry at that step. Readout at a frozen step still includes the
    local residual, so omit such positions from any token loss.
    """

    profile = "residual-affine-v1"

    def __init__(
        self,
        width: int,
        *,
        hidden: int | None = None,
        rank: int | None = None,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        hidden = width if hidden is None else hidden
        rank = width if rank is None else rank
        _positive(width=width, hidden=hidden, rank=rank)
        if rank > width:
            raise ValueError("rank exceeds width")
        self.width, self.hidden, self.rank = width, hidden, rank
        self.weights = _create(
            {
                "expand": (width, 2 * hidden),
                "project": (hidden, width),
                "flow": (width, 2 * rank),
                "decay": (rank, width),
                "write": (rank, width),
            },
            seed,
            dtype,
        )

    @property
    def carry_width(self) -> int:
        """Number of state coordinates for one independent lane."""
        return self.width

    @classmethod
    def from_tensors(cls, weights: Mapping[str, Tensor]) -> "Kernel":
        """Copy an exact ten-tensor profile. Reject partial or mixed snapshots."""
        if not isinstance(weights, Mapping):
            raise ValueError("expected a named tensor mapping")
        for name in ("expand", "flow"):
            w = weights.get(name)
            if not isinstance(w, Tensor) or w.ndim != 2 or w.shape[1] % 2:
                raise ValueError(f"invalid {name} matrix")
        x = weights["expand"]
        flow = weights["flow"]
        if flow.shape[0] != x.shape[0]:
            raise ValueError("expand and flow disagree on input width")
        width, hidden, rank = x.shape[0], x.shape[1] // 2, flow.shape[1] // 2
        _positive(width=width, hidden=hidden, rank=rank)
        # Validate the entire layout before allocating a model based on supplied dimensions.
        expected = {
            "expand": (width, 2 * hidden), "project": (hidden, width),
            "flow": (width, 2 * rank), "decay": (rank, width), "write": (rank, width),
        }
        expected.update({k + "_b": (m,) for k, (_, m) in expected.items()})
        if set(weights) != set(expected) or any(
            type(t) not in (Tensor, nn.Parameter) or t.layout != torch.strided
            or t.shape != expected[name] or t.dtype != x.dtype or t.device != x.device
            for name, t in weights.items()
        ):
            raise ValueError("incompatible kernel tensors")
        model = cls(width, hidden=hidden, rank=rank, dtype=x.dtype).to(device=x.device)
        _install(model.weights, weights)
        return model

    def promote(self) -> AbstractContextManager[None]:
        """Reuse double precision coefficients for one frozen float32 inference.

        Enter under no_grad after calling eval().requires_grad_(False). Keep
        the module unchanged. Return or commit results only after a clean exit.
        """
        return promotion(self, self.weights)

    def forward(
        self,
        x: Tensor,
        valid: Tensor | None = None,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> StreamOutput:
        """Compute the entire causal stream and return the carry for the next call."""
        values, trace = self.trace(x, valid, state, scan=scan)
        # A final slice can be contiguous yet still own a whole long sequence
        # through its storage, especially for batch size one. Keep autograd intact.
        carry = trace[:, -1]
        if trace.shape[1] > 1:
            carry = carry.clone(memory_format=torch.contiguous_format)
        return StreamOutput(values, carry)

    def trace(
        self,
        x: Tensor,
        valid: Tensor | None = None,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> tuple[Tensor, Tensor]:
        """Return features and every carry, including at interior interruption points."""
        if not isinstance(x, Tensor) or x.ndim != 3 or x.shape[2] != self.width or not x.numel():
            raise ValueError("expected nonempty [batch, time, width]")
        if x.device != self.weights["flow"].device or x.layout != torch.strided:
            raise ValueError("input must be dense and on the kernel device")
        if state is None:
            state = x.new_zeros((len(x), self.width))
        elif (
            not isinstance(state, Tensor)
            or state.shape != (len(x), self.width)
            or state.dtype != x.dtype
            or state.device != x.device
            or state.layout != torch.strided
        ):
            raise ValueError("incompatible carry")
        if valid is not None and (
            not isinstance(valid, Tensor)
            or valid.dtype != torch.bool
            or valid.shape != x.shape[:2]
            or valid.device != x.device
        ):
            raise ValueError("expected a boolean [batch, time] mask on the stream device")
        w = working(self, x.dtype)
        if w is None:
            w = _typed(self.weights, x.dtype)
        gate, value = _linear(w, "expand", _norm(x)).chunk(2, -1)
        layer = x + _linear(w, "project", F.silu(gate) * value)
        left, right = _linear(w, "flow", layer).chunk(2, -1)
        decay = _linear(w, "decay", left).sigmoid()
        write = _linear(w, "write", right)
        if valid is not None:
            keep = valid.unsqueeze(-1)
            decay = torch.where(keep, decay, 1.0)
            write = torch.where(keep, write, 0.0)
        if scan == "serial":
            trajectory, _ = affine_scan_serial(decay, write, state)
        elif scan == "unbound":
            trajectory, _ = affine_scan_unbound(decay, write, state)
        elif isinstance(scan, NativeScan):
            trajectory, _ = scan(decay, write, state)
        elif scan == "associative":
            trajectory, _ = affine_scan_associative(decay, write, state)
        else:
            raise ValueError("unknown scan")
        return _norm(layer + trajectory), trajectory
