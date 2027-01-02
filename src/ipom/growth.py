"""Function-preserving width changes for the residual-affine kernel and its ports."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .binding import CommonReason
from .stream import Kernel, _positive


@dataclass(frozen=True)
class Replication:
    """An explicit embedding from a narrow state into the wider coordinates.

    Construct a candidate on detached copies. Optimizer state, evidence, revision
    numbers and ownership remain with the caller. Use the same map for each H.
    """

    width: int
    factor: int
    noise: float = 0.0
    seed: int = 0
    profile: str = "residual-affine-v1"

    def __post_init__(self) -> None:
        _positive(width=self.width, factor=self.factor)
        if self.factor < 2 or self.profile != Kernel.profile:
            raise ValueError("unsupported replication or profile")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63 - 1:
            raise ValueError("invalid replication seed")
        if type(self.noise) not in (int, float) or not math.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be finite and nonnegative")

    @property
    def expanded(self) -> int:
        return self.width * self.factor

    @staticmethod
    def _check(x: Tensor, width: int) -> None:
        if (
            not isinstance(x, Tensor)
            or x.layout != torch.strided
            or x.dtype not in (torch.float32, torch.float64)
            or not x.numel()
            or x.ndim < 1
            or x.shape[-1] != width
            or not bool(torch.isfinite(x).all())
        ):
            raise ValueError("incompatible dense state")

    def lift(self, x: Tensor) -> Tensor:
        """Replicate a value or a carry, retaining the source gradient path."""
        self._check(x, self.width)
        return torch.cat([x] * self.factor, dim=-1)

    def contract(self, x: Tensor) -> Tensor:
        """Project onto old coordinates. Information outside the image is lost."""
        self._check(x, self.expanded)
        return x.unflatten(-1, (self.factor, self.width)).mean(-2)

    def _move(
        self, source: nn.ParameterDict, target: nn.ParameterDict,
        groups: dict[str, tuple[int, int, int, int]], seed: int,
    ) -> None:
        rng = torch.Generator(device="cpu").manual_seed(seed)
        if set(source) != set(target) or set(source) != set(groups) | {n + "_b" for n in groups}:
            raise ValueError("incompatible matrix layout")
        with torch.no_grad():
            for name, (inputs, outputs, r, s) in groups.items():
                w, b = source[name], source[name + "_b"]
                dest, bias = target[name], target[name + "_b"]
                if (
                    w.shape != (dest.size(0) // r, dest.size(1) // s)
                    or b.shape != (w.size(1),)
                    or any(p.dtype != dest.dtype or p.device != dest.device for p in (w, b))
                ):
                    raise ValueError("unexpected source shape, precision or device")
                n, m = w.size(0) // inputs, w.size(1) // outputs
                shape = (inputs, r, n, outputs, s, m)
                shared = w.reshape(inputs, 1, n, outputs, 1, m).expand(shape) / r
                if r > 1 and self.noise:
                    # Keep every input-row sum per output copy. Centering on the
                    # output axis instead would change the very first prediction.
                    z = torch.randn(shape, dtype=w.dtype, device="cpu", generator=rng).to(w.device)
                    scale = self.noise * math.sqrt(2 / sum(dest.shape))
                    shared = shared + (z - z.mean(1, keepdim=True)) * scale
                dest.copy_(shared.reshape_as(dest))
                bias.copy_(b.reshape(outputs, 1, m).expand(outputs, s, m).reshape_as(bias))
                if not (torch.isfinite(dest).all() and torch.isfinite(bias).all()):
                    raise ValueError("non-finite widened parameter")
                dest.requires_grad_(w.requires_grad)
                bias.requires_grad_(b.requires_grad)

    def kernel(self, old: Kernel) -> Kernel:
        """Widen the stream, hidden layer and state ranks by the same factor."""
        if type(old) is not Kernel or old.width != self.width or old.profile != self.profile:
            raise ValueError("incompatible stream profile")
        r = self.factor
        sample = old.weights["expand"]
        model = Kernel(
            self.expanded, hidden=old.hidden * r, rank=old.rank * r, dtype=sample.dtype
        ).to(sample.device)
        self._move(old.weights, model.weights, {
            "expand": (1, 2, r, r),
            "project": (1, 1, r, r),
            "flow": (1, 2, r, r),
            "decay": (1, 1, r, r),
            "write": (1, 1, r, r),
        }, self.seed)
        model.train(old.training)
        return model

    def bridge(self, old: CommonReason) -> CommonReason:
        """Keep public observation, request and readout coordinates unchanged."""
        if type(old) is not CommonReason or old.width != self.width:
            raise ValueError("incompatible bridge")
        r = self.factor
        sample = old.weights["observe"]
        model = CommonReason(
            self.expanded, old.observed, old.requested, old.outputs, dtype=sample.dtype
        ).to(sample.device)
        self._move(old.weights, model.weights, {
            "observe": (1, 1, 1, r),
            "request": (1, 1, 1, r),
            "common": (1, 1, r, r),
            "reason": (2, 1, r, r),
            "features": (1, 1, r, 1),
        }, self.seed + 1)
        model.train(old.training)
        return model
