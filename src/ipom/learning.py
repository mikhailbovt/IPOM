"""Differentiable regional adaptation on a shared kernel."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .binding import Binding, CommonReason
from .stream import Kernel, _positive


def _finite(x: Tensor) -> bool:
    return (
        isinstance(x, Tensor)
        and x.layout == torch.strided
        and x.dtype in (torch.float32, torch.float64)
        and bool(torch.isfinite(x).all())
    )


@dataclass(frozen=True, eq=False)
class Estimate:
    """A local linear readout learned from paired observations."""

    weights: Tensor
    count: int
    penalty: float

    def __post_init__(self) -> None:
        _positive(count=self.count)
        if not _finite(self.weights) or self.weights.ndim != 2 or not self.weights.numel():
            raise ValueError("invalid estimate")
        if type(self.penalty) is not float or not math.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("expected a positive finite ridge coefficient")

    def detached(self) -> "Estimate":
        """Freeze a copy without retaining the demonstration graph."""
        return Estimate(self.weights.detach().clone(), self.count, self.penalty)


def ridge(
    design: Tensor, target: Tensor, *, penalty: float, method: str = "normal"
) -> Estimate:
    """Minimize sum of squared errors plus penalty times squared weights."""
    if (
        not _finite(design)
        or not _finite(target)
        or design.ndim != 2
        or target.ndim != 2
        or not design.numel()
        or not target.numel()
        or len(design) != len(target)
        or design.dtype != target.dtype
        or design.device != target.device
        or type(penalty) is not float
        or not math.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("incompatible training observations or penalty")
    eye = torch.eye(design.size(1), device=design.device, dtype=design.dtype)
    if method == "normal":
        gram = design.T @ design + penalty * eye
        weights = torch.linalg.solve(gram, design.T @ target)
    elif method == "qr":
        # The augmented system does not square the condition number.
        scaled = math.sqrt(penalty) * eye
        if not bool(torch.isfinite(scaled).all()) or not bool(scaled[0, 0] > 0):
            raise ValueError("penalty is outside the representable range")
        augmented = torch.cat((design, scaled), dim=0)
        q, r = torch.linalg.qr(augmented, mode="reduced")
        rhs = q[:len(target)].T @ target
        weights = torch.linalg.solve_triangular(r, rhs, upper=True)
    else:
        raise ValueError("expected normal or qr")
    return Estimate(weights, len(design), penalty)


class LocalMap(nn.Module):
    """Learn a local action from examples, with a caller-owned shared kernel.

    The reference profile uses an explicit constant coordinate in the observation
    bridge. A row describes one independent visit. There is no hidden continuation
    from one training example to the next.
    """

    def __init__(
        self,
        width: int,
        observed: int,
        requested: int,
        *,
        seed: int = 0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        _positive(width=width, observed=observed, requested=requested)
        self.bridge = CommonReason(width, observed + 1, requested, width, seed=seed, dtype=dtype)
        self.width = width
        self.observed = observed
        self.requested = requested

    def bind(self, kernel: Kernel, observation: Tensor, request: Tensor) -> Binding:
        if (
            not _finite(observation)
            or not _finite(request)
            or observation.ndim != 2
            or observation.size(1) != self.observed
            or request.shape != (len(observation), self.requested)
        ):
            raise ValueError("invalid observations or requests")
        rows = torch.cat((observation, torch.ones_like(observation[:, :1])), 1)
        return self.bridge(kernel, rows, request)

    @staticmethod
    def design(binding: Binding) -> Tensor:
        return torch.cat(
            (binding.common, binding.response, binding.value, torch.ones_like(binding.value[:, :1])),
            1,
        )

    def fit(
        self,
        kernel: Kernel,
        observation: Tensor,
        request: Tensor,
        outcomes: Tensor,
        *,
        penalty: float,
        method: str = "normal",
    ) -> Estimate:
        features = self.design(self.bind(kernel, observation, request))
        return ridge(features, outcomes, penalty=penalty, method=method)

    def forward(self, kernel: Kernel, observation: Tensor, request: Tensor, estimate: Estimate) -> Tensor:
        if (
            not isinstance(estimate, Estimate)
            or estimate.weights.shape[0] != 3 * self.width + 1
            or estimate.weights.dtype != observation.dtype
            or estimate.weights.device != observation.device
        ):
            raise ValueError("incompatible action estimate")
        return self.design(self.bind(kernel, observation, request)) @ estimate.weights
