"""The observation and the requested operation meet in a shared causal transition."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .accelerator import NativeScan
from .stack import RegionalStack
from .stream import Kernel, _create, _install, _linear, _positive, _typed


class Binding(NamedTuple):
    value: Tensor
    common: Tensor
    response: Tensor
    reason: Tensor
    state: Tensor

    def detail(self) -> Tensor:
        """Expose the pre-projection representations for a separately charged reader."""
        return torch.cat((self.common, self.response, self.reason), dim=-1)


class CommonReason(nn.Module):
    """Private input and output bridges over an explicitly supplied shared kernel.

    Each lane contains one observation and one request. Common writes context
    before the request arrives. Reason reads both that context and the result of
    applying the request through the same kernel. Each branch returns its own H.
    """

    def __init__(
        self,
        width: int,
        observed: int,
        requested: int,
        outputs: int,
        *,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _positive(width=width, observed=observed, requested=requested, outputs=outputs)
        self.width = width
        self.observed = observed
        self.requested = requested
        self.outputs = outputs
        self.weights = _create(
            {
                "observe": (observed, width),
                "request": (requested, width),
                "common": (width, width),
                "reason": (2 * width, width),
                "features": (width, outputs),
            },
            seed,
            dtype,
        )

    def install(self, weights: Mapping[str, Tensor]) -> None:
        """Validate all ten bridge tensors before replacing any of them."""
        _install(self.weights, weights)

    def forward(
        self,
        kernel: Kernel | RegionalStack,
        observation: Tensor,
        request: Tensor,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> Binding:
        """Evaluate matched leading dimensions, preserving every independent lane."""
        if (
            not isinstance(observation, Tensor)
            or not isinstance(request, Tensor)
            or observation.ndim < 2
            or not observation.numel()
            or observation.shape[-1] != self.observed
            or request.shape != (*observation.shape[:-1], self.requested)
            or not isinstance(kernel, (Kernel, RegionalStack))
            or kernel.width != self.width
            or request.dtype != observation.dtype
            or request.device != observation.device
            or self.weights["observe"].device != observation.device
        ):
            raise ValueError("incompatible observation, request or kernel")
        batch = observation.shape[:-1]
        if state is not None:
            if not isinstance(state, Tensor) or state.shape != (*batch, kernel.carry_width):
                raise ValueError("carry shape must match the lanes")
            state = state.reshape(-1, kernel.carry_width)
        w = _typed(self.weights, observation.dtype)
        x = _linear(w, "observe", observation.reshape(-1, self.observed))
        u = _linear(w, "request", request.reshape(-1, self.requested))
        first, h = kernel(x[:, None], state=state, scan=scan)
        common = first[:, 0]
        message = u + _linear(w, "common", common)
        second, h = kernel(message[:, None], state=h, scan=scan)
        response = second[:, 0]
        reason = _linear(w, "reason", torch.cat((response, common), dim=1)).tanh()
        value = _linear(w, "features", reason)
        shape = (*batch, self.width)
        return Binding(
            value.reshape(*batch, self.outputs),
            common.reshape(shape),
            response.reshape(shape),
            reason.reshape(shape),
            h.reshape(*batch, kernel.carry_width),
        )

    def alternatives(
        self,
        kernel: Kernel | RegionalStack,
        observation: Tensor,
        requests: Tensor,
        state: Tensor | None = None,
        *,
        scan: str | NativeScan = "serial",
    ) -> Binding:
        """Read each context once, then run a distinct second step per request.

        An observation [..., O] has one prior state [..., W] and one or more
        requests [..., A, R]. Each returned value has its own alternative axis A.
        No selected state, cache entry or workspace write is made here.
        """
        if (
            not isinstance(observation, Tensor)
            or not isinstance(requests, Tensor)
            or observation.layout != torch.strided
            or requests.layout != torch.strided
            or observation.ndim < 2
            or observation.shape[-1] != self.observed
            or requests.ndim != observation.ndim + 1
            or requests.shape[:-2] != observation.shape[:-1]
            or requests.shape[-1] != self.requested
            or not requests.numel()
            or not isinstance(kernel, (Kernel, RegionalStack))
            or kernel.width != self.width
            or requests.dtype != observation.dtype
            or requests.device != observation.device
            or self.weights["observe"].device != observation.device
        ):
            raise ValueError("incompatible context or alternative requests")
        batch = observation.shape[:-1]
        if state is not None:
            if (
                not isinstance(state, Tensor)
                or state.layout != torch.strided
                or state.shape != (*batch, kernel.carry_width)
            ):
                raise ValueError("one prior carry is required per context")
            state = state.reshape(-1, kernel.carry_width)
        w = _typed(self.weights, observation.dtype)
        x = _linear(w, "observe", observation.reshape(-1, self.observed))
        first, h = kernel(x[:, None], state=state, scan=scan)
        common = first[:, 0]
        count = requests.shape[-2]
        u = _linear(w, "request", requests.reshape(len(common), count, self.requested))
        message = u + _linear(w, "common", common)[:, None, :]
        second, next_h = kernel(
            message.reshape(-1, 1, self.width),
            state=h.repeat_interleave(count, dim=0),
            scan=scan,
        )
        response = second[:, 0]
        shared = common.repeat_interleave(count, dim=0)
        reason = _linear(w, "reason", torch.cat((response, shared), dim=-1)).tanh()
        value = _linear(w, "features", reason)
        shape = (*batch, count, self.width)
        return Binding(
            value.reshape(*batch, count, self.outputs),
            shared.reshape(shape),
            response.reshape(shape),
            reason.reshape(shape),
            next_h.reshape(*batch, count, kernel.carry_width),
        )
