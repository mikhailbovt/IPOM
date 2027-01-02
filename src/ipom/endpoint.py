"""Two-stage participants sharing a kernel without sharing private carries."""

from collections.abc import Mapping
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .stack import RegionalStack
from .stream import Kernel, _create, _install, _linear, _positive, _typed


class SymbolStep(NamedTuple):
    logits: Tensor
    state: Tensor

    def select(self) -> Tensor:
        """The first maximum on ties. Only this integer crosses the channel."""
        if not bool(torch.isfinite(self.logits).all()):
            raise ValueError("non-finite symbol scores")
        return self.logits.argmax(-1)


def read_symbol(value: Tensor, count: int) -> Tensor:
    """Decode one canonical categorical symbol per row from a floating-point port."""
    if (
        type(count) is not int or not 1 <= count <= 65536
        or not isinstance(value, Tensor) or value.layout != torch.strided
        or value.dtype not in (torch.float32, torch.float64)
        or value.ndim != 2 or value.size(1) != 1 or not value.numel()
        or not bool(torch.isfinite(value).all()) or bool(value.signbit().any())
        or bool((value >= count).any()) or not torch.equal(value, value.trunc())
    ):
        raise ValueError("expected one in-range, nonnegative integer per row")
    return value[:, 0].long()


class Endpoint(nn.Module):
    """A participant that can ask a finite question and respond to one symbol.

    The host supplies the same kernel to each participant, keeps each carry
    private, checks the call order and transmits only selected symbols. A
    one-element opening alphabet gives a constant acknowledgment.
    """

    def __init__(
        self, width: int, observed: int, incoming: int, outputs: int, *,
        opening: int = 1, private: int = 0, seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        _positive(width=width, observed=observed, incoming=incoming, outputs=outputs, opening=opening)
        if (
            type(private) is not int or private < 0 or max(incoming, outputs, opening) > 65536
            or type(seed) is not int or not 0 <= seed < 2**63
        ):
            raise ValueError("invalid private width, seed or alphabet")
        self.width, self.observed, self.private = width, observed, private
        self.incoming, self.outputs, self.opening = incoming, outputs, opening
        layers = {"sense": (observed, width)}
        if opening > 1:
            layers["ask"] = (width, opening)
        if private:
            layers["hold"] = (private, width)
        layers.update(inbox=(incoming, width), mix=(width, width), answer=(width, outputs))
        self.weights = _create(layers, seed, dtype)

    def install(self, weights: Mapping[str, Tensor]) -> None:
        _install(self.weights, weights)

    def _check(self, kernel: Kernel | RegionalStack, x: Tensor, width: int | None) -> None:
        if (
            not isinstance(kernel, (Kernel, RegionalStack)) or kernel.width != self.width
            or not isinstance(x, Tensor) or x.layout != torch.strided or x.ndim != 2
            or x.size(1) != (kernel.carry_width if width is None else width) or not x.numel() or x.dtype not in (torch.float32, torch.float64)
            or x.device != self.weights["sense"].device or not bool(torch.isfinite(x).all())
        ):
            raise ValueError("incompatible kernel or endpoint input")

    def begin(self, kernel: Kernel | RegionalStack, x: Tensor, private: Tensor | None = None) -> SymbolStep:
        """Emit from the observation, then read any private context into this carry."""
        self._check(kernel, x, self.observed)
        if self.private:
            self._check(kernel, private, self.private)
            if len(x) != len(private) or private.dtype != x.dtype:
                raise ValueError("incompatible private context")
        elif private is not None:
            raise ValueError("no private context declared")
        weights = _typed(self.weights, x.dtype)
        y, state = kernel(_linear(weights, "sense", x).unsqueeze(1))
        logits = (
            _linear(weights, "ask", y[:, 0]) if self.opening > 1
            else x.new_zeros((len(x), 1))
        )
        if private is not None:
            _, state = kernel(_linear(weights, "hold", private).unsqueeze(1), state=state)
        if not bool(torch.isfinite(logits).all() and torch.isfinite(state).all()):
            raise ValueError("non-finite opening step")
        return SymbolStep(logits, state)

    def receive(self, kernel: Kernel | RegionalStack, state: Tensor, symbol: Tensor) -> SymbolStep:
        """Consume one integer per lane, using only this participant's private state."""
        self._check(kernel, state, None)
        if (
            not isinstance(symbol, Tensor) or symbol.dtype != torch.long
            or symbol.shape != (len(state),) or symbol.layout != torch.strided
            or symbol.device != state.device
            or bool(((symbol < 0) | (symbol >= self.incoming)).any())
        ):
            raise ValueError("one valid categorical input is required per row")
        w = _typed(self.weights, state.dtype)
        message = w["inbox"].index_select(0, symbol) + w["inbox_b"]
        y, after = kernel(message.unsqueeze(1), state=state)
        interaction = (state[:, -self.width:] * message + _linear(w, "mix", y[:, 0])).tanh()
        scores = _linear(w, "answer", interaction)
        if not bool(torch.isfinite(scores).all() and torch.isfinite(after).all()):
            raise ValueError("non-finite response step")
        return SymbolStep(scores, after)

    def alternatives(self, kernel: Kernel | RegionalStack, state: Tensor, *, limit: int) -> SymbolStep:
        """Enumerate the input alphabet for training, charging one transition per row."""
        self._check(kernel, state, None)
        rows = len(state) * self.incoming
        if type(limit) is not int or limit < rows:
            raise ValueError("incoming alternatives exceed the declared transition budget")
        codes = torch.arange(self.incoming, device=state.device).repeat(len(state))
        steps = self.receive(kernel, state.repeat_interleave(self.incoming, dim=0), codes)
        return SymbolStep(
            steps.logits.reshape(len(state), self.incoming, self.outputs),
            steps.state.reshape(len(state), self.incoming, kernel.carry_width),
        )
