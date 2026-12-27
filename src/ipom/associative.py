"""Differentiable fast associations with explicit read-before-write semantics."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .core.scans import require_tensor


def _rates(alpha: float, eta: float) -> None:
    if (
        type(alpha) is not float
        or type(eta) is not float
        or not math.isfinite(alpha)
        or not math.isfinite(eta)
        or not 0 <= alpha <= 1
        or not 0 <= eta <= 1 - alpha
    ):
        raise ValueError("association rates require 0 <= alpha <= 1 and 0 <= eta <= 1-alpha")


@dataclass(frozen=True)
class AssociativeConfig:
    input_width: int = 16
    key_width: int = 8
    value_width: int = 16
    alpha: float = 0.01
    eta: float = 0.5
    max_writes: int = 256

    def __post_init__(self) -> None:
        for name in ("input_width", "key_width", "value_width"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 64:
                raise ValueError("association widths must be integers in [1,64]")
        if type(self.max_writes) is not int or not 1 <= self.max_writes <= 4096:
            raise ValueError("association max_writes must be an integer in [1,4096]")
        _rates(self.alpha, self.eta)


@dataclass(frozen=True)
class AssociativeState:
    matrix: Tensor
    steps: int = 0


@dataclass(frozen=True)
class AssociativeTransition:
    read: Tensor
    state: AssociativeState
    key: Tensor
    value: Tensor


def delta_update(matrix: Tensor, key: Tensor, value: Tensor, *, alpha: float, eta: float) -> Tensor:
    """Exact formula; no detached gradients, in-place edits or hidden clipping.

    With ||key|| <= 1 and eta <= 1-alpha the homogeneous operator
    (1-alpha) I - eta key key.T has spectrum in [0, 1-alpha]. This bounds
    state amplification, not associative collision error or learned recall.
    """
    _rates(alpha, eta)
    if (
        not isinstance(matrix, Tensor)
        or matrix.ndim != 3
        or matrix.dtype not in (torch.float32, torch.float64)
        or not 1 <= matrix.shape[0] <= 16
        or not all(1 <= size <= 64 for size in matrix.shape[1:])
    ):
        raise ValueError("association matrix must be bounded floating [batch,value,key]")
    batch, value_width, key_width = matrix.shape
    require_tensor(matrix, tuple(matrix.shape), like=matrix, name="association matrix")
    require_tensor(key, (batch, key_width), like=matrix, name="association key")
    require_tensor(value, (batch, value_width), like=matrix, name="association value")
    tolerance = 16 * torch.finfo(matrix.dtype).eps
    if bool((key.square().sum(-1) > 1 + tolerance).any()) or bool((value.abs() > 1).any()):
        raise ValueError("association key/value exceeds declared normalization bounds")
    prediction = torch.bmm(matrix, key.unsqueeze(-1)).squeeze(-1)
    result = (1 - alpha) * matrix + eta * (value - prediction).unsqueeze(-1) * key.unsqueeze(-2)
    require_tensor(result, tuple(matrix.shape), like=matrix, name="updated association matrix")
    return result


class NativeAssociativeMemory(nn.Module):
    """A small actual key/value/query/readout path with explicit finite lifetime.

    The defaults use 16 input and value coordinates, an 8-dimensional key,
    800 trainable parameters and 128 state scalars per batch lane.
    """

    def __init__(
        self,
        config: AssociativeConfig | None = None,
        *,
        seed: int = 101,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if config is None:
            config = AssociativeConfig()
        if type(config) is not AssociativeConfig:
            raise ValueError("expected AssociativeConfig")
        if (
            type(seed) is not int
            or not 0 <= seed < 2**63
            or dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("invalid associative constructor")
        self.config = config
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.key_encoder = nn.Linear(config.input_width, config.key_width)
            self.value_encoder = nn.Linear(config.input_width, config.value_width)
            self.query_encoder = nn.Linear(config.input_width, config.key_width)
            # An empty A must yield zero: a readout bias would violate that.
            self.readout = nn.Linear(config.value_width, config.input_width, bias=False)
            self.to(dtype=dtype)

    @property
    def dtype(self) -> torch.dtype:
        return self.key_encoder.weight.dtype

    def initial_state(self, batch: int = 1) -> AssociativeState:
        if type(batch) is not int or not 1 <= batch <= 16:
            raise ValueError("association batch must be an integer in [1,16]")
        return AssociativeState(
            self.key_encoder.weight.new_zeros(
                (batch, self.config.value_width, self.config.key_width)
            )
        )

    def validate_state(self, state: AssociativeState, batch: int) -> None:
        if (
            type(state) is not AssociativeState
            or type(state.steps) is not int
            or not 0 <= state.steps <= self.config.max_writes
            or type(batch) is not int
            or not 1 <= batch <= 16
        ):
            raise ValueError("invalid association state/lifetime")
        require_tensor(
            state.matrix,
            (batch, self.config.value_width, self.config.key_width),
            like=self.key_encoder.weight,
            name="association matrix",
        )
        # From zero state, ||A_n||_F <= n eta sqrt(value_width). A loose
        # scale invariant avoids changing the specified update by clipping it.
        bound = state.steps * self.config.eta * math.sqrt(self.config.value_width)
        tolerance = 64 * torch.finfo(self.dtype).eps * max(1, bound)
        if bool((torch.linalg.vector_norm(state.matrix, dim=(-2, -1)) > bound + tolerance).any()):
            raise ValueError("association state exceeds reachable finite scale envelope")

    def _features(self, value: Tensor, name: str) -> None:
        if not isinstance(value, Tensor) or value.ndim != 2 or not 1 <= value.shape[0] <= 16:
            raise ValueError("association features require bounded [batch,input] layout")
        require_tensor(
            value,
            (value.shape[0], self.config.input_width),
            like=self.key_encoder.weight,
            name=name,
        )

    @staticmethod
    def _normalize(encoded: Tensor) -> Tensor:
        # tanh first also bounds the squaring operation for extreme inputs.
        require_tensor(
            encoded, tuple(encoded.shape), like=encoded, name="association encoded key/query"
        )
        bounded = torch.tanh(encoded)
        return bounded / torch.sqrt(1 + bounded.square().sum(-1, keepdim=True))

    def encode_key(self, features: Tensor) -> Tensor:
        self._features(features, "association key features")
        return self._normalize(self.key_encoder(features))

    def encode_query(self, features: Tensor) -> Tensor:
        self._features(features, "association query features")
        return self._normalize(self.query_encoder(features))

    def encode_value(self, features: Tensor) -> Tensor:
        self._features(features, "association value features")
        encoded = self.value_encoder(features)
        require_tensor(
            encoded, tuple(encoded.shape), like=features, name="association encoded value"
        )
        return torch.tanh(encoded)

    def read(self, features: Tensor, state: AssociativeState) -> Tensor:
        self._features(features, "association read features")
        self.validate_state(state, features.shape[0])
        query = self.encode_query(features)
        retrieved = torch.bmm(state.matrix, query.unsqueeze(-1)).squeeze(-1)
        result = self.readout(retrieved)
        require_tensor(result, tuple(features.shape), like=features, name="association readout")
        return result

    def _write_encoded(
        self, key: Tensor, value: Tensor, state: AssociativeState
    ) -> AssociativeState:
        if state.steps == self.config.max_writes:
            raise ValueError("association lifetime exhausted; start a new state explicitly")
        matrix = delta_update(
            state.matrix, key, value, alpha=self.config.alpha, eta=self.config.eta
        )
        result = AssociativeState(matrix, state.steps + 1)
        self.validate_state(result, key.shape[0])
        return result

    def write(
        self, features: Tensor, value_features: Tensor, state: AssociativeState
    ) -> AssociativeState:
        self._features(features, "association write features")
        self.validate_state(state, features.shape[0])
        key, value = self.encode_key(features), self.encode_value(value_features)
        require_tensor(
            value, (features.shape[0], self.config.value_width), like=key, name="association value"
        )
        return self._write_encoded(key, value, state)

    def forward(
        self, features: Tensor, value_features: Tensor, state: AssociativeState
    ) -> AssociativeTransition:
        # The emitted read is computed only from old A. The current value is
        # available to subsequent calls after the proposed write is committed.
        previous = self.read(features, state)
        key, value = self.encode_key(features), self.encode_value(value_features)
        require_tensor(
            value, (features.shape[0], self.config.value_width), like=key, name="association value"
        )
        return AssociativeTransition(previous, self._write_encoded(key, value, state), key, value)
