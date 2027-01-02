"""A finite, calibrated observation law with explicit roots and no hidden clock."""

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

import torch
from torch import Tensor

from .codec import decode, encode
from .ports import _identifier


def _matrix(x: Tensor, rank: int = 2) -> None:
    if (
        type(x) is not Tensor or x.ndim != rank or not x.numel()
        or x.device.type != "cpu" or x.layout != torch.strided
        or x.dtype != torch.double or not bool(torch.isfinite(x).all())
    ):
        raise ValueError("expected a finite, nonempty dense CPU double tensor")


def _distribution(x: Tensor, rank: int, *, zeros: bool = False) -> None:
    _matrix(x, rank)
    if (
        not bool((x >= 0 if zeros else x > 0).all())
        or not bool(((x.sum(-1) - 1).abs() <= 1e-12).all())
    ):
        raise ValueError("invalid probability rows")


def _indices(values: Tensor, limit: int) -> None:
    if (
        type(values) is not Tensor or values.ndim != 1 or not values.numel()
        or values.device.type != "cpu" or values.layout != torch.strided
        or values.dtype != torch.long or not bool(((values >= 0) & (values < limit)).all())
    ):
        raise ValueError("expected a vector of valid indices")


@dataclass(frozen=True, eq=False)
class Reading:
    """One measurement of a batch in a fixed order, possibly cited more than once."""

    root: str
    channel: int
    symbols: Tensor
    observed: int
    received: int
    until: int | None = None

    def __post_init__(self) -> None:
        _identifier(self.root)
        if (
            type(self.channel) is not int or self.channel < 0
            or type(self.observed) is not int or type(self.received) is not int
            or not 0 <= self.observed <= self.received
            or (self.until is not None and (type(self.until) is not int or self.until <= self.observed))
        ):
            raise ValueError("invalid observation or time interval")
        _indices(self.symbols, 2**63 - 1)
        object.__setattr__(self, "symbols", self.symbols.clone())


class Belief(NamedTuple):
    probabilities: Tensor
    active: tuple[str, ...]
    expired: tuple[str, ...]
    withdrawn: tuple[str, ...]


class Inquiry(NamedTuple):
    """Decision before access to a new observation. Actions include any explicit abstention."""

    action: Tensor
    risk: Tensor
    after_price: Tensor
    request: Tensor


class SensorModel:
    """P(symbol | state, channel) for a complete, mutually exclusive set of states.

    Distinct roots must be conditionally independent given the state. The caller
    must establish root identity, authority, entity order and observation time.
    """

    def __init__(self, table: Tensor):
        _distribution(table, 3)
        if min(table.shape[1:]) < 2 or table.requires_grad:
            raise ValueError("need a frozen law over at least two states and symbols")
        self._table = table.clone()

    @classmethod
    def fit(
        cls, channels: Tensor, states: Tensor, symbols: Tensor, *,
        shape: tuple[int, int, int], smoothing: float = 0.5,
    ) -> "SensorModel":
        """Fit conditionals from independent calibration triples and positive pseudocounts."""
        if (
            type(shape) is not tuple or len(shape) != 3
            or any(type(v) is not int or v < 1 for v in shape)
            or min(shape[1:]) < 2 or shape[0] * shape[1] * shape[2] > 2**24
            or type(smoothing) is not float or not isfinite(smoothing) or smoothing <= 0
        ):
            raise ValueError("invalid calibration shape or smoothing")
        for column, size in zip((channels, states, symbols), shape, strict=True):
            _indices(column, size)
        if not channels.shape == states.shape == symbols.shape:
            raise ValueError("unaligned calibration data")
        index = (channels * shape[1] + states) * shape[2] + symbols
        counts = torch.bincount(index, minlength=shape[0] * shape[1] * shape[2]).view(shape)
        if bool((counts.sum(-1) == 0).any()):
            raise ValueError("calibration missing a channel and state pair")
        totals = counts.double() + smoothing
        return cls(totals / totals.sum(-1, keepdim=True))

    @property
    def table(self) -> Tensor:
        return self._table.clone()

    def condition(
        self, prior: Tensor, readings: Sequence[Reading], *,
        now: int, withdrawn: frozenset[str] = frozenset(),
    ) -> Belief:
        """Recompute from the original prior. Expiration is exclusive and duplicates cannot renew it."""
        _distribution(prior, 2)
        if (
            type(now) is not int or now < 0 or type(withdrawn) is not frozenset
            or not isinstance(readings, Sequence) or isinstance(readings, (str, bytes))
            or prior.shape[1] != self._table.shape[1]
        ):
            raise ValueError("incompatible evaluation context")
        roots: dict[str, Reading] = {}
        for item in readings:
            if (
                type(item) is not Reading or item.received > now
                or item.channel >= self._table.shape[0] or len(item.symbols) != len(prior)
            ):
                raise ValueError("inapplicable or unavailable measurement")
            _indices(item.symbols, self._table.shape[2])
            prior_item = roots.setdefault(item.root, item)
            if (
                prior_item.channel != item.channel or prior_item.observed != item.observed
                or prior_item.until != item.until or not torch.equal(prior_item.symbols, item.symbols)
            ):
                raise ValueError("contradictory claims about the same observation")
        if not withdrawn.issubset(roots):
            raise ValueError("unknown withdrawal")
        active, expired = [], []
        scores = prior.log()
        for name in sorted(roots.keys() - withdrawn):
            item = roots[name]
            if item.until is not None and now >= item.until:
                expired.append(name)
                continue
            active.append(name)
            scores = scores + self._table[item.channel].T[item.symbols].log()
        p = scores.softmax(-1) if active else prior.clone()
        return Belief(p, tuple(active), tuple(expired), tuple(sorted(withdrawn)))

    def inquire(self, probabilities: Tensor, losses: Tensor, *, channel: int, price: float) -> Inquiry:
        """Compare acting now with the risk after one independent, paid measurement.

        The caller supplies a nonnegative loss matrix [actions, states]. Ties
        favor the lowest action index and no purchase.
        """
        _distribution(probabilities, 2, zeros=True)
        _matrix(losses)
        if (
            type(channel) is not int or not 0 <= channel < self._table.shape[0]
            or type(price) is not float or not isfinite(price) or price < 0
            or losses.shape[1] != probabilities.shape[1] or losses.shape[1] != self._table.shape[1]
            or not bool((losses >= 0).all())
        ):
            raise ValueError("invalid channel, losses or price")
        risk, action = (probabilities @ losses.T).min(-1)
        joint = probabilities[:, None, :] * self._table[channel].T[None]
        after = (joint @ losses.T).amin(-1).sum(-1) + price
        if not bool(torch.isfinite(risk).all() and torch.isfinite(after).all()):
            raise ValueError("non-finite decision costs")
        return Inquiry(action, risk, after, after < risk)

    def to_bytes(self) -> bytes:
        return encode({"profile": "sensor-v1", "response": self._table})

    @classmethod
    def restore(cls, raw: bytes, *, expected: str) -> "SensorModel":
        if type(raw) is not bytes or sha256(raw).hexdigest() != expected:
            raise ValueError("unexpected calibration")
        payload = decode(raw)
        if (
            type(payload) is not dict or payload.keys() != {"profile", "response"}
            or type(payload["profile"]) is not str or payload["profile"] != "sensor-v1"
        ):
            raise ValueError("unknown sensor profile")
        model = cls(payload["response"])
        if model.to_bytes() != raw:
            raise ValueError("noncanonical calibration")
        return model
