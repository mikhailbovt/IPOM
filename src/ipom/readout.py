"""Two independent ways to learn from exactly the same sequence of features."""

from dataclasses import dataclass
from hashlib import sha256
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .associative import _rates, delta_update
from .experience import Personal
from .online import OnlineRidge


class Predictions(NamedTuple):
    fast: Tensor
    fitted: Tensor


def _unit(x: Tensor) -> Tensor:
    return normalize(x, dim=-1, eps=1e-8)


@dataclass(frozen=True, eq=False)
class DualReadout:
    """Delta memory on unit keys and streaming least squares on raw features.

    The output contains both predictions. The host selects the serving path.
    Batch lanes remain independent. Every row is a separate observation.
    """

    fast: Tensor
    fit: OnlineRidge
    rate: float
    decay: float = 0.0

    def __post_init__(self) -> None:
        _rates(self.decay, self.rate)
        if type(self.fit) is not OnlineRidge:
            raise ValueError("missing factorization")
        x = self.fast
        r = self.fit.rhs
        if (
            not isinstance(x, Tensor) or x.shape != r.mT.shape or x.layout != torch.strided
            or max(x.shape[1:]) > 64 or x.dtype != r.dtype or x.device != r.device
            or not bool(x.isfinite().all()) or (not self.fit.count and bool(x.count_nonzero()))
        ):
            raise ValueError("incompatible associative memory")

    @classmethod
    def empty(
        cls, features: int, outputs: int, *, penalty: float, rate: float,
        batch: int = 1, decay: float = 0.0, dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> "DualReadout":
        if not all(type(n) is int and 1 <= n <= 64 for n in (features, outputs)):
            raise ValueError("expected one to 64 feature and output coordinates")
        fit = OnlineRidge.empty(
            features, outputs, batch=batch, penalty=penalty, dtype=dtype, device=device
        )
        return cls(fit.rhs.mT.contiguous().clone(), fit, rate, decay)

    def update(self, features: Tensor, outcomes: Tensor) -> "DualReadout":
        self.fit._match(features, self.fast.size(2))
        self.fit._match(outcomes, self.fast.size(1))
        if features.size(1) != outcomes.size(1) or bool((outcomes.abs() > 1).any()):
            raise ValueError("one target in [-1, 1] is required per feature row")
        fast, fit = self.fast, self.fit
        for row in range(features.size(1)):
            x = features[:, row:row + 1]
            y = outcomes[:, row:row + 1]
            fast = torch.cat([
                delta_update(a, k, v, alpha=self.decay, eta=self.rate)
                for a, k, v in zip(
                    fast.split(16), _unit(x[:, 0]).split(16), y[:, 0].split(16), strict=True
                )
            ])
            fit = fit.update(x, y)
        return DualReadout(fast, fit, self.rate, self.decay)

    def predict(self, features: Tensor) -> Predictions:
        self.fit._match(features, self.fast.size(2))
        quick = _unit(features) @ self.fast.mT
        fitted = self.fit.predict(features) if self.fit.count else torch.zeros_like(quick)
        return Predictions(quick, fitted)

    def personal(self) -> Personal:
        """Store weights for serving plus the exact sufficient statistics for new updates."""
        if not self.fit.count:
            raise ValueError("cannot publish an empty readout")
        raw = self.fit.to_bytes()
        state = {
            "profile": "dual-readout-v1", "rate": self.rate, "decay": self.decay,
            "fit": raw, "digest": sha256(raw).hexdigest(),
        }
        return Personal(
            associative=self.fast.detach().clone(), parameters=self.fit.weights().detach(),
            optimizer=state,
        )

    @classmethod
    def restore(cls, personal: Personal) -> "DualReadout":
        if type(personal) is not Personal or type(personal.optimizer) is not dict:
            raise ValueError("missing continuation state")
        state = personal.optimizer
        if (
            set(state) != {"profile", "fit", "digest", "rate", "decay"}
            or state["profile"] != "dual-readout-v1" or personal.programs is not None
            or type(personal.associative) is not Tensor or type(personal.parameters) is not Tensor
        ):
            raise ValueError("wrong stored readout")
        fit = OnlineRidge.restore(state["fit"], expected=state["digest"])
        if (
            not fit.count or personal.parameters.dtype != fit.rhs.dtype
            or personal.parameters.device != fit.rhs.device
            or not torch.equal(personal.parameters, fit.weights())
        ):
            raise ValueError("serving and training coordinates disagree")
        return cls(personal.associative.detach().clone(), fit, state["rate"], state["decay"])
