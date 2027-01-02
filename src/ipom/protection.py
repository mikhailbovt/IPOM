"""Learn a residual readout while preserving specified linear consequences."""

import math
from copy import copy
from hashlib import sha256

import torch
from torch import Tensor

from .codec import decode, encode
from .online import OnlineRidge, ProbePlan, _rows


class ProtectedReadout:
    """Plan and fit changes in the same permitted subspace, with a fixed feature map.

    Supply base coefficients [batch, features, outputs] and protected input
    rows [batch, obligations, features]. The reference and obligations are
    frozen copies. The CPU fit keeps gradients through new measurements.
    """

    def __init__(
        self, base: Tensor, protected: Tensor, *, penalty: float, tolerance: float
    ) -> None:
        if (
            not isinstance(base, Tensor) or not isinstance(protected, Tensor)
            or base.device.type != "cpu" or protected.device.type != "cpu"
            or not _rows(base) or not _rows(protected) or base.dtype != protected.dtype
            or base.size(0) != protected.size(0) or base.size(1) != protected.size(2)
            or type(tolerance) is not float or not math.isfinite(tolerance) or tolerance < 0.
        ):
            raise ValueError("expected compatible CPU batches and a finite absolute tolerance")
        batch, width, outputs = base.shape
        self._base = base.detach().contiguous().clone()
        self._protected = protected.detach().contiguous().clone()
        self._tolerance = tolerance
        self._fit = OnlineRidge.empty(
            width, outputs, batch=batch, penalty=penalty, dtype=base.dtype,
        )
        with torch.autocast("cpu", enabled=False):
            self._reference = self._protected @ self._base
            if not bool(torch.isfinite(self._reference).all()):
                raise FloatingPointError("non-finite protected output")
            # Scale each nonzero constraint separately. Changing units must
            # not erase a small independent row in the numerical rank test.
            size = self._protected.abs().amax(-1, keepdim=True)
            rows = self._protected / size.masked_fill(size == 0, 1.)
            _, singular, vectors = torch.linalg.svd(rows, full_matrices=False)
            if not bool(torch.isfinite(singular).all() and torch.isfinite(vectors).all()):
                raise FloatingPointError("non-finite constraint basis")
            self._resolution = max(rows.shape[1:]) * torch.finfo(base.dtype).eps
            significant = singular > singular[:, :1] * self._resolution
            self._rank = significant.sum(1)
            active = vectors.masked_fill(~significant.unsqueeze(-1), 0.)
            residual = torch.eye(width, dtype=base.dtype) - active.mT @ active
            self._projection = residual.masked_fill((self._rank == width)[:, None, None], 0.)

    @property
    def protected_rank(self) -> Tensor:
        """Number of independent constraints in each lane."""
        return self._rank.clone()

    @property
    def count(self) -> int:
        """Observations fitted per lane, excluding plans."""
        return self._fit.count

    def _project(self, rows: Tensor) -> Tensor:
        projected = rows @ self._projection
        if not bool(torch.isfinite(projected).all()):
            raise FloatingPointError("non-finite residual direction")
        return projected

    def _usable(self, rows: Tensor, projected: Tensor) -> Tensor:
        return projected.abs().amax(-1) > rows.abs().amax(-1) * (8 * self._resolution)

    def plan_probes(
        self, candidates: Tensor, contrasts: Tensor, *, count: int, available: Tensor | None = None,
    ) -> ProbePlan:
        """Choose unprotected probes by gain on unprotected contrasts, without writing."""
        self._fit._match(contrasts, self._base.size(1))
        return self._plan(candidates, contrasts, count, available)

    def plan_coverage(
        self, candidates: Tensor, *, count: int, available: Tensor | None = None,
    ) -> ProbePlan:
        """Explore the remaining directions when future questions are uncertain.

        Choose the largest projected prediction variance at every step.
        Risks and gains refer to the sum of variances over a unit basis of
        the permitted subspace. Reuse the permission mask to exclude any
        observations that cannot be repeated between calls.
        """
        return self._plan(candidates, None, count, available)

    def _plan(
        self, candidates: Tensor, contrasts: Tensor | None, count: int, available: Tensor | None,
    ) -> ProbePlan:
        self._fit._match(candidates, self._base.size(1))
        if available is not None and (
            not isinstance(available, Tensor) or available.device.type != "cpu"
            or available.dtype != torch.bool or available.layout != torch.strided
            or available.is_nested or available.shape != candidates.shape[:2]
        ):
            raise ValueError("invalid permission mask")
        with torch.autocast("cpu", enabled=False):
            x = candidates if available is None else candidates.masked_fill(~available.unsqueeze(-1), 0.)
            projected = self._project(x)
            if contrasts is None:
                goals = self._projection
            else:
                goals = self._project(contrasts)
                goals = goals.masked_fill(~self._usable(contrasts, goals).unsqueeze(-1), 0.)
            plan = self._fit.plan_probes(
                projected, goals, count=count, available=self._usable(x, projected),
                cover_above=0. if contrasts is None else None,
            )
            if not bool((plan.gains > self._resolution * plan.risks[:, :-1]).all()):
                raise ValueError("no resolvable gain for the full plan")
            return plan

    def update(self, design: Tensor, target: Tensor) -> "ProtectedReadout":
        """Return a checked candidate. The prior readout remains available."""
        self._fit._match(design, self._base.size(1))
        self._fit._match(target, self._base.size(2))
        if design.size(1) != target.size(1):
            raise ValueError("one target required for each row")
        with torch.autocast("cpu", enabled=False):
            x = self._project(design)
            usable = self._usable(design, x)
            if not bool(usable.any(1).all()):
                raise ValueError("the observations cannot change an authorized direction")
            x = x.masked_fill(~usable.unsqueeze(-1), 0.)
            result = copy(self)
            result._fit = self._fit.update(x, target - design @ self._base)
            result.weights()
            return result

    def weights(self) -> Tensor:
        """Return an owned coefficient tensor after checking the actual protected outputs."""
        if not self.count:
            return self._base.clone()
        with torch.autocast("cpu", enabled=False):
            w = self._base + self._projection @ self._fit.weights()
            error = (self._protected @ w - self._reference).abs()
            if not bool(torch.isfinite(w).all() and (error <= self._tolerance).all()):
                raise FloatingPointError("proposed update violates a protected prediction")
            return w

    def predict(self, design: Tensor) -> Tensor:
        self._fit._match(design, self._base.size(1))
        with torch.autocast("cpu", enabled=False):
            y = design @ self.weights()
            if not bool(torch.isfinite(y).all()):
                raise FloatingPointError("non-finite prediction")
            return y

    def to_bytes(self) -> bytes:
        """Record the basis check, reference, obligations and square-root statistics."""
        return encode({
            "profile": "protected-readout-v1",
            "base": self._base,
            "protected": self._protected,
            "tolerance": self._tolerance,
            "fit": self._fit.to_bytes(),
            "projection": sha256(encode(self._projection)).hexdigest(),
        })

    @classmethod
    def restore(cls, raw: bytes, *, expected: str) -> "ProtectedReadout":
        """Require a trusted digest and identical projection in the new environment."""
        if type(raw) is not bytes or sha256(raw).hexdigest() != expected:
            raise ValueError("unexpected protected state")
        data = decode(raw)
        if (
            type(data) is not dict
            or data.keys() != {"profile", "base", "protected", "tolerance", "fit", "projection"}
            or type(data["profile"]) is not str or data["profile"] != "protected-readout-v1"
            or type(data["fit"]) is not bytes
        ):
            raise ValueError("invalid protected readout")
        fit = OnlineRidge.restore(data["fit"], expected=sha256(data["fit"]).hexdigest())
        result = cls(data["base"], data["protected"], penalty=fit.penalty, tolerance=data["tolerance"])
        if fit.rhs.shape != result._base.shape or fit.rhs.dtype != result._base.dtype:
            raise ValueError("incompatible feature or output layout")
        result._fit = fit
        if result.to_bytes() != raw:
            raise ValueError("incompatible basis or noncanonical state")
        result.weights()
        return result
