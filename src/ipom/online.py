"""Streaming least squares for one private linear map per independent lane."""

import math
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from .codec import decode, encode


def _rows(x: Tensor) -> bool:
    return (
        isinstance(x, Tensor)
        and x.layout == torch.strided
        and not x.is_nested
        and x.dtype in (torch.float32, torch.float64)
        and x.ndim == 3
        and x.numel() > 0
        and bool(torch.isfinite(x).all())
    )


def _penalty(value: float) -> None:
    if type(value) is not float or not math.isfinite(value) or value <= 0:
        raise ValueError("expected a positive finite ridge coefficient")


@dataclass(frozen=True, eq=False)
class ProbePlan:
    """Per-lane indices and gains [B, K] and risks [B, K+1], including the prior."""

    indices: Tensor
    gains: Tensor
    risks: Tensor


@dataclass(frozen=True, eq=False)
class OnlineRidge:
    """A square-root update for supervised adaptation.

    For independent lanes, store R and Z so that R.T R = penalty I + X.T X
    and R.T Z = X.T Y. Supply the *new* examples on each call. The caller
    owns event identity, evidence, authorization and the feature space.
    """

    factor: Tensor
    rhs: Tensor
    count: int
    penalty: float

    def __post_init__(self) -> None:
        _penalty(self.penalty)
        r, z = self.factor, self.rhs
        if (
            not _rows(r)
            or not _rows(z)
            or type(self.count) is not int
            or not 0 <= self.count < 2**63
            or r.shape[1] != r.shape[2]
            or r.shape[:2] != z.shape[:2]
            or r.device != z.device
            or r.dtype != z.dtype
            or not bool((r.diagonal(dim1=1, dim2=2) > 0).all())
            or bool(torch.count_nonzero(r.tril(-1)))
        ):
            raise ValueError("invalid upper factor, transformed targets or count")
        scale = r.new_tensor(math.sqrt(self.penalty))
        if not bool(torch.isfinite(scale)) or not bool(scale > 0):
            raise ValueError("penalty is outside the representable range")
        if self.count == 0:
            eye = torch.eye(r.size(-1), device=r.device, dtype=r.dtype)
            if not torch.equal(r, (eye * scale).expand_as(r)) or bool(z.count_nonzero()):
                raise ValueError("nonempty state at count zero")

    @classmethod
    def empty(
        cls,
        features: int,
        outputs: int,
        *,
        batch: int = 1,
        penalty: float,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> "OnlineRidge":
        _penalty(penalty)
        if (
            not all(type(n) is int and n > 0 for n in (batch, features, outputs))
            or dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("expected positive dimensions and a supported floating type")
        identity = torch.eye(features, device=device, dtype=dtype) * math.sqrt(penalty)
        return cls(
            identity.expand(batch, -1, -1).clone(),
            identity.new_zeros(batch, features, outputs),
            0,
            penalty,
        )

    def _match(self, x: Tensor, width: int) -> None:
        if (
            not _rows(x)
            or x.shape[0] != self.factor.shape[0]
            or x.shape[2] != width
            or x.device != self.factor.device
            or x.dtype != self.factor.dtype
        ):
            raise ValueError("expected finite [batch, rows, width] on the existing device and dtype")

    def update(self, design: Tensor, target: Tensor) -> "OnlineRidge":
        """Append a single observation or a block, keeping the autograd path."""
        self._match(design, self.factor.size(2))
        self._match(target, self.rhs.size(2))
        if design.size(1) != target.size(1):
            raise ValueError("every observation needs a target")
        x = torch.cat((self.factor, design), dim=1)
        y = torch.cat((self.rhs, target), dim=1)
        q, r = torch.linalg.qr(x, mode="reduced")
        signs = torch.sign(r.diagonal(dim1=1, dim2=2)).unsqueeze(2)
        return OnlineRidge(
            r * signs, (q.mT @ y) * signs, self.count + design.size(1), self.penalty
        )

    def plan_probes(
        self,
        candidates: Tensor,
        contrasts: Tensor,
        *,
        count: int,
        available: Tensor | None = None,
        cover_above: float | None = None,
    ) -> ProbePlan:
        """Rank possible observations by reduction in linear contrast variance.

        Pass [B, N, d] candidate rows, [B, M, d] contrast rows and an optional
        boolean [B, N] permission mask. Choose the first maximum per lane,
        without replacement. Gains have a gradient for fixed discrete choices.
        A plan records no event and makes no change to the fitted coefficients.
        With cover_above set, take the most uncertain eligible observation
        while its variance exceeds this threshold. Still report contrast gains.
        """
        width = self.factor.size(2)
        self._match(candidates, width)
        self._match(contrasts, width)
        if cover_above is not None and (
            type(cover_above) is not float or not math.isfinite(cover_above) or cover_above < 0
        ):
            raise ValueError("coverage threshold must be a nonnegative finite float")
        shape = candidates.shape[:2]
        if type(count) is not int or not 0 < count <= shape[1]:
            raise ValueError("expected a positive number of distinct probes")
        if available is None:
            allowed = torch.ones(shape, dtype=torch.bool, device=candidates.device)
        elif (
            not isinstance(available, Tensor)
            or available.layout != torch.strided
            or available.is_nested
            or available.dtype != torch.bool
            or available.device != candidates.device
            or available.shape != shape
            or bool((available.sum(dim=1) < count).any())
        ):
            raise ValueError("expected a boolean mask with enough probes in each lane")
        else:
            allowed = available

        # Unavailable rows must have zero influence even on numerical range.
        x = candidates.masked_fill(~allowed.unsqueeze(-1), 0)
        r = self.factor
        choices, gains, risks = [], [], []
        for step in range(count + 1):
            # G = (R.T R)^-1. Whiten each row with R^-1, never forming G.
            lower = r.mT.contiguous()
            d = torch.linalg.solve_triangular(lower, contrasts.mT, upper=False).mT
            risk = d.square().sum(dim=(1, 2))
            if not bool(torch.isfinite(risk).all()):
                raise FloatingPointError("non-finite contrast risk")
            risks.append(risk)
            if step == count:
                break
            z = torch.linalg.solve_triangular(lower, x.mT, upper=False).mT
            variance = z.square().sum(dim=2)
            scores = (z @ d.mT).square().sum(dim=2) / (1 + variance)
            if not bool((torch.isfinite(variance) & torch.isfinite(scores)).all()):
                raise FloatingPointError("non-finite probe score")
            index = scores.masked_fill(~allowed, -torch.inf).argmax(dim=1)
            if cover_above is not None:
                maximum, explore = variance.masked_fill(~allowed, -torch.inf).max(dim=1)
                index = torch.where(maximum > cover_above, explore, index)
            best = scores.gather(1, index[:, None]).squeeze(1)
            choices.append(index)
            gains.append(best)
            allowed = allowed.scatter(1, index[:, None], False)
            probe = x.gather(1, index[:, None, None].expand(-1, 1, width))
            # Only the design changes in this hypothetical copy. No fake labels.
            _, r = torch.linalg.qr(torch.cat((r, probe), dim=1), mode="reduced")
            if not bool(torch.isfinite(r).all()) or bool((r.diagonal(dim1=1, dim2=2) == 0).any()):
                raise FloatingPointError("invalid hypothetical factor")
        return ProbePlan(
            torch.stack(choices, dim=1), torch.stack(gains, dim=1), torch.stack(risks, dim=1)
        )

    def weights(self) -> Tensor:
        """Materialize [batch, features, outputs] for read-only serving."""
        if not self.count:
            raise RuntimeError("no observation yet")
        # QR returns column-major R, the wire restores row-major values. Normalize
        # both operands so a reload selects the same triangular solve on CPU.
        factor = self.factor.mT.contiguous().mT
        w = torch.linalg.solve_triangular(factor, self.rhs.contiguous(), upper=True)
        if not bool(torch.isfinite(w).all()):
            raise FloatingPointError("non-finite local coefficients")
        return w

    def predict(self, design: Tensor) -> Tensor:
        self._match(design, self.factor.size(2))
        result = design @ self.weights()
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("non-finite local prediction")
        return result

    def detached(self) -> "OnlineRidge":
        """Drop the gradient graph and isolate storage before a new episode."""
        return OnlineRidge(
            self.factor.detach().clone(), self.rhs.detach().clone(), self.count, self.penalty
        )

    def to_bytes(self) -> bytes:
        """Encode a CPU continuation without the lower zero triangle."""
        if self.factor.device.type != "cpu":
            raise ValueError("move the factors to CPU explicitly before serialization")
        n = self.factor.size(1)
        i, j = torch.triu_indices(n, n)
        return encode({
            "profile": "online-ridge-v1",
            "penalty": self.penalty,
            "count": self.count,
            "triangle": self.factor[:, i, j],
            "rhs": self.rhs,
        })

    @classmethod
    def restore(cls, data: bytes, *, expected: str) -> "OnlineRidge":
        """Check a trusted content reference before reading its tensors."""
        if type(data) is not bytes or sha256(data).hexdigest() != expected:
            raise ValueError("unexpected local state")
        record = decode(data)
        if (
            type(record) is not dict
            or record.keys() != {"profile", "penalty", "count", "triangle", "rhs"}
            or type(record["profile"]) is not str
            or record["profile"] != "online-ridge-v1"
            or not _rows(record["rhs"])
        ):
            raise ValueError("invalid online ridge record")
        z = record["rhs"]
        batch, n, _ = z.shape
        t = record["triangle"]
        if not isinstance(t, Tensor) or t.shape != (batch, n * (n + 1) // 2) or t.dtype != z.dtype:
            raise ValueError("invalid packed upper triangle")
        i, j = torch.triu_indices(n, n)
        r = z.new_zeros(batch, n, n)
        r[:, i, j] = t
        return cls(r, z, record["count"], record["penalty"])
