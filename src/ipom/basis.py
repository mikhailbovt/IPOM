"""Learn a shared response space from independent calibration experiments.

Only the shared map and individual coordinates are needed for execution.
The separate acquisition state can admit new mechanisms on the original grid.
"""

from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from .codec import decode, encode
from .learning import _finite, ridge


def _digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def _hash(text: str) -> bool:
    return type(text) is str and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def _valid_matrix(value: Tensor) -> bool:
    return _finite(value) and value.device.type == "cpu" and value.ndim == 2 and bool(value.numel())


def _checked(data: bytes, pin: str, schema: str, fields: set[str]) -> dict:
    if type(data) is not bytes or _digest(data) != pin:
        raise ValueError("wrong response package")
    payload = decode(data)
    if (
        type(payload) is not dict or payload.keys() != fields | {"format"}
        or payload["format"] != schema
    ):
        raise ValueError("invalid response package")
    return payload


def _threshold(relative: float) -> bool:
    return type(relative) is float and 0 < relative < 1


@dataclass(frozen=True, eq=False)
class Coordinates:
    """The small, differentiable part of a single law, tied to a specific map."""

    basis: str
    values: Tensor

    def __post_init__(self) -> None:
        if not _hash(self.basis) or not _valid_matrix(self.values):
            raise ValueError("invalid coordinates")


class ResponseBasis:
    """An immutable shared deployment map. Callers supply the same feature convention."""

    def __init__(self, projection: Tensor, *, evidence: str) -> None:
        if not _valid_matrix(projection) or not _hash(evidence):
            raise ValueError("invalid shared response basis")
        self._projection = projection.detach().clone(memory_format=torch.contiguous_format)
        self._evidence = evidence
        self._identity = _digest(self.to_bytes())

    @property
    def identity(self) -> str:
        return self._identity

    @property
    def rank(self) -> int:
        return self._projection.size(1)

    @property
    def tensor_bytes(self) -> int:
        return self._projection.nbytes

    def __call__(self, design: Tensor, coordinates: Coordinates) -> Tensor:
        """Evaluate (design @ shared) @ local. Preserve that multiplication order."""
        weights = self._projection
        if (
            not isinstance(coordinates, Coordinates) or coordinates.basis != self.identity
            or coordinates.values.shape[0] != self.rank or coordinates.values.dtype != weights.dtype
            or not isinstance(design, Tensor) or design.ndim < 1 or design.size(-1) != weights.size(0)
            or design.layout != torch.strided or design.dtype != weights.dtype
            or design.device != weights.device
        ):
            raise ValueError("mismatched basis, coordinates or feature layout")
        return (design @ weights) @ coordinates.values

    def to_bytes(self) -> bytes:
        return encode(dict(format="response-v1", projection=self._projection, evidence=self._evidence))

    @classmethod
    def restore(cls, data: bytes, *, expected: str) -> "ResponseBasis":
        fields = _checked(data, expected, "response-v1", {"projection", "evidence"})
        return cls(fields["projection"], evidence=fields["evidence"])


class OutsideBasis(ValueError):
    """Calibration or a new law does not admit a representation at the requested accuracy."""


class BasisLearner:
    """Acquire new coordinates from permitted outcomes on an exact, ordered grid."""

    def __init__(self, basis: ResponseBasis, frame: Tensor, *, grid: str, tolerance: float) -> None:
        if (
            not isinstance(basis, ResponseBasis) or not _valid_matrix(frame) or frame.size(1) != basis.rank
            or len(frame) < basis.rank or frame.dtype != basis._projection.dtype
            or not _hash(grid) or not _threshold(tolerance)
        ):
            raise ValueError("bad acquisition contract")
        eye = torch.eye(basis.rank, dtype=frame.dtype)
        limit = 64 * torch.finfo(frame.dtype).eps * max(1, basis.rank ** .5)
        if not torch.allclose(frame.T @ frame, eye, atol=limit, rtol=0):
            raise ValueError("non-orthogonal response frame")
        self._basis, self._grid, self._tolerance = basis, grid, tolerance
        self._frame = frame.detach().clone(memory_format=torch.contiguous_format)

    @property
    def basis(self) -> ResponseBasis:
        return self._basis

    @property
    def tensor_bytes(self) -> int:
        """Additional payload beyond the shared deployment map."""
        return self._frame.nbytes

    @staticmethod
    def _admit(y: Tensor, reconstruction: Tensor, tolerance: float) -> None:
        # Scale each column independently. A large neighboring response must
        # never hide an unsupported small law. An all-zero target is exact.
        scale = y.abs().amax(0)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        norm = torch.linalg.vector_norm(y / scale, dim=0)
        gap = torch.linalg.vector_norm((y - reconstruction) / scale, dim=0)
        if not bool(torch.isfinite(gap).all() and (gap <= tolerance * norm).all()):
            raise OutsideBasis("at least one response is outside the calibrated span")

    @classmethod
    @torch.no_grad()
    def fit(
        cls, grid: Tensor, design: Tensor, demonstrations: Tensor, *,
        capacity: int, cutoff: float, tolerance: float, penalty: float,
    ) -> "BasisLearner":
        """Learn from calibration responses, before seeing any private mechanism."""
        if (
            not all(_valid_matrix(v) for v in (grid, design, demonstrations))
            or len(grid) != len(design) or len(design) != len(demonstrations)
            or design.dtype != demonstrations.dtype or type(capacity) is not int or capacity < 1
            or not _threshold(cutoff) or not _threshold(tolerance)
        ):
            raise ValueError("invalid response calibration")
        vectors, values, _ = torch.linalg.svd(demonstrations, full_matrices=False)
        if not bool(torch.isfinite(values).all()):
            raise OutsideBasis("unrepresentable singular spectrum")
        rank = int((values > values[0] * cutoff).sum())
        if rank < 1 or rank > capacity:
            raise OutsideBasis("response rank outside capacity")
        frame = vectors[:, :rank].contiguous()
        cls._admit(demonstrations, frame @ (frame.T @ demonstrations), tolerance)
        learned = ridge(design, frame, penalty=penalty, method="qr")
        grid_key = _digest(encode(grid))
        evidence = _digest(encode(dict(
            grid=grid_key, design=_digest(encode(design)), outcomes=_digest(encode(demonstrations)),
            frame=_digest(encode(frame)), capacity=capacity, cutoff=cutoff, tolerance=tolerance,
            penalty=penalty, method="qr",
        )))
        basis = ResponseBasis(learned.weights, evidence=evidence)
        return cls(basis, frame, grid=grid_key, tolerance=tolerance)

    def acquire(self, grid: Tensor, observations: Tensor) -> Coordinates:
        """All columns on this call belong to one evidence and version boundary."""
        if (
            not _valid_matrix(grid) or _digest(encode(grid)) != self._grid
            or not _valid_matrix(observations) or len(observations) != len(self._frame)
            or observations.dtype != self._frame.dtype
        ):
            raise ValueError("responses disagree with the ordered calibration grid")
        local = self._frame.T @ observations
        self._admit(observations, self._frame @ local, self._tolerance)
        return Coordinates(self.basis.identity, local)

    def to_bytes(self) -> bytes:
        """Save the acquisition state separately. Bind its digest in the same manifest."""
        return encode(dict(
            format="acquisition-v1", basis=self.basis.identity, frame=self._frame,
            grid=self._grid, tolerance=self._tolerance,
        ))

    @classmethod
    def restore(cls, data: bytes, *, expected: str, basis: ResponseBasis) -> "BasisLearner":
        fields = _checked(data, expected, "acquisition-v1", {"basis", "frame", "grid", "tolerance"})
        if not isinstance(basis, ResponseBasis) or fields["basis"] != basis.identity:
            raise ValueError("acquisition belongs to another basis")
        return cls(basis, fields["frame"], grid=fields["grid"], tolerance=fields["tolerance"])
