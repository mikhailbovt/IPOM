"""Use an explicitly public subspace as both descriptor and executable coefficients."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from typing import BinaryIO, NamedTuple

import torch
from torch import Tensor

from .codec import decode, encode
from .learning import Estimate, _finite
from .paging import Page
from .routing import _unit


def _columns(tensors: tuple[Tensor, ...]) -> None:
    if not all(
        _finite(v) and v.ndim == 2 and v.numel()
        and v.dtype == tensors[0].dtype and v.device == tensors[0].device
        for v in tensors
    ):
        raise ValueError("expected nonempty compatible matrices")


@dataclass(frozen=True, eq=False)
class SplitOperator:
    """Local linear map on two complementary sets of input coordinates."""

    public: Tensor
    private: Tensor

    def __post_init__(self) -> None:
        _columns((self.public, self.private))
        if self.public.size(1) != self.private.size(1):
            raise ValueError("inconsistent output coordinates")

    def __call__(self, x: Tensor) -> Tensor:
        """Evaluate both terms in place of constructing a full weight matrix."""
        n = len(self.public)
        if (
            not isinstance(x, Tensor) or x.ndim < 1 or x.size(-1) != n + len(self.private)
            or x.device != self.public.device or x.dtype != self.public.dtype
            or x.layout != torch.strided
        ):
            raise ValueError("incompatible input")
        return x[..., :n] @ self.public + x[..., n:] @ self.private

    @classmethod
    def fit(cls, left: Tensor, right: Tensor, target: Tensor, *, penalty: float) -> "SplitOperator":
        """Joint ridge fit by block elimination. Never assemble the dense parameter matrix.

        The normal equations are appropriate for well-conditioned designs. Use
        a higher precision or a different solver for nearly dependent columns.
        """
        _columns((left, right, target))
        if (
            len(left) != len(right) or len(left) != len(target)
            or type(penalty) is not float or not 0 < penalty < math.inf
        ):
            raise ValueError("incompatible observations or regularizer")

        def gram(x: Tensor) -> Tensor:
            reg = torch.eye(x.shape[1], device=x.device, dtype=x.dtype) * penalty
            if not bool(0 < reg[0, 0] < math.inf):
                raise ValueError("regularizer outside the working precision")
            return x.T @ x + reg

        coupling = left.T @ right
        fitted = torch.linalg.solve(gram(left), torch.cat((left.T @ target, coupling), 1))
        response, quotient = fitted.split((target.size(1), right.size(1)), 1)
        tail = torch.linalg.solve(
            gram(right) - coupling.T @ quotient, right.T @ target - coupling.T @ response
        )
        return cls(response - quotient @ tail, tail)


class RankedSlots(NamedTuple):
    slots: tuple[int, ...]
    scores: tuple[float, ...]


class SplitCatalog:
    """Uniform physical slots with append-only replacement pages on a trusted CPU host.

    Bind slot numbers to region versions in the application manifest. Only
    use this representation when the public subspace may be read by the
    routing policy. Keep all access checks for the private pages.
    """

    def __init__(
        self,
        public: Tensor,
        digests: bytes,
        start: int,
        rows: int,
        revisions: dict[str, int],
        calibration: Estimate,
    ) -> None:
        if (
            not _finite(public) or public.ndim != 3 or not public.numel()
            or public.device.type != "cpu"
            or type(start) is not int or start < 0
            or type(rows) is not int or rows < 1
            or type(revisions) is not dict or type(digests) is not bytes
            or len(digests) != 32 * len(public)
            or not isinstance(calibration, Estimate)
            or calibration.weights.dtype != public.dtype or calibration.weights.device != public.device
            or calibration.weights.size(1) != public.size(1) * public.size(2)
        ):
            raise ValueError("invalid split catalog")
        self._coefficients = public.detach().clone(memory_format=torch.contiguous_format)
        self._calibration = calibration.detached()
        self._rows, self._start = rows, start
        self._digests = digests
        self._revisions = {}
        self._stride = 16 + rows * public.size(2) * public.element_size()
        self.page(0)
        end = start + self._stride * len(public)
        if end >= 2**63:
            raise ValueError("catalog exceeds address space")
        last = end
        for key, offset in sorted(revisions.items(), key=lambda p: p[1] if type(p[1]) is int else -1):
            if (
                type(key) is not str or not key.isdecimal() or len(key) > 18
                or not 0 <= int(key) < len(public) or str(int(key)) != key
                or type(offset) is not int or offset < last or offset + self._stride >= 2**63
            ):
                raise ValueError("invalid replacement page")
            self._revisions[key] = offset
            last = offset + self._stride
        self._limit = last
        self._lengths = torch.linalg.vector_norm(self._coefficients.flatten(1), dim=1)
        if not bool(torch.isfinite(self._lengths).all()) or not bool((self._lengths > 0).all()):
            raise ValueError("unusable public response")

    def __len__(self) -> int:
        return len(self._coefficients)

    @property
    def tensor_bytes(self) -> int:
        """Resident tensor payload, including calibration and cached vector norms."""
        return self._coefficients.nbytes + self._calibration.weights.nbytes + self._lengths.nbytes

    @property
    def reference_bytes(self) -> int:
        return len(self._digests)

    def _slot(self, slot: int) -> None:
        if type(slot) is not int or not 0 <= slot < len(self):
            raise ValueError("invalid operator slot")

    def page(self, slot: int) -> Page:
        """Construct the existing pager's immutable descriptor for this slot."""
        self._slot(slot)
        offset = self._start + slot * self._stride
        return Page(
            self._revisions.get(str(slot), offset), (self._rows, self._coefficients.size(2)),
            "float64" if self._coefficients.dtype == torch.float64 else "float32",
            self._digests[32 * slot:32 * (slot + 1)].hex(),
        )

    @classmethod
    def build(
        cls, stream: BinaryIO, operators: Iterable[SplitOperator], *, calibration: Estimate
    ) -> "SplitCatalog":
        """Consume successive fits. Discard an incomplete archive if construction fails."""
        start = stream.seek(0, 2)
        terms = []
        digests = bytearray()
        rows = 0
        for op in operators:
            if not isinstance(op, SplitOperator) or op.public.device.type != "cpu":
                raise ValueError("expected CPU split operators")
            if terms and (
                op.public.shape != terms[0].shape or op.public.dtype != terms[0].dtype
                or len(op.private) != rows
            ):
                raise ValueError("inconsistent operator geometry")
            rows = len(op.private)
            page = Page.append(stream, op.private)
            if page.offset != start + len(terms) * page.size:
                raise ValueError("archive was modified while building")
            terms.append(op.public.detach().clone())
            digests.extend(bytes.fromhex(page.digest))
        if not terms:
            raise ValueError("empty catalog")
        return cls(torch.stack(terms), bytes(digests), start, rows, {}, calibration)

    @torch.no_grad()
    def select(self, query: Tensor, count: int, *, limit: int | None = None) -> RankedSlots:
        """Return the best matching active slots without opening private pages."""
        limit = len(self) if limit is None else limit
        transform = self._calibration.weights
        if (
            type(count) is not int or type(limit) is not int or not 1 <= count <= limit <= len(self)
            or not isinstance(query, Tensor) or query.ndim != 2 or query.shape[1] != transform.size(0)
            or query.layout != torch.strided or query.dtype != transform.dtype
            or query.device != transform.device
        ):
            raise ValueError("query disagrees with catalog")
        directions = _unit(query @ transform)
        scores = directions @ self._coefficients[:limit].flatten(1).T
        scores.div_(self._lengths[:limit])
        best = scores.amax(dim=0)
        if not bool(torch.isfinite(best).all()):
            raise ValueError("non-finite similarity")
        hits = torch.argsort(best, descending=True, stable=True)[:count]
        return RankedSlots(tuple(hits.tolist()), tuple(best[hits].tolist()))

    def apply(self, slot: int, x: Tensor, private: Tensor) -> Tensor:
        """Use the checked private tensor supplied by the caller's page lease."""
        self._slot(slot)
        head = self._coefficients[slot]
        if (
            not isinstance(private, Tensor) or private.shape != (self._rows, head.size(1))
            or private.dtype != head.dtype or private.device != head.device
            or private.layout != torch.strided or not isinstance(x, Tensor) or x.ndim < 1
            or x.size(-1) != head.size(0) + self._rows or x.device != head.device
            or x.dtype != head.dtype or x.layout != torch.strided
        ):
            raise ValueError("input or private term disagrees with catalog")
        return x[..., :len(head)] @ head + x[..., len(head):] @ private

    def replace(self, stream: BinaryIO, slot: int, op: SplitOperator) -> "SplitCatalog":
        """Append replacement data. Publish only together with a new regional version."""
        self._slot(slot)
        if (
            not isinstance(op, SplitOperator) or op.public.shape != self._coefficients[slot].shape
            or op.public.dtype != self._coefficients.dtype or op.public.device.type != "cpu"
            or len(op.private) != self._rows or stream.seek(0, 2) < self._limit
        ):
            raise ValueError("incompatible replacement")
        _unit(op.public.reshape(1, -1))
        terms = self._coefficients.clone()
        terms[slot] = op.public.detach()
        tail = Page.append(stream, op.private)
        at = 32 * slot
        links = self._digests[:at] + bytes.fromhex(tail.digest) + self._digests[at + 32:]
        return SplitCatalog(
            terms, links, self._start, self._rows,
            {**self._revisions, str(slot): tail.offset}, self._calibration,
        )

    def to_bytes(self) -> bytes:
        model = self._calibration
        return encode(dict(
            profile="split-v1", public=self._coefficients, digests=self._digests,
            start=self._start, rows=self._rows, revisions=self._revisions,
            transform=model.weights, observations=model.count, penalty=model.penalty,
        ))

    @classmethod
    def restore(cls, data: bytes, *, expected: str) -> "SplitCatalog":
        if sha256(data).hexdigest() != expected:
            raise ValueError("catalog digest mismatch")
        value = decode(data)
        fields = {
            "public", "digests", "start", "rows", "revisions", "transform",
            "observations", "penalty", "profile",
        }
        if type(value) is not dict or set(value) != fields or value["profile"] != "split-v1":
            raise ValueError("invalid catalog format")
        return cls(
            value["public"], value["digests"], value["start"], value["rows"], value["revisions"],
            Estimate(value["transform"], value["observations"], value["penalty"]),
        )
