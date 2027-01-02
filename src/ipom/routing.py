"""Calibrated retrieval of a small set of candidate capabilities."""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import permutations, product

import torch
from torch import Tensor

from .learning import Estimate, ridge
from .ports import _names


def _unit(x: Tensor) -> Tensor:
    if not isinstance(x, Tensor) or x.layout != torch.strided or x.ndim != 2 or not x.numel():
        raise ValueError("expected a nonempty matrix")
    if x.dtype not in (torch.float32, torch.float64):
        raise ValueError("expected floating point descriptors")
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    if not bool(torch.isfinite(norm).all()) or bool((norm <= 0).any()):
        raise ValueError("empty or non-finite direction")
    return x / norm


@dataclass(frozen=True)
class Shortlist:
    names: tuple[str, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Screening:
    """Minimum terminal loss for every coalition under a caller-supplied predictor."""

    chosen: Shortlist
    order: tuple[str, ...]
    candidates: tuple[tuple[str, ...], ...]
    losses: tuple[float, ...]
    gap: float | None


@dataclass(frozen=True)
class Assignment:
    """The best injective match followed by distinct alternative sets, in score order."""

    options: tuple[Shortlist, ...]
    attempts: int

    @property
    def best(self) -> Shortlist:
        return self.options[0]

    @torch.no_grad()
    def screen(
        self,
        predictor: Callable[[tuple[tuple[str, ...], ...]], Tensor],
        observed: Tensor,
        *,
        budget: int,
    ) -> Screening:
        """Rank sets using already permitted demonstrations and public response data.

        The predictor returns [order, example, dimension]. The budget counts
        transitions across candidate orders per example. A stable choice under
        equal losses is advisory. Confirm the choice against real capabilities
        and apply an admission threshold before acting on it.
        """
        if (
            not self.options or type(budget) is not int or budget < 1
            or not callable(predictor) or not isinstance(observed, Tensor)
            or observed.ndim != 2 or not observed.numel()
            or observed.layout != torch.strided or observed.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(observed).all())
        ):
            raise ValueError("invalid screening request")
        width = len(self.best.names)
        seen = set()
        for option in self.options:
            _names(option.names)
            key = frozenset(option.names)
            if len(key) != width or not width or key in seen:
                raise ValueError("invalid or duplicate coalition")
            seen.add(key)
        work = len(self.options) * width
        for n in range(1, width + 1):
            work *= n
            if work > budget:
                raise ValueError("insufficient screening budget")
        orders = tuple(row for option in self.options for row in permutations(option.names))
        before = observed.detach().clone()
        result = predictor(orders)
        if (
            not isinstance(result, Tensor) or result.shape != (len(orders), *before.shape)
            or result.device != before.device or result.dtype != before.dtype
            or result.layout != torch.strided
        ):
            raise ValueError("expected matching predictions for every order")
        losses = (result.double() - before.double()).square().mean((1, 2))
        if not bool(torch.isfinite(losses).all()):
            raise ValueError("non-finite terminal loss")
        count = len(orders) // len(self.options)
        minima, where = losses.view(-1, count).min(1)
        ranking = torch.argsort(minima, stable=True).tolist()
        idx = ranking[0]
        gap = float(minima[ranking[1]] - minima[idx]) if len(ranking) > 1 else None
        return Screening(
            self.options[idx], orders[idx * count + int(where[idx])], orders,
            tuple(losses.tolist()), gap,
        )


class Matcher:
    """Match the strongest of several query directions to each named candidate.

    Ties keep insertion order. The list has no authority over a session. Rebuild
    this index whenever any descriptor or its owning package changes.
    """

    def __init__(
        self, descriptions: Mapping[str, Tensor], calibration: Estimate | None = None
    ) -> None:
        if not isinstance(descriptions, Mapping) or not descriptions:
            raise ValueError("expected named capability descriptions")
        self._names = tuple(descriptions)
        _names(self._names)
        values = list(descriptions.values())
        if not all(
            isinstance(row, Tensor) and row.ndim == 1 and row.shape == values[0].shape
            and row.device == values[0].device and row.dtype == values[0].dtype
            for row in values
        ):
            raise ValueError("descriptor mismatch")
        self._index = _unit(torch.stack(values).detach()).T.contiguous()
        self._transform = None
        if calibration is not None:
            if (
                not isinstance(calibration, Estimate)
                or calibration.weights.shape[1] != self._index.size(0)
                or calibration.weights.device != self._index.device
                or calibration.weights.dtype != self._index.dtype
            ):
                raise ValueError("incompatible calibration")
            self._transform = calibration.detached().weights

    @staticmethod
    def calibrate(samples: Tensor, responses: Tensor, *, penalty: float) -> Estimate:
        """Fit the directional response under one declared measurement protocol."""
        return ridge(samples, _unit(responses), penalty=penalty)

    @property
    def index_bytes(self) -> int:
        return self._index.nbytes + (0 if self._transform is None else self._transform.nbytes)

    def _similarity(self, query: Tensor) -> Tensor:
        expected = self._index.size(0) if self._transform is None else self._transform.size(0)
        if (
            not isinstance(query, Tensor) or query.layout != torch.strided or query.ndim != 2
            or query.shape[1] != expected or query.device != self._index.device
            or query.dtype != self._index.dtype
        ):
            raise ValueError("query disagrees with calibration")
        with torch.no_grad():
            projected = query if self._transform is None else query @ self._transform
            return _unit(projected) @ self._index

    def select(self, query: Tensor, count: int) -> Shortlist:
        """Return distinct candidates without running or reading their bodies."""
        if type(count) is not int or not 1 <= count <= len(self._names):
            raise ValueError("invalid requested count")
        with torch.no_grad():
            scores = self._similarity(query).amax(dim=0)
            # A stable total order resolves a boundary tie independently of topk kernels.
            positions = torch.argsort(scores, descending=True, stable=True)[:count]
            return Shortlist(
                tuple(self._names[i] for i in positions.tolist()), tuple(scores[positions].tolist())
            )

    @torch.no_grad()
    def assign(self, query: Tensor, *, per_query: int, budget: int) -> Assignment:
        """Allocate one distinct member per request with maximum total similarity.

        For q requests, an optimal allocation exists among the top q responses
        of each row. A lower-ranked member can be replaced by a free one from
        the top q. This method explicitly enumerates that bounded product.
        Alternatives draw from the top per_query. Distinct assignments with the
        same membership share one option. The exact optimum is always included.
        """
        if (
            not isinstance(query, Tensor) or query.ndim != 2
            or not 1 <= len(query) <= len(self._names) or type(per_query) is not int
            or not 1 <= per_query <= len(query) or type(budget) is not int or budget < 1
        ):
            raise ValueError("invalid allocation size or budget")
        q = len(query)
        work = 1
        for _ in range(q):
            work *= q
            if work > budget:
                raise ValueError("insufficient assignment budget")
        scores = self._similarity(query)
        top = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :q]
        grid = top.cpu().tolist()
        values = scores.gather(1, top).cpu().tolist()
        choices = {}
        leader = None
        for ranks in product(range(q), repeat=q):
            indices = tuple(grid[i][rank] for i, rank in enumerate(ranks))
            group = frozenset(indices)
            if len(group) != q:
                continue
            utility = tuple(values[i][rank] for i, rank in enumerate(ranks))
            candidate = (-math.fsum(utility), indices, utility)
            if leader is None or candidate < leader:
                leader = candidate
            if max(ranks) < per_query and (group not in choices or candidate < choices[group]):
                choices[group] = candidate
        if leader is None:
            raise RuntimeError("no injective assignment")
        choices[frozenset(leader[1])] = leader
        rows = tuple(
            Shortlist(tuple(self._names[i] for i in indices), utility)
            for _, indices, utility in sorted(choices.values())
        )
        return Assignment(rows, work)
