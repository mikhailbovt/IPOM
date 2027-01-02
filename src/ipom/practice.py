"""Distribute a bounded number of observations over regional training proposals."""
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from .workspace import check_name


@dataclass(frozen=True)
class Allocation:
    """Use exactly the indicated prefix of each regional plan, in the same order."""

    counts: tuple[tuple[str, int], ...]
    spent: int
    before: float
    after: float


def allocate_practice(
    curves: Mapping[str, Tensor], *, budget: int, costs: Mapping[str, int] | None = None
) -> Allocation:
    """Minimize total estimated risk over affordable regional plan prefixes.

    Each [lanes, prefixes] table includes column zero for no intervention.
    A single schedule is shared across lanes. Values must be comparable and
    additive across regions. This is a discrete, detached planning decision.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if not isinstance(curves, Mapping) or not curves:
        raise ValueError("supply at least one risk curve")
    for name in curves:
        check_name(name)
    names = sorted(curves)
    if costs is None:
        costs = dict.fromkeys(names, 1)
    if not isinstance(costs, Mapping) or set(costs) != set(names):
        raise ValueError("price every supplied region")
    # For each reachable cost retain the lowest sum and a deterministic witness.
    frontier = {0: (0., ())}
    batch = None
    for name in names:
        c, t = costs[name], curves[name]
        if type(c) is not int or c <= 0:
            raise ValueError("each observation must have a positive integer price")
        if (
            not isinstance(t, Tensor) or t.layout != torch.strided or t.is_nested
            or t.dtype not in (torch.float32, torch.float64) or t.ndim != 2 or not t.numel()
            or t.device.type == "meta" or (batch is not None and len(t) != batch)
        ):
            raise ValueError("expected nonempty floating curves with a common lane count")
        batch = len(t)
        values = t.detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
            raise ValueError("risk must be finite and nonnegative")
        risks = values.sum(dim=0).tolist()
        following = {}
        for paid, (value, previous) in frontier.items():
            for k in range(min(len(risks), (budget - paid) // c + 1)):
                spent = paid + k * c
                candidate = (value + risks[k], (*previous, k))
                if not math.isfinite(candidate[0]):
                    raise FloatingPointError("unrepresentable aggregate risk")
                if spent not in following or candidate < following[spent]:
                    following[spent] = candidate
        frontier = following
    cost = min(frontier, key=lambda i: (frontier[i][0], i))
    after, counts = frontier[cost]
    return Allocation(tuple(zip(names, counts, strict=True)), cost, frontier[0][0], after)
