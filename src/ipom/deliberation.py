"""Bounded inference over a private batch, with an explicit incomplete result."""

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch import Tensor


class Deliberation(NamedTuple):
    """Terminal action or -1, calls to advance, last private state and the decision tape."""

    answer: Tensor
    advances: Tensor
    state: Tensor
    actions: Tensor

    @property
    def complete(self) -> Tensor:
        return self.answer >= 0


Step = Callable[[Tensor, Tensor, int], Tensor]


def _valid(x: Tensor) -> bool:
    return (
        isinstance(x, Tensor) and x.layout == torch.strided and not x.is_meta
        and x.is_floating_point() and x.ndim == 2 and x.numel() > 0
        and bool(torch.isfinite(x).all())
    )


@torch.no_grad()
def run_bounded(
    initial: Tensor, decide: Step, advance: Step, *, limit: int | Tensor
) -> Deliberation:
    """Greedy evaluation on live lanes. The last action requests an advance.

    Both callbacks receive (original row indices, compact state, zero-based round).
    They should be pure, independent across lanes and safe to call on a subset.
    Decide returns [live, actions] scores. Advance runs only for granted requests
    and returns [granted, width] replacement states. Limits count advances, so
    zero allows one decision. A denied request returns -1 with no extra read.
    """
    if not _valid(initial) or not callable(decide) or not callable(advance):
        raise ValueError("expected a finite [batch, width] state and two callbacks")
    n = len(initial)
    device = initial.device
    if type(limit) is int and 0 <= limit <= torch.iinfo(torch.long).max:
        budget = torch.full((n,), limit, device=device, dtype=torch.long)
    elif (
        isinstance(limit, Tensor) and limit.layout == torch.strided
        and limit.dtype == torch.long and limit.device == device
        and limit.shape == (n,) and bool((limit >= 0).all())
    ):
        budget = limit.clone()
    else:
        raise ValueError("expected a nonnegative integer or one int64 limit per row")
    state = initial.detach().clone()
    answer = torch.full_like(budget, -1)
    advances = torch.zeros_like(budget)
    live = torch.arange(n, device=device)
    width = None
    tape = []
    while live.numel():
        t = len(tape)
        scores = decide(live.clone(), state.index_select(0, live), t)
        if (
            not _valid(scores) or scores.device != device or len(scores) != len(live)
            or scores.size(1) < 2 or (width is not None and scores.size(1) != width)
        ):
            raise ValueError("invalid decision scores or changed action set")
        width = scores.size(1)
        action = scores.argmax(-1)
        column = torch.full_like(answer, -1)
        column[live] = action
        tape.append(column)
        stop = action != width - 1
        answer[live[stop]] = action[stop]
        live = live[~stop & (budget[live] > t)]
        if live.numel():
            update = advance(live.clone(), state.index_select(0, live), t)
            if (
                not _valid(update) or update.shape != (len(live), state.size(1))
                or update.device != device or update.dtype != state.dtype
            ):
                raise ValueError("invalid continuation state")
            state[live] = update
            advances[live] += 1
    return Deliberation(answer, advances, state, torch.stack(tape, 1))
