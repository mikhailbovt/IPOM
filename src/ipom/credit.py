"""Hard categorical actions and first-order credit from independent terminal observations."""

from math import isfinite

import torch
from torch import Tensor


def _scores(x: Tensor) -> None:
    if (
        not isinstance(x, Tensor)
        or x.layout != torch.strided
        or x.dtype not in (torch.float32, torch.float64)
        or x.ndim < 1
        or not x.numel()
        or x.shape[-1] < 2
        or not bool(torch.isfinite(x).all())
    ):
        raise ValueError("expected at least two finite action scores per decision")


@torch.no_grad()
def draw(logits: Tensor, uniform: Tensor) -> Tensor:
    """Choose one integer per row using an explicit uniform tape in [0, 1).

    The last dimension indexes the actions. Each input row requires a separate
    draw. Generate random numbers outside the policy to make exact replay easy.
    """
    _scores(logits)
    if (
        not isinstance(uniform, Tensor)
        or uniform.layout != torch.strided
        or uniform.dtype != logits.dtype
        or uniform.device != logits.device
        or uniform.shape != logits.shape[:-1]
        or uniform.requires_grad
        or not bool(((uniform >= 0) & (uniform < 1)).all())
    ):
        raise ValueError("expected a matching, detached tape in [0, 1)")
    # Calculate the boundaries in double precision and normalize by the actual
    # last partial sum so the rightmost boundary equals one even after rounding.
    sums = logits.double().softmax(-1).cumsum(-1)
    boundaries = sums[..., :-1] / sums[..., -1:]
    return (uniform.unsqueeze(-1) >= boundaries).sum(-1)


def terminal_credit(logits: Tensor, actions: Tensor, costs: Tensor) -> Tensor:
    """Return mean terminal cost with a first-order score-function gradient.

    Shapes are [samples, batch, time, actions], [samples, batch, time] and
    [samples, batch]. Samples must be independent on-policy realizations of
    each batch item. Recompute conditional logits along the actual history of
    each realization. Differentiable paths through the realized cost survive.
    """
    _scores(logits)
    if (
        logits.ndim != 4
        or logits.shape[0] < 2
        or not isinstance(actions, Tensor)
        or actions.layout != torch.strided
        or actions.dtype != torch.long
        or actions.shape != logits.shape[:-1]
        or actions.device != logits.device
        or not bool(((actions >= 0) & (actions < logits.shape[-1])).all())
        or not isinstance(costs, Tensor)
        or costs.layout != torch.strided
        or costs.shape != logits.shape[:2]
        or costs.device != logits.device
        or costs.dtype != logits.dtype
        or not bool(torch.isfinite(costs).all())
    ):
        raise ValueError("incompatible on-policy trajectories or terminal costs")
    selected = logits.log_softmax(-1).gather(-1, actions.unsqueeze(-1))
    log_path = selected.squeeze(-1).sum(-1)
    # Algebraically cost minus the mean of the *other* samples. No gradients
    # through the control variate or through the sampled integer decisions.
    n = costs.shape[0]
    with torch.no_grad():
        advantage = (costs - costs.mean(0)) * (n / (n - 1))
    result = (costs + advantage * (log_path - log_path.detach())).mean()
    if not bool(torch.isfinite(result)):
        raise ValueError("non-finite terminal estimate")
    return result


def expected_cost(logits: Tensor, costs: Tensor, *, entropy: float = 0.0) -> Tensor:
    """Mean cost minus entropy weight times mean entropy over a finite menu.

    Both inputs have shape [..., actions]. Supply a real cost for every
    alternative, including failures. Direct gradients through costs survive.
    """
    _scores(logits)
    if (
        not isinstance(costs, Tensor)
        or costs.layout != torch.strided
        or costs.shape != logits.shape
        or costs.device != logits.device
        or costs.dtype != logits.dtype
        or not bool(torch.isfinite(costs).all())
        or type(entropy) is not float
        or not isfinite(entropy)
        or entropy < 0
    ):
        raise ValueError("expected compatible costs and a nonnegative entropy weight")
    logp = logits.log_softmax(-1)
    prob = logp.exp()
    result = (prob * costs).sum(-1).mean()
    if entropy:
        # Opposite extremes of a finite dtype can give a log probability
        # of -infinity. Its probability and entropy contribution are zero.
        finite = torch.where(prob > 0, logp, 0.0)
        result = result + entropy * (prob * finite).sum(-1).mean()
    if not bool(torch.isfinite(result)):
        raise ValueError("non-finite expectation")
    return result
