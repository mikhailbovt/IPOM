"""A window segment computed from its live vectors without intermediate maps."""

import torch
from torch import Tensor


def _terms(decay: float, rate: float, pairs: tuple[Tensor, ...]):
    keys = torch.stack(pairs[::2], dim=1)
    values = torch.stack(pairs[1::2], dim=1)
    count = keys.size(1)
    i = torch.arange(count, device=keys.device)
    powers = keys.new_tensor(decay).pow(i)
    lag = i[:, None] - i[None, :] - 1
    weights = rate * torch.where(lag >= 0, powers[lag.clamp_min(0)], 0.0)
    lower = weights * keys.bmm(keys.mT)
    # Only the strict lower triangle is stored. The diagonal is implicitly one.
    start = powers[:, None]
    end = start.flip(0)
    z = torch.linalg.solve_triangular(lower.mT, end * keys, upper=True, unitriangular=True)
    return keys, values, start, end, weights, lower, z


class _Segment(torch.autograd.Function):
    """Adjoint for a complete segment. Keep references to the original pairs only."""

    @staticmethod
    def forward(ctx, decay: float, rate: float, *pairs: Tensor):
        ctx.save_for_backward(*pairs)
        ctx.decay, ctx.rate = decay, rate
        k, v, start, _, _, _, z = _terms(decay, rate, pairs)
        eye = torch.eye(k.size(-1), dtype=k.dtype, device=k.device)
        right = decay ** k.size(1) * eye - rate * (start * k).mT.bmm(z)
        shift = rate * v.mT.bmm(z)
        return right, shift

    @staticmethod
    def backward(ctx, grad_right: Tensor, grad_shift: Tensor):
        rate = ctx.rate
        with torch.autocast("cpu", enabled=False):
            k, v, start, end, weights, lower, z = _terms(ctx.decay, rate, ctx.saved_tensors)
            dz = rate * (v.bmm(grad_shift) - (start * k).bmm(grad_right))
            adjoint = torch.linalg.solve_triangular(
                lower, dz, upper=False, unitriangular=True
            )
            # The solve used lower.T, so transpose its adjoint before masking.
            dot = -weights * z.bmm(adjoint.mT)
            dk = (dot + dot.mT).bmm(k) + end * adjoint - rate * start * z.bmm(grad_right.mT)
            dv = rate * z.bmm(grad_shift.mT)
            pairs = zip(dk.unbind(1), dv.unbind(1), strict=True)
            return None, None, *(part for pair in pairs for part in pair)


def segment(decay: float, rate: float, entries: list[list]) -> tuple[Tensor, Tensor]:
    """Rows have already been checked. Call with a nonempty set in arrival order."""
    pairs = (part for row in entries for part in row[3:])
    return _Segment.apply(decay, rate, *pairs)
