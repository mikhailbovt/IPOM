"""Two independently ordered implementations of diagonal affine composition."""

import torch
from torch import Tensor


def require_tensor(value: Tensor, shape: tuple[int, ...], *, like: Tensor, name: str) -> None:
    if not isinstance(value, Tensor) or tuple(value.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if value.dtype != like.dtype or value.device != like.device:
        raise ValueError(f"{name} dtype/device must match {like.dtype}/{like.device}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _validate(a: Tensor, b: Tensor, initial: Tensor) -> None:
    if not isinstance(a, Tensor) or a.ndim != 3 or a.dtype not in (torch.float32, torch.float64):
        raise ValueError("affine coefficients must be float32/float64 [batch, time, width]")
    require_tensor(a, tuple(a.shape), like=a, name="a")
    require_tensor(b, tuple(a.shape), like=a, name="b")
    require_tensor(initial, (a.shape[0], a.shape[2]), like=a, name="initial")


def affine_scan_serial(a: Tensor, b: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
    """Reference recurrence, inclusive states and final state (also for time=0)."""
    _validate(a, b, initial)
    state = initial
    values = []
    for index in range(a.shape[1]):
        state = a[:, index] * state + b[:, index]
        values.append(state)
    states = torch.stack(values, dim=1) if values else a.new_empty(a.shape)
    require_tensor(states, tuple(a.shape), like=a, name="scan result")
    return states, state


def affine_scan_associative(a: Tensor, b: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
    """Inclusive Hillis-Steele scan of (A2*A1, B2+A2*B1), without in-place edits.

    O(log time) composition depth and O(time log time) work. The implementation uses
    ordinary PyTorch tensor operations.
    """
    _validate(a, b, initial)
    if a.shape[1] == 0:
        return a.new_empty(a.shape), initial
    composed_a, composed_b = a, b
    distance = 1
    while distance < a.shape[1]:
        composed_a, composed_b = (
            torch.cat(
                (composed_a[:, :distance], composed_a[:, distance:] * composed_a[:, :-distance]),
                dim=1,
            ),
            torch.cat(
                (
                    composed_b[:, :distance],
                    composed_b[:, distance:] + composed_a[:, distance:] * composed_b[:, :-distance],
                ),
                dim=1,
            ),
        )
        distance *= 2
    states = composed_a * initial.unsqueeze(1) + composed_b
    require_tensor(states, tuple(a.shape), like=a, name="scan result")
    return states, states[:, -1]
