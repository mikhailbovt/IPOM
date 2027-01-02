"""Small, explicit fast associations for a finite orthogonal key space."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from .associative import delta_update


@dataclass(frozen=True, eq=False)
class KeyMemory:
    """A functional delta memory with explicit absence and a finite write budget.

    Codes are orthogonal. Different labels assigned the same code will collide.
    A partial update of a new key interpolates from the all-zero prior.
    """

    matrix: Tensor
    present: Tensor
    remaining: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.matrix, Tensor)
            or not isinstance(self.present, Tensor)
            or self.matrix.ndim != 2
            or not all(1 <= n <= 64 for n in self.matrix.shape)
            or self.matrix.dtype not in (torch.float32, torch.float64)
            or self.matrix.layout != torch.strided
            or self.present.layout != torch.strided
            or self.present.shape != (self.matrix.size(1),)
            or self.present.dtype != torch.bool
            or self.present.device != self.matrix.device
            or type(self.remaining) is not int
            or self.remaining < 0
            or not bool(torch.isfinite(self.matrix).all())
            or bool((self.matrix.abs() > 1).any())
            or bool((self.matrix[:, ~self.present] != 0).any())
        ):
            raise ValueError("invalid memory state")

    @classmethod
    def empty(
        cls,
        keys: int,
        width: int,
        *,
        writes: int,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> "KeyMemory":
        if any(type(n) is not int or not 1 <= n <= 64 for n in (keys, width)):
            raise ValueError("expected key and value dimensions in [1, 64]")
        return cls(
            torch.zeros(width, keys, dtype=dtype, device=device),
            torch.zeros(keys, dtype=torch.bool, device=device),
            writes,
        )

    def _codes(self, labels: Tensor) -> Tensor:
        n = self.matrix.size(1)
        if (
            not isinstance(labels, Tensor)
            or labels.dtype != torch.int64
            or labels.device != self.matrix.device
            or labels.ndim != 1
            or not labels.numel()
            or bool(((labels < 0) | (labels >= n)).any())
        ):
            raise ValueError("expected nonempty integer label vector")
        return one_hot(labels, n).to(self.matrix.dtype)

    def update(self, label: int, value: Tensor, *, rate: float = 1.0) -> "KeyMemory":
        if not self.remaining:
            raise RuntimeError("write budget exhausted")
        if type(label) is not int or type(rate) is not float or not 0 < rate <= 1:
            raise ValueError("expected an integer key and a rate in (0, 1]")
        if not isinstance(value, Tensor) or value.shape != (self.matrix.size(0),):
            raise ValueError("expected a value vector")
        code = self._codes(torch.tensor([label], device=self.matrix.device))
        updated = delta_update(self.matrix[None], code, value[None], alpha=0.0, eta=rate)[0]
        present = self.present.clone()
        present[label] = True
        return KeyMemory(updated, present, self.remaining - 1)

    def read(self, labels: Tensor) -> Tensor:
        patterns = self._codes(labels)
        if not bool(self.present[labels].all()):
            raise KeyError("no observation for a requested label")
        return patterns @ self.matrix.T
