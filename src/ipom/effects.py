"""Linear effects on paired counterfactual branches."""

import torch
from torch import Tensor, nn


class Pairs:
    """A private one-byte code per object, shared across panels and branches.

    The two indices are ordered. Branch gains are separate, so the caller can
    reverse or attenuate an intervention without touching the pairing.
    """

    __slots__ = ("_actions", "_code")

    def __init__(self, actions: int, indices: Tensor) -> None:
        if type(actions) is not int or not 2 <= actions <= 16:
            raise ValueError("expected two to sixteen actions")
        if (
            not isinstance(indices, Tensor)
            or indices.dtype not in (torch.int32, torch.int64)
            or indices.ndim != 2
            or not len(indices)
            or indices.size(1) != 2
            or indices.layout != torch.strided
        ):
            raise ValueError("expected nonempty integer pairs")
        i, j = indices.unbind(1)
        if bool(((i == j) | (indices < 0).any(1) | (indices >= actions).any(1)).any()):
            raise ValueError("each pair must name two different actions in the bank")
        self._code = (i * actions + j).to(torch.uint8)
        self._actions = actions

    @property
    def actions(self) -> int:
        return self._actions

    def __len__(self) -> int:
        return len(self._code)

    def encode(self) -> Tensor:
        """Return a copy suitable for storage with the action count."""
        return self._code.clone()

    @classmethod
    def decode(cls, actions: int, data: Tensor) -> "Pairs":
        if (
            type(actions) is not int
            or not 2 <= actions <= 16
            or not isinstance(data, Tensor)
            or data.dtype != torch.uint8
            or data.ndim != 1
        ):
            raise ValueError("invalid pair format")
        code = data.long()
        return cls(actions, torch.stack((code // actions, code % actions), dim=1))

    def indices(self) -> tuple[Tensor, Tensor]:
        code = self._code.long()
        return code // self.actions, code % self.actions


class DifferenceBank(nn.Module):
    """Trainable [panels, actions, width] operators with no per-object weights.

    Input features have shape [panels, branches, objects, width]. Each object
    selects an ordered pair. Its gain can vary across branches. Outputs have
    shape [panels, branches, objects]. Validate data values at ingress.
    """

    def __init__(self, rows: Tensor) -> None:
        super().__init__()
        if (
            not isinstance(rows, Tensor)
            or rows.ndim != 3
            or not rows.numel()
            or rows.layout != torch.strided
            or rows.dtype not in (torch.float32, torch.float64)
            or not 2 <= rows.size(1) <= 16
            or not bool(torch.isfinite(rows).all())
        ):
            raise ValueError("invalid operator bank")
        self.rows = nn.Parameter(rows.detach().clone().contiguous())

    def forward(self, features: Tensor, pairs: Pairs, gains: Tensor) -> Tensor:
        p, m, d = self.rows.shape
        if (
            not isinstance(pairs, Pairs)
            or pairs.actions != m
            or not isinstance(gains, Tensor)
            or gains.ndim != 2
            or not gains.size(0)
            or gains.size(1) != len(pairs)
            or not isinstance(features, Tensor)
            or features.shape != (p, *gains.shape, d)
            or features.dtype != self.rows.dtype
            or gains.dtype != self.rows.dtype
            or features.device != self.rows.device
            or gains.device != self.rows.device
            or pairs._code.device != self.rows.device
        ):
            raise ValueError("incompatible effects, branches or pair codes")
        i, j = pairs.indices()
        values = torch.bmm(features.flatten(1, 2), self.rows.transpose(1, 2))
        values = values.view(p, *gains.shape, m)

        def read(index: Tensor) -> Tensor:
            return values.gather(-1, index.view(1, 1, -1, 1).expand(p, gains.size(0), -1, 1)).squeeze(-1)

        return gains * (read(i) - read(j))
