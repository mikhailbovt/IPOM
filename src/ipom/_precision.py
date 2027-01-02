"""Request-local lifetime for a widened, frozen streaming kernel."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident

import torch
from torch import Tensor, nn


def _stamp(weights: nn.ParameterDict) -> tuple:
    return tuple(
        (name, id(param), param._version, param.data_ptr(), param.dtype, param.device,
         param.shape, param.stride(), param.requires_grad)
        for name, param in weights.items()
    )


class _Working:
    def __init__(self, module: nn.Module, weights: nn.ParameterDict) -> None:
        if torch.is_grad_enabled() or module.training:
            raise RuntimeError("promotion requires evaluation and disabled gradients")
        if any(p.requires_grad or p.dtype != torch.float32 or p.is_inference() for p in weights.values()):
            raise ValueError("expected frozen, versioned float32 parameters")
        self.owner = get_ident()
        self.module = module
        self.original = weights
        self.stamp = _stamp(weights)
        self.references = tuple((p, p._version) for p in weights.values())
        self.wide = {name: p.to(dtype=torch.float64) for name, p in weights.items()}

    def borrow(self, dtype: torch.dtype) -> dict[str, Tensor]:
        if (
            dtype != torch.float64 or torch.is_grad_enabled() or self.module.training
            or self.original is not self.module.weights
            or any(p._version != v or p.requires_grad for p, v in self.references)
        ):
            raise RuntimeError("incompatible or changed kernel during promotion")
        return self.wide

    def check(self) -> None:
        if (
            self.original is not self.module.weights or self.module.training
            or self.stamp != _stamp(self.original)
        ):
            raise RuntimeError("kernel changed during promotion, discard the request")

    def close(self) -> None:
        # A copied context can outlive the lexical scope. Release every tensor.
        self.wide.clear()
        self.references = ()
        self.module = None
        self.original = None


_current: ContextVar[_Working | None] = ContextVar("ipom_kernel_precision", default=None)


def working(module: nn.Module, dtype: torch.dtype) -> dict[str, Tensor] | None:
    view = _current.get()
    if view is None or view.module is not module or view.owner != get_ident():
        return None
    return view.borrow(dtype)


@contextmanager
def promotion(module: nn.Module, weights: nn.ParameterDict) -> Iterator[None]:
    previous = _current.get()
    if previous is not None and previous.module is not None and previous.owner == get_ident():
        raise RuntimeError("finish the previous precision scope first")
    view = _Working(module, weights)
    token = _current.set(view)
    try:
        view.check()
        yield
        view.check()
    finally:
        _current.reset(token)
        view.close()
