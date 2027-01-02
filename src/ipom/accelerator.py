"""Optional ordered CPU scan. Importing this module never builds or loads native code."""

import ctypes
import os
import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor, nn

from .core.scans import _validate, require_tensor


@dataclass(frozen=True)
class Build:
    library: Path
    digest: str
    source: str
    compiler: str
    flags: tuple[str, ...]


def build_scan(directory: Path, *, compiler: Path, expected: str) -> Build:
    """Build in a new private directory with a trusted, explicitly pinned GNU compiler.

    The caller controls the toolchain, environment and build location. Build once
    outside the training loop. Never take build paths or hashes from a checkpoint.
    """
    if not directory.is_absolute() or not compiler.is_absolute():
        raise ValueError("use absolute paths")
    source = Path(__file__).with_name("affine.cpp").resolve(strict=True)
    compiler = compiler.resolve(strict=True)
    if sha256(compiler.read_bytes()).hexdigest() != expected:
        raise ValueError("compiler digest mismatch")
    directory.mkdir(mode=0o700, exist_ok=False)
    folder = directory.resolve(strict=True)
    windows = os.name == "nt"
    library = folder / ("ipom_scan.dll" if windows else "ipom_scan.so")
    platform_flags = ("-static", "-s", "-Wl,--no-insert-timestamp") if windows else ("-fPIC",)
    flags = ("-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-shared", *platform_flags)
    subprocess.run(
        [compiler, *flags, source, "-o", library.name],
        cwd=folder,
        env={**os.environ, "TMP": str(folder), "TEMP": str(folder), "TMPDIR": str(folder)},
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=120,
        check=True,
    )
    return Build(
        library, sha256(library.read_bytes()).hexdigest(), sha256(source.read_bytes()).hexdigest(),
        expected, flags,
    )


def _typed_buffers(*values: Tensor) -> None:
    if any(
        type(v) not in (Tensor, nn.Parameter)
        or v.device.type != "cpu"
        or v.is_nested
        or v.layout != torch.strided
        or v.dtype not in (torch.float32, torch.float64)
        for v in values
    ):
        raise ValueError("expected dense CPU float32 or float64 tensors")


def _dense(v: Tensor) -> Tensor:
    return v.resolve_neg().contiguous()


def _adjoint(a: Tensor, h: Tensor, y: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    # Higher derivatives must keep both the coefficient path and the saved output path.
    gates = a.unbind(1)
    arrivals = dy.unbind(1)
    backward = [arrivals[-1]]
    for i in range(len(gates) - 1, 0, -1):
        backward.append(arrivals[i - 1] + gates[i] * backward[-1])
    db = torch.stack(backward[::-1], dim=1)
    return db * torch.cat((h[:, None], y[:, :-1]), dim=1), db, gates[0] * backward[-1]


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, a, b, h):
        av, bv, hv = _dense(a), _dense(b), _dense(h)
        y = torch.empty_like(av)
        backend._apply[a.dtype](av.data_ptr(), bv.data_ptr(), hv.data_ptr(), y.data_ptr(), *a.shape)
        ctx.save_for_backward(a, h, y)
        ctx.backend = backend
        return y

    @staticmethod
    def backward(ctx, dy):
        a, h, y = ctx.saved_tensors
        if torch.is_grad_enabled():
            return (None, *_adjoint(a, h, y, dy))
        _typed_buffers(dy)
        if dy.dtype != a.dtype or dy.shape != y.shape:
            raise ValueError("invalid adjoint")
        av, hv, response = _dense(a), _dense(h), _dense(dy)
        da, db, dh = torch.empty_like(av), torch.empty_like(av), torch.empty_like(hv)
        ctx.backend._grad[a.dtype](
            av.data_ptr(), hv.data_ptr(), y.data_ptr(), response.data_ptr(),
            da.data_ptr(), db.data_ptr(), dh.data_ptr(), *a.shape,
        )
        return None, da, db, dh


class NativeScan:
    """Explicitly load a caller-owned CPU library in a trusted private directory.

    The digest checks identity, not trust. The library has process privileges.
    Do not obtain the path or expected digest from untrusted input.
    """

    def __init__(self, library: Path, *, expected: str) -> None:
        if not library.is_absolute():
            raise ValueError("use an absolute library path")
        path = library.resolve(strict=True)
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("library digest mismatch")
        self.digest = expected
        self._library = ctypes.CDLL(str(path))
        abi = self._library.ipom_scan_abi
        abi.argtypes, abi.restype = [], ctypes.c_uint32
        if abi() != 1:
            raise ValueError("unknown CPU scan ABI")
        self._apply, self._grad = {}, {}
        for dtype, bits in ((torch.float32, 32), (torch.float64, 64)):
            for methods, name, count in ((self._apply, "apply", 4), (self._grad, "grad", 7)):
                function = getattr(self._library, f"ipom_{name}_{bits}")
                function.argtypes = [ctypes.c_void_p] * count + [ctypes.c_size_t] * 3
                function.restype = None
                methods[dtype] = function

    def __call__(self, a: Tensor, b: Tensor, initial: Tensor) -> tuple[Tensor, Tensor]:
        _typed_buffers(a, b, initial)
        _validate(a, b, initial)
        if not a.shape[1]:
            return a.new_empty(a.shape), initial
        if not a.numel():
            raise ValueError("nonempty batch and width required")
        states = _Scan.apply(self, a, b, initial)
        require_tensor(states, tuple(a.shape), like=a, name="scan result")
        return states, states[:, -1]
