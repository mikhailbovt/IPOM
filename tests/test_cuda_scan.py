"""Device-independent checks for the optional CUDA bridge."""

from hashlib import sha256

import pytest
import torch

from ipom import CudaScan
from ipom.cuda import _compiler


def test_compiler_identity(tmp_path):
    compiler = tmp_path / "nvrtc64_120_0.dll"
    builtins = tmp_path / "nvrtc-builtins64_128.dll"
    a, b = (sha256(data).hexdigest() for data in (b"one", b"two"))
    with pytest.raises(ValueError, match="local PyTorch"):
        _compiler(tmp_path, a, b)
    compiler.write_bytes(b"one")
    builtins.write_bytes(b"two")
    for x, y in ((a, a), (b, b), (b, a), (True, b)):
        with pytest.raises(ValueError, match="digest"):
            _compiler(tmp_path, x, y)
    assert _compiler(tmp_path, a, b) == tmp_path


def test_no_implicit_device(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(RuntimeError, match=r"CUDA 12\.8"):
        CudaScan(nvrtc_sha256="0" * 64, builtins_sha256="0" * 64)
