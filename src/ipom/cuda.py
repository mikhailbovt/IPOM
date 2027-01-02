"""Opt-in ordered scan for a Windows CUDA 12.8 installation with compute capability 12.0."""

from __future__ import annotations

import ctypes as C
import os
import threading
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from .accelerator import NativeScan, _adjoint, _dense
from .core.scans import _validate, require_tensor

POINTER = C.c_void_p
CHAR = C.c_char_p
UINT = C.c_uint
ARGS = C.POINTER(POINTER)
STRINGS = C.POINTER(CHAR)
SOURCE = r"""
template<class V>
__device__ inline void recurrent(const V* a,const V* b,const V* h,V* y,int rows,int n,int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= rows*width) return;
    long long off=(long long)(i/width)*width*n+i%width;
    V state=h[i];
    for (int j=0;j<n;j++,off+=width) {
        state = a[off]*state+b[off];
        y[off]=state;
    }
}
template<class V>
__device__ inline void adjoint(const V* a,const V* h,const V* y,const V* dy,
                  V* da,V* db,V* dh,int rows,int n,int width) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= rows*width) return;
    long long off=(long long)(i/width)*width*n+i%width+(long long)(n-1)*width;
    V incoming=dy[off];
    for (int j=n-1;j>0;j--,off-=width) {
        da[off]=incoming*y[off-width];
        db[off]=incoming;
        incoming=dy[off-width]+a[off]*incoming;
    }
    da[off]=incoming*h[i];
    db[off]=incoming;
    dh[i]=incoming*a[off];
}
#define EXPOSE(V,tag) \
extern "C" __global__ void ipom_step_##tag(const V* a,const V* b,const V* h,V* y,int r,int n,int w) { \
  recurrent(a,b,h,y,r,n,w); } \
extern "C" __global__ void ipom_vjp_##tag(const V* a,const V* h,const V* y,const V* dy, \
 V* da,V* db,V* dh,int r,int n,int w) { adjoint(a,h,y,dy,da,db,dh,r,n,w); }
EXPOSE(float,f32)
EXPOSE(double,f64)
"""


def _expect(ok, what):
    if not ok:
        raise ValueError(what)


def _bind(lib, name, signature):
    fn = getattr(lib, name)
    fn.argtypes = signature
    fn.restype = C.c_int
    return fn


def _require(code, what):
    if code:
        raise RuntimeError(f"{what} failed ({code})")


def _compile_local(lib, arch):
    _expect(arch == (12, 0), "only sm_120 validated")
    path = lib / "nvrtc64_120_0.dll"
    nv = C.WinDLL(str(path.resolve(strict=True)))
    create = _bind(nv, "nvrtcCreateProgram", [ARGS, CHAR, CHAR, C.c_int, STRINGS, STRINGS])
    compile_ = _bind(nv, "nvrtcCompileProgram", [POINTER, C.c_int, STRINGS])
    destroy = _bind(nv, "nvrtcDestroyProgram", [ARGS])
    prog = POINTER()
    source = SOURCE.encode("ascii")
    flags = [b"--std=c++17", b"--gpu-architecture=sm_120", b"--fmad=false", b"--ftz=false"]
    _require(create(C.byref(prog), source, b"ipom.cu", 0, None, None), "create")

    def read(key):
        size = C.c_size_t()
        _require(
            _bind(nv, "nvrtcGet" + key + "Size", [POINTER, C.POINTER(C.c_size_t)])(
                prog, C.byref(size)
            ),
            key,
        )
        _expect(0 < size.value < 2**22, "length")
        text = C.create_string_buffer(size.value)
        _require(_bind(nv, "nvrtcGet" + key, [POINTER, POINTER])(prog, text), key)
        return text.raw

    try:
        error = compile_(prog, len(flags), (CHAR * len(flags))(*flags))
        if error:
            raise RuntimeError(read("ProgramLog").decode("utf8", errors="replace"))
        binary = read("CUBIN")
        return binary, dict(
            code=sha256(source).hexdigest(),
            binary=sha256(binary).hexdigest(),
            bytes=len(binary),
            flags=[v.decode() for v in flags],
        )
    finally:
        _require(destroy(C.byref(prog)), "destroy")


def _compiler(root: Path, nvrtc_sha256: str, builtins_sha256: str) -> Path:
    """Check both local toolchain files before loading NVRTC."""
    for name, digest in (
        ("nvrtc64_120_0.dll", nvrtc_sha256),
        ("nvrtc-builtins64_128.dll", builtins_sha256),
    ):
        path = root / name
        if not path.is_file() or path.resolve(strict=True).parent != root.resolve(strict=True):
            raise ValueError(f"expected {name} in the local PyTorch library directory")
        if type(digest) is not str or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected digest for {name}")
    return root


class CudaScan(NativeScan):
    """Compile the bundled recurrence in memory. Use as a context manager.

    Use a trusted local PyTorch distribution and CUDA driver. Supply the two
    expected SHA-256 values from the deployment record. Keep the instance open
    for all forward and backward operations. Own it in one process and device
    context. Each call uses the current PyTorch stream on that device.
    """

    def __init__(self, *, nvrtc_sha256: str, builtins_sha256: str):
        at = perf_counter()
        if os.name != "nt" or torch.version.cuda != "12.8" or not torch.cuda.is_available():
            raise RuntimeError("CudaScan requires Windows and a CUDA 12.8 build of PyTorch")
        lib = _compiler(
            Path(torch.__file__).resolve().parent / "lib", nvrtc_sha256, builtins_sha256
        )
        self._guard = threading.RLock()
        self._pid = os.getpid()
        self.device = torch.cuda.current_device()
        torch.cuda.init()
        torch.cuda.synchronize()
        self.driver = C.WinDLL("nvcuda.dll", winmode=0x800)
        self.get_ctx = _bind(self.driver, "cuCtxGetCurrent", [ARGS])
        self.ctx = self._context()
        self.module = POINTER()
        binary, self.report = _compile_local(lib, torch.cuda.get_device_capability(self.device))
        self.digest = self.report["binary"]
        self.launch = _bind(
            self.driver, "cuLaunchKernel", [POINTER] + [UINT] * 7 + [POINTER, ARGS, ARGS]
        )
        self.free = _bind(self.driver, "cuModuleUnload", [POINTER])
        load = _bind(self.driver, "cuModuleLoadData", [ARGS, POINTER])
        _require(load(C.byref(self.module), C.create_string_buffer(binary)), "load")
        self.calls = dict(step=0, vjp=0)
        self.ops = {}
        lookup = _bind(self.driver, "cuModuleGetFunction", [ARGS, POINTER, CHAR])
        try:
            for kind in self.calls:
                for dtype, name in ((torch.float32, "f32"), (torch.float64, "f64")):
                    h = POINTER()
                    _require(
                        lookup(C.byref(h), self.module, f"ipom_{kind}_{name}".encode("ascii")),
                        "resolve",
                    )
                    self.ops[kind, dtype] = h
        except BaseException:
            self.close()
            raise
        self.report.update(start_s=perf_counter() - at)

    def __enter__(self) -> CudaScan:
        self._active()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _active(self) -> None:
        if (
            os.getpid() != self._pid
            or not self.module.value
            or torch.cuda.current_device() != self.device
            or self._context() != self.ctx
        ):
            raise RuntimeError("wrong scan lifetime, process or CUDA context")

    def _context(self):
        cur = POINTER()
        _require(self.get_ctx(C.byref(cur)), "current context")
        _expect(cur.value, "missing CUDA context")
        return cur.value

    def close(self) -> None:
        """Wait for this device, then unload. Safe to repeat after a successful close."""
        with self._guard:
            if self.module.value:
                self._active()
                torch.cuda.synchronize(self.device)
                _require(self.free(self.module), "unload")
                self.module = POINTER()
                self.ops.clear()

    def _issue(self, kind, *tensors):
        with self._guard:
            self._active()
            self._launch(kind, *tensors)

    def _launch(self, kind, *tensors):
        a = tensors[0]
        _expect(
            a.ndim == 3 and kind in self.calls and len(tensors) == (4 if kind == "step" else 7),
            "launch signature",
        )
        n, t, w = a.shape
        _expect(
            0 < n * w < 2**31 - 128
            and 0 < t < 2**31
            and a.numel() < 2**61
            and a.dtype in (torch.float32, torch.float64),
            "launch bounds",
        )
        stream = torch.cuda.current_stream(self.device)
        sizes = {2} if kind == "step" else {1, 6}
        for i, v in enumerate(tensors):
            _expect(
                type(v) in (torch.Tensor, torch.nn.Parameter)
                and not v.is_nested
                and v.layout == torch.strided
                and v.dtype == a.dtype
                and v.device.type == "cuda"
                and v.device.index == self.device
                and v.is_contiguous()
                and not v.is_neg()
                and tuple(v.shape) == ((n, w) if i in sizes else (n, t, w)),
                "launch storage",
            )
            v.record_stream(stream)
        args = [POINTER(x.data_ptr()) for x in tensors] + [C.c_int(q) for q in (n, t, w)]
        table = (POINTER * len(args))(*(C.addressof(v) for v in args))
        _require(
            self.launch(
                self.ops[kind, a.dtype],
                (n * w + 127) // 128,
                1,
                1,
                128,
                1,
                1,
                0,
                stream.cuda_stream,
                table,
                None,
            ),
            kind,
        )
        self.calls[kind] += 1

    def __call__(
        self, a: torch.Tensor, b: torch.Tensor, initial: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._active()
        _expect(
            all(
                type(v) in (torch.Tensor, torch.nn.Parameter)
                and not v.is_nested
                and v.layout == torch.strided
                and v.device.type == "cuda"
                and v.device.index == self.device
                for v in (a, b, initial)
            ),
            "device tensors",
        )
        _validate(a, b, initial)
        if a.shape[1] == 0:
            return a.new_empty(a.shape), initial
        _expect(a.numel(), "empty batch or width")
        y = _Roll.apply(self, a, b, initial)
        require_tensor(y, tuple(a.shape), like=a, name="scan result")
        return y, y[:, -1]


class _Roll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, a, b, h):
        y = torch.empty(a.shape, dtype=a.dtype, device=a.device)
        owner._issue("step", _dense(a), _dense(b), _dense(h), y)
        ctx.save_for_backward(a, h, y)
        ctx.owner = owner
        return y

    @staticmethod
    def backward(ctx, dy):
        a, h, y = ctx.saved_tensors
        ctx.owner._active()
        if torch.is_grad_enabled():
            return (None, *_adjoint(a, h, y, dy))
        da, db, dh = (torch.empty(v.shape, device=v.device, dtype=v.dtype) for v in (a, a, h))
        ctx.owner._issue("vjp", _dense(a), _dense(h), y, _dense(dy), da, db, dh)
        return None, da, db, dh
