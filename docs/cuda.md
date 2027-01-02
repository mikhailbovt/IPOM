# Ordered scan on CUDA

`CudaScan` is an opt-in implementation of the same affine recurrence used by
[Kernel](stream.md). One device thread carries one coordinate of one sequence
in time order. The first derivative uses a reverse loop. Higher derivatives
use differentiable PyTorch operations. The Python, SQLite and application
layers retain their usual placement and checks.

The current profile is **Windows x64, PyTorch 2.9.1 with CUDA 12.8, NVIDIA
compute capability 12.0**. Other systems can use the ordinary PyTorch
scans. CPU import and installation require neither a CUDA driver nor NVRTC.
This backend compiles the bundled kernel in memory on each construction.
It does not install a compiler, fetch code or write a binary to the model.

## Open one module per device context

Use a trusted driver, Python environment and PyTorch installation. Record
the expected SHA-256 digests of `nvrtc64_120_0.dll` and
`nvrtc-builtins64_128.dll` in the torch library directory when provisioning
that environment. Supply those values as lower-case hexadecimal strings.
Do not take them from an input, journal or model. An intact file can still
be untrustworthy. Keep the libraries and their dependencies under the
operator's control.

The guide check runs the definition on CPU. Invoke it on the supported
device with the two digests from your deployment.

```python
import torch
from ipom import CudaScan, Kernel


def check_device(compiler_hash, builtins_hash):
    with CudaScan(nvrtc_sha256=compiler_hash, builtins_sha256=builtins_hash) as scan:
        model = Kernel(32, seed=1).cuda()
        x = torch.randn(4, 256, 32, device="cuda", requires_grad=True)
        y, state = model(x, scan=scan)
        with torch.no_grad():
            serial, expected = model(x, scan="unbound")
        torch.testing.assert_close(y, serial)
        torch.testing.assert_close(state, expected)
        (y.square().mean() + state.square().mean()).backward()
        return scan.report.copy(), scan.calls.copy()
```

Keep the context open through the last backward pass. Close waits for device
work and unloads the module. The current PyTorch stream is used for each
call. When passing tensors between streams, establish the usual stream
ordering before calling. The module records tensor lifetimes. Do not switch
devices or share a loaded module across processes.

## Scope

The interface accepts dense eager CUDA tensors in float32 or float64.
A noncontiguous argument can require a temporary copy. Inputs and outputs
are checked for finiteness. Those checks can synchronize with the host,
so measure latency on the actual workload. Empty time preserves the input
carry. Use the default scan for unsupported modes such as forward AD,
compilation of the surrounding graph, or mapped batches. A model with
low-precision projections still needs a supported accumulator type.
Record the compiler, flags, architecture, binary digest and PyTorch build
alongside latency results. Performance depends on active lanes, length,
memory traffic and the surrounding program.
