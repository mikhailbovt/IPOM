# Deploy a system

An application can keep its own trained parameters, access rules and choice of regions
outside the library. A `SystemImage` is the immutable part of one release. It can start
many personal sessions. Each session owns a separate kernel instance, shared by the
regions that are entitled to it.

Run `python examples/deployment.py` after installation. [The example](../examples/deployment.py)
builds two estimators, gives each private recurrent state and changes a single gain.
It prints the affected region and checks that the other output stays bitwise identical.
The seed initializes a small operator for the example. It has no predictive significance.

For a complete manifest, [run the three applications](reproduction.md).
The line writes its binary manifest alongside the individual component
payloads. Compare it with the readable inventory in the result directory.

## Build

1. Put a [Kernel](stream.md) into `Package.kernel(model, version)`. Each deployment
   has one named `kernel`. For a trained operator, use `Kernel.from_tensors(weights)`.
   A [regional stack](stack.md) also works. To keep its exact coefficients in an
   external, verified [layer store](storage.md), pass `store=layers`. Supply that
   same capability alongside the drivers for each execution or learning call.
2. Define the [typed inputs, outputs and legal bindings](session.md). A `Region`
   declares logical roles. An `Access` declaration governs a concrete address.
   Schema equality includes the quantity, width, unit, frame, revision and dtype.
   Multiple roles of one type can alias at read time. Writes must be distinct.
3. Register the local factory with `Driver.bind(name, reviewed_bytes, factory)`.
   Make a regional package using `driver.package(region, parameters, assets=(... ,))`.
   Use `Package.create` for a bridge, codec, operator, index, training snapshot or other
   asset. Its implementation label is metadata for the host. Each factory must check
   its own data layout and feature compatibility before returning a pure handler.
4. Call `SystemImage.create(name, revision, packages, ports, policy=...)`. Its
   `RuntimePolicy` bounds batch size and the activated dependency closure. The host
   selects calls explicitly. Only the requested handlers run. Their hard regional
   dependencies must be active and count against capacity.
5. Save with `image.write(fresh_directory)`. Keep the **returned digest** in a
   trusted release record. The directory contains `manifest.ipom` and one block per
   distinct payload digest. A failed write can leave an incomplete directory. Use a
   new destination for the next attempt. Publication requires a separate transaction.

## Open and execute

```python
# Application fragment. Supply the host objects described on this page.
image = SystemImage.load(path, expected=approved_digest)
session = image.session("operator", [driver], batch=1)
```

The loader checks the exact inventory, names, lengths, contents, runtime declaration,
embedded layout, any external descriptor and dependency graph. External
coefficients are checked on each materialization before any factory is invoked.
The loader never imports code from image blocks. Installation resolves **all** requested factories against the host's explicit registry before
invoking the first one. A factory receives a `RegionContext` with its specification,
effective identity, parameters, transitive assets and possibly the kernel. A dependency
on a different *region* grants no access to that region's state, assets or kernel.
Inputs travel through the [workspace](session.md). For a fresh life, the caller
vouches for all package support identifiers when opening the session.

## How far does an edit travel?

| Identifier | Includes | Typical use |
| --- | --- | --- |
| `image.digest` | Whole manifest, application name, release revision and all payload digests | Approve one exact deployment |
| `manifest.identities()[name]` | Local component, implementation, effective dependencies, runtime and applicable rights | Decide which consumers require review |
| `session.versions()` | Effective identities of currently installed regions | Trace an answer to its producing mechanisms |
| `session.revision` | A local sequence of accepted changes | Reject stale proposals within the life |

`manifest.affected(other)` compares components across releases of one application.
Adding a reader to a port changes that port's declaration for **all** parties using
the address. A new region with separate addresses leaves unrelated identities alone.
A release label can change without changing any component. A data edit with an
unchanged label still changes the component identity. Loading a new image starts a
fresh life. It cannot, by itself, promote old predictions or migrate private state.

## Trust and cost

- Keep implementation bytes, their callable and dependencies under the control of the
  host. Bind the reviewed bundle, including helper code used by the factory. Python
  cannot prove a callable corresponds to the bytes given to `Driver.bind`. All local
  handlers are trusted to avoid side effects, including mutation of the shared model.
- Pin the digest independently of the directory. Use a stable directory under host
  control. The image check covers data integrity. Authentication, confidentiality,
  hostile local code, concurrent filesystem replacement and package distribution are
  outside this API.
- The format pins the engine's Python and C++ sources, Python and PyTorch versions,
  OS family, machine type, CPU device and byte order. Lock the remaining environment,
  deterministic settings and thread count when measuring reproducibility. Changing
  engines requires explicit conversion and fresh numerical tests.
- `image.size` counts the header and unique embedded block bytes. Add `image.external_size`
  once per distinct set of external layers. Also include filesystem overhead,
  installed code, decoded tensors, scratch space, journal and personal state when
  budgeting a service. The [codec](../src/ipom/codec.py) bounds each block at 256 MiB. This is
  an in-memory loader. Limit total input bytes and available RAM before deployment.
