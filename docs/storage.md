# Share the same immutable coefficients

Use [a layer store](../examples/shared_layers.py) for a stack deployed to
several owners. It can also hold a stack larger than the single-block limit.
This is optional. A regular [image](manifest.md) embeds the coefficients.

```python
# Application fragment. Supply the host objects described on this page.
from ipom import LayerStore, Package

store = LayerStore(directory, limit=2 << 30)
package = Package.kernel(trained_stack.regional(), "2", store=store)
```

Supply a trusted, existing absolute directory on a filesystem supporting
hard links. Include the package when building the image. Pass the store
alongside your drivers, for instance `image.session(owner, [driver, store])`.
Use the same registry when you stage, edit, review, rebuild or learn in
[Life](life.md). Only the kernel can be external. Only a regional stack can
use the external profile. Supply exactly one store per external deployment.

## What to keep

1. Pin the manifest digest independently. The kernel descriptor records the
   width, depth, precision and ordered pairs of layer digest and byte length.
   The image contains no filesystem path or access credentials.
2. Transfer the image, trusted local application and **all** referenced
   files. Use `store.verify(image.value("kernel"))` to check every layer before
   deployment. This returns the number of distinct file bytes for this stack.
   It loads one layer at a time. A successful image load or journal audit alone
   checks only the descriptor and provenance.
3. Back up the layer files for every revision needed for replay. Identical
   bytes share a filename across layers, images and journals in one store.
   Old files are never removed by the library. An interrupted save may leave
   a temporary file or unreferenced layers. Publication, directory durability,
   replication, retention policy and collecting unused files belong to the host.

## What it costs

The `regional-layer-store-v1` profile uses the existing CPU codec, with a
256 MiB limit **per layer**. Each full-rank layer of width W contains
7 W (W + 1) scalars, plus a small encoding header. `image.size` includes the
descriptor. `image.external_size` counts distinct external file bytes for this
one image. To price multiple releases, take the union of their digest sets.
Budget separately for journals, filesystem overhead and private tensors.

The store checks the **sum** of encoded lengths in depth order against
`limit`, including repeated layers. It reads and verifies every position on
each load. No warm pointer or unchecked cache replaces the check. Loading
creates distinct parameters even for repeated contents. A session shares
one frozen model between its authorized regions. Concurrent sessions each
materialize a private copy. Allow for that entire copy, transient decoding
and per-session state in RAM. Loading for training also needs gradients,
activations and optimizer memory.

Directory access confers read access to all its files. Only group owners
who may share these coefficients. A digest authenticates nothing without
a trusted reference. This is a local trusted-filesystem contract. It does
not defend against competing untrusted writers, path races or hostile
Python callbacks. Deny execution on a missing, linked or corrupt layer,
keep the last accepted stamp and recover from a verified backup.
