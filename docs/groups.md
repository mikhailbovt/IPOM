# Run multiple regions through one shared stack

Use a `StreamGroup` when independent regions implement the same operation
with different local parameters. They can read different addresses and
have different private histories. Their common stack runs once per group.
The [pager](paging.md) still admits every version and dependency before
a handler runs.

## Compare a round

This example projects one two-dimensional signal through two local frames.
The inlet creates a two-step sequence. Each region sees its own frame.
Each returns a point and retains a separate carry.

```python
import tempfile
from pathlib import Path
import torch
import ipom


def enter(inputs, page, dependencies):
    position = inputs["point"] @ page
    stream = torch.stack((position, -position), dim=1)
    mask = torch.ones_like(stream[..., 0], dtype=torch.bool)
    return stream, mask


def leave(sequence, page, dependencies):
    return {"reply": sequence[:, -1] @ page.T}


k = ipom.KernelStack(2, 3, seed=7).regional().eval().requires_grad_(False)
family = ipom.StreamGroup(k, enter, leave, steps=2)
point = ipom.Schema("point", 2, "unit", "world", dtype=torch.float32)
hidden = ipom.Schema("history", 6, "unit", "private", dtype=torch.float32)
names = ("north", "west")
ports = {"sensor": ipom.Access("scene", point, readers=names, observed=True)}
ports.update({n: ipom.Access(n, point, writers=(n,)) for n in names})
session = ipom.Session("studio", ports, capacity=2)
session.observe("sensor", torch.tensor([[1.0, 2.0]]), source="sample")

with tempfile.TemporaryDirectory() as folder:
    archive = Path(folder) / "frames"
    pager = ipom.Pager(session, archive, ipom.Allowance(active=2, bytes=1024))
    calls = []
    with archive.open("xb") as stream:
        for n, frame in zip(names, (torch.eye(2), torch.eye(2).flip(1)), strict=True):
            card = ipom.Page.append(stream, frame)
            spec = ipom.Region(n, "1", {"point": point}, {"reply": point}, carry=hidden)
            pager.install(spec, card, family.member(n))
            calls.append(ipom.Call(n, {"point": "sensor"}, {"reply": n}))

    baseline, cold = pager.prepare(calls)
    together, warm = pager.prepare_group(calls, max_rows=2)
    assert cold.read_bytes > 0 and warm.read_bytes == 0
    for n in names:
        torch.testing.assert_close(baseline.preview(n), together.preview(n))
    receipt = together.commit()
    assert receipt.writes == names
```

The two proposals used the same revision. Publishing the second one makes
the baseline stale. A rejected proposal can leave pages warm. It cannot
publish an output or advance a private carry.

## Adapter contract

1. Bind one frozen `RegionalStack` and one pair of pure functions. The stack
   may live on CPU or CUDA. Keep the pager, session, workspace, archive and
   persistent copies of the private carries on CPU. State the version of
   the stack, functions, scan and page descriptors in the host manifest.
   Replacing shared behavior requires retiring all affected bindings.
2. The inlet receives a mapping of declared inputs, a single local page and
   a mapping of transitive dependency names to pages. Return features shaped
   `[batch, steps, width]` and a Boolean mask shaped `[batch, steps]` on
   the stack device. The stack initializes missing history to zero. Each
   region needs a carry port of width `depth * width` in the stack dtype.
3. The outlet receives the resulting feature sequence, the local page and
   the dependency mapping. Return the declared output roles as tensors
   shaped `[batch, output_width]`. All output ports and carries are checked
   before publication.
4. Group only members of the **same object** with identical read, write and
   carry schemas, ordered dependencies, dependency versions and page shapes
   and types. Observation addresses and the members' own versions may differ.
   The lane limit is the number of calls times the batch size. Set a separate
   budget for stack activations, transfers and temporary buffers.
5. In a grouped round, PyTorch maps the adapters over a hidden region axis.
   A sum over batch rows stays within one member. Avoid randomness, side
   effects, parameter mutation, `.item()`, data-dependent Python control
   and hidden state. The shared stack runs outside the map. Native affine
   scans can therefore be used as the stack backend. Use the tensor-only
   scans inside mapped adapters. A nonfinite scan result cancels the round
   even if the adapter ignores it.

Use `pager.prepare(calls)` to run the same adapters separately. There is
no automatic retry or numerical fallback. Compare outputs, private history
and decision margins at the intended precision. Reordering floating-point
operations can move a close decision. Measure the entire round with a
representative mixture of warm and cold requests. For small groups the
extra packing can cost more than it saves.

This is a synchronous inference interface for trusted application code.
It does not install an independent checkpoint format. The host supplies
the frozen stack and adapter code and keeps them unchanged.
