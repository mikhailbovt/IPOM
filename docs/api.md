# Python API

[IPOM](../README.md) / API · [Architecture](architecture.md) · [Examples](../examples)

[Browse all public names](reference.md) or choose an
[execution profile](architecture.md#which-mechanism-runs). The dense,
trainable [streaming kernel](stream.md) accepts direct signals. For
typed observations and durable personal learning, start with
[Session](session.md), [SystemImage](manifest.md) and [Life](life.md).

Use `IPOM` for rounds between modules with named inputs and outputs.
Use `NativeCore` for direct control over token chunks, active regions and graph edges.
Both are ordinary `torch.nn.Module` instances.

## Modular model

```python
import torch
from ipom import IPOM, ModuleSpec

model = IPOM(
    [
        ModuleSpec("motion", read="velocity", write="path"),
        ModuleSpec("drawing", read="path", write="stroke"),
    ],
    seed=7,
)
velocity = torch.linspace(-1, 1, model.width, dtype=torch.float64)[None, :]
state = model.initial_state({"velocity": velocity})
first = model.ingest(torch.tensor([[2, 4, 8]]), state, read="velocity")
assert first.logits.shape == (1, 3, 64)
state = first.commit(state)

step = model(state, active=("motion",))
path = step.preview("path")
assert "path" not in state.workspace
state = step.commit(state)
assert torch.equal(path, state.read("path"))

# A dependent module reads the committed value in a later round.
step = model(state, active=("drawing",))
state = step.commit(state)
assert state.workspace["stroke"].producer == "drawing"
assert state.version == 3
```

### Construction and tensors

`IPOM(modules, *, seed=0, dtype=torch.float64)` accepts an ordered sequence of
`ModuleSpec(name, read, write)` declarations. Names are public Python identifiers.
The module names `kernel`, `input` and `intervention` are reserved, as are attributes
of PyTorch's `ModuleDict`. The `context` slot belongs to the shared kernel.

| Input | Type and shape | Contract |
| --- | --- | --- |
| Initial observations | Mapping from slot name to float tensor `[B, 16]` | At least one slot, consistent batch size, 1–16 lanes |
| Token IDs | `torch.int64[B, T]` | Values from 0 to 63, at least one token for `ingest` |
| Active modules | Sequence of unique names | Same selection for all batch lanes |
| Shared context, slot values | Float tensor `[B, 16]` | Same device and precision as the model |
| Ingress logits | Float tensor `[B, T, 64]` | One output per input position |

The reference supports float32 and float64. Move the model to its intended device
before creating state. CPU is sufficient for every example. Integer IDs are supplied
by the caller. The package imposes no text tokenizer.

### State and publication

| Call | Result |
| --- | --- |
| `model.initial_state(observations)` | A fresh `IPOMState` with copied inputs, zero private memories and version 0 |
| `model.ingest(ids, state, read="velocity")` | A proposal containing logits and a new shared context. Ingress flushes the final partial block. |
| `model(state, active=("motion",))` | A proposal for the selected modules. Its `logits` field is `None`. |
| `step.writes`, `step.traces` | Destination names and execution traces, in model declaration order |
| `step.preview("path")` | A differentiable copy of a proposed value |
| `step.commit(current)` | The successor snapshot, provided `current` is the exact input object |
| `state.read("path")` | A differentiable copy of a published value. Missing slots raise `KeyError`. |
| `state.workspace["path"]` | A `Slot` with `value`, `origin`, `producer` and last write `version` |
| `state.modules["motion"]` | Private stream, regional tensor and association state |
| `model.unit("motion")` | The registered module with its trainable weights, capsule and memory encoders |

Always pass the current state to `commit` and retain the returned object. Comparing
the snapshot object also distinguishes two branches with the same version number.
This check is local to the caller. Applications with concurrent writers need their
own synchronization. Treat recurrent and association tensors as read-only. Cloning a
slot through `read` or `preview` preserves autograd connectivity.

### Hypothetical branches

`state.imagine("reverse", velocity=-velocity)` creates an independent **successor**
of the supplied snapshot. Pass the branch label positionally. Each keyword names
an existing slot, even when the slot is called `branch` or `self`. Replacements
must match the original shape, device and dtype. The fork shares unchanged state
and marks the replacements and subsequent writes as `imagined`. It keeps the old
context unless you replace that slot or run ingress again. A proposal from the
fork fails to commit against the original state. Fork each alternative from the
same original. Nested forks are unsupported.

To include the context path in a counterfactual, fork **before** ingress and apply
the same tokens in both branches. See the [paired example](../examples/intervention.py)
for the fixed-context case.

## Native kernel

```python
import torch
from ipom import CoreConfig, Edge, NativeCore

config = CoreConfig(
    region_names=("common", "reason"),
    edges=(Edge("common", "reason", "context"), Edge("reason", "common", "result")),
    regional_block=4,
)
core = NativeCore(config, seed=42, dtype=torch.float32)
port = torch.zeros(1, config.workspace_width, dtype=core.dtype)
ids = torch.tensor([[4, 10, 0, 5, 2, 1]])

a = core(ids[:, :3], core.initial_state(), port, config.region_names)
assert a.state.block_tokens == 3
b = core(ids[:, 3:], a.state, port, config.region_names, flush=True)
assert b.state.token_clock == 6
assert b.trace.regional_ticks == 2
```

`core(ids, state, workspace, active_regions, *, flush=False, phase_transition=False, scan="serial")`
returns a `CoreOutput` with `logits`, `state`, `workspace_proposals` and `trace`.
The port has shape `[B, config.workspace_width]`. Only active regions produce proposals.

- **Continue** by carrying the returned state into the next call. The active set
  stays fixed until the current block closes. A new workspace view applies at the
  next block boundary.
- **Flush** by passing `flush=True`. An empty `[B, 0]` token tensor can close a
  partial block without appending another token.
- **Change phase** only when the incoming state has no pending block. Setting
  `phase_transition=True` advances the phase clock once at entry.
- **Compare scans** with `scan="associative"` or `scan="serial"`. Use tolerances
  for floating-point comparisons.
- **Resume** with the original configuration, parameters, dtype, state tensors
  and metadata. The [streaming example](../examples/streaming.py) round-trips a
  partially filled block. A model weight dictionary alone omits the sequence state.

## Coordinate-local operators

`NonlinearCapsule(width, read_indices, write_indices, hidden=16)` gathers only its
declared inputs. Its two linear layers and SiLU activation produce replacement
values. The result has shape `[B, width]`.

```python
import torch
from ipom import NonlinearCapsule

op = NonlinearCapsule(4, read_indices=(0, 1), write_indices=(2,))
x = torch.tensor([[3.0, 1.0, 0.0, 8.0]], requires_grad=True)
y = op(x)
assert torch.equal(x[:, [0, 1, 3]], y[:, [0, 1, 3]])
y[:, 2].sum().backward()
assert x.grad[0, 3].item() == 0.0
```

The operator requires nonempty, unique, in-range index tuples. Read and write
sets may overlap. Loading a checkpoint with different coordinate bindings fails.

## Fast memory

`NativeAssociativeMemory(AssociativeConfig(), seed=101)` provides a standalone
read-before-write operation. `initial_state(batch)` allocates zero matrices of shape
`[B, value_width, key_width]`. The default feature width is 16.

```python
import torch
from ipom import NativeAssociativeMemory

memory = NativeAssociativeMemory()
empty = memory.initial_state(batch=1)
key = torch.ones(1, 16, dtype=memory.dtype)
result = memory(key, -key, empty)
assert torch.count_nonzero(result.read) == 0
assert empty.steps == 0 and result.state.steps == 1
recall = memory.read(key, result.state)
assert recall.shape == key.shape
```

A read uses the old matrix. A write returns a new matrix and a write count.
The default lifetime is 256 writes. Reads still work at the limit. Starting a
fresh state discards associations, so choose a reset boundary explicitly.

## Function-preserving growth

[Replication](growth.md) widens a Kernel and its CommonReason bridge on a copy.
Use `lift` on each private carry. The application owns the admission decision.

## Routing and storage

[Matcher and Pager](paging.md) select candidates and admit the full dependency
closure before any cold load. Use Session to commit the resulting proposal.

## Regional least squares

Both `ridge` and `LocalMap.fit` accept `method="qr"` for a reduced QR
factorization of the design augmented by a scaled identity. It solves the
same regularized problem without forming normal equations. Prefer it for
highly correlated representations and check numerical residuals in the
intended precision. The default `method="normal"` keeps the original arithmetic
for compatible runs. A solver change still requires a new learning contract.

## Shared search coefficients

[Split operators](catalog.md) fit a regional map whose first rows are also
its public response descriptor. Rank on those rows, then use a Pager lease
to supply the remaining coefficients of the selected version.

## Shared response basis

[BasisLearner](basis.md) learns a response space from calibration experiments.
Acquire personal Coordinates on the same ordered grid. Serve the ResponseBasis
with version-bound coordinate pages, with no need to retain the learning frame
in the execution process.

## Learning from hard choices

[Terminal feedback](credit.md) assigns a delayed cost to categorical decisions
and retains continuous gradients along the realized path. The [example](../examples/outcome.py)
uses two hard moves with a single observation at the end. When all costs are
known, [score a menu](../examples/menu.py) with `CommonReason.alternatives`
and train with `expected_cost`.

A delayed learning rule can explicitly [retain the active behavior](feedback.md)
with a reviewed reason. Inspect the decision at the current head with
`Life.learning_decision`.

## Uncertain observations

[SensorModel](belief.md) learns a finite response table from independent
calibration triples. Use `condition` for a belief over exclusive states and
`inquire` to price a new independent measurement before seeing its answer.

## Choosing a correction

[SensorPanel and choose_update](panel.md) support scoped replacements of
individual and joint observation laws. Validate on separate cases, protect old
skills, and keep the current version when interventions are indistinguishable.
