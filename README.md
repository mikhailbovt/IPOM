<p align="center">
  <img src="docs/assets/ipom.svg" alt="IPOM — Intervention-Preserving Operator Memory" width="100%">
</p>

<p align="center">
  <a href="docs/architecture.md"><strong>Architecture</strong></a> &nbsp;·&nbsp;
  <a href="docs/api.md"><strong>API</strong></a> &nbsp;·&nbsp;
  <a href="examples"><strong>Examples</strong></a> &nbsp;·&nbsp;
  <a href="CITATION.cff"><strong>Cite</strong></a> &nbsp;·&nbsp;
  <a href="LICENSE"><strong>Apache 2.0</strong></a>
</p>

**Intervention-Preserving Operator Memory (IPOM)** is a modular neural architecture for
making local changes to shared state. Each module has its own recurrent state and fast
memory. Modules read the same snapshot, propose changes through named ports, and advance
together when the caller accepts the round.

**What changes if you reverse an object's velocity?** Its predicted path can change, and
so can a drawing made from that path. A module reading only the lamp and a fixed context
should produce exactly the same lighting. IPOM lets you run both branches and check.

This repository contains a **PyTorch reference implementation** with trainable,
randomly initialized weights. The examples demonstrate information flow and isolation.
The module names describe their wiring. Learning the corresponding skills requires training.

## Quick start

Use Python 3.11 or later in a fresh environment. The examples run on CPU.

```bash
git clone https://github.com/mikhailbovt/IPOM.git
cd IPOM
python -m pip install .
python examples/intervention.py
```

The example prints the maximum absolute change in each slot. With the supplied seed,
`velocity`, `path` and `stroke` change. Both `context` and `glow` stay identical.

## Make one intervention

```python
import torch
from ipom import IPOM, ModuleSpec

model = IPOM(
    [
        ModuleSpec("motion", read="velocity", write="path"),
        ModuleSpec("lighting", read="lamp", write="glow"),
    ],
    seed=7,
    dtype=torch.float32,
)
velocity = torch.linspace(-1, 1, model.width).unsqueeze(0)
state = model.initial_state({"velocity": velocity, "lamp": torch.ones_like(velocity)})
tokens = torch.tensor([[2, 4, 8]])
state = model.ingest(tokens, state, read="velocity").commit(state)

# Change one input after forming the shared context.
wind = state.imagine("reverse", velocity=-velocity)
active = ("motion", "lighting")
actual = model(state, active=active).commit(state)
alternate = model(wind, active=active).commit(wind)

assert not torch.equal(actual.read("path"), alternate.read("path"))
assert torch.equal(actual.read("glow"), alternate.read("glow"))
assert "path" not in state.workspace
```

![Motion and lighting read one workspace version. Only motion reads the changed velocity. Both writes commit together.](docs/assets/round.svg)

The intervention happens **after** the kernel forms the context. Recomputing context
from the changed velocity would give both modules a path to the edit. This distinction
makes the test useful.

## Explore the implementation

| Question | Start here |
| --- | --- |
| How does a token affect a later regional update? | [Native core](src/ipom/core/native.py) · [Streaming example](examples/streaming.py) |
| Which coordinates can an operator change? | [Local operators](src/ipom/core/components.py) · [Numerical tests](tests/test_core.py) |
| What does a module remember between calls? | [Fast associations](src/ipom/associative.py) · [Private state](src/ipom/module.py) |
| When can one module read another's result? | [Rounds](src/ipom/model.py) · [Workspace](src/ipom/workspace.py) · [Branch tests](tests/test_model.py) |

## Verify locally

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/streaming.py
```

The tests cover causal prefixes, first and second derivatives, inactive modules, read
and write conflicts, state restoration, and numerical agreement between two scan
implementations. See the [API guide](docs/api.md) for tensor shapes and state ownership.

## License

Copyright © 2026 Mikhail Bovt. Distributed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution and [Contributing](.github/CONTRIBUTING.md) for feedback.
