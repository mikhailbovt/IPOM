<p align="center">
  <img src="docs/assets/ipom.svg" alt="IPOM — Intervention-Preserving Operator Memory" width="100%">
</p>

<p align="center">
  <a href="docs/architecture.md"><strong>Architecture</strong></a> &nbsp;·&nbsp;
  <a href="docs/reference.md"><strong>API</strong></a> &nbsp;·&nbsp;
  <a href="examples/README.md"><strong>Examples</strong></a> &nbsp;·&nbsp;
  <a href="benchmarks/README.md"><strong>Benchmarks</strong></a> &nbsp;·&nbsp;
  <a href="benchmarks/results/README.md"><strong>Results</strong></a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md"><strong>Releases</strong></a>
</p>

**Intervention-Preserving Operator Memory (IPOM)** is a neural architecture
for changing one learned operation while preserving independent work.
Regions share a trainable kernel, keep private state and exchange typed
values through a versioned workspace. You can try several actions from
one snapshot, commit a choice and trace what must change when a measurement turns out to be wrong.

[**0.2.0**](https://github.com/mikhailbovt/IPOM/releases/tag/v0.2.0) &nbsp;·&nbsp; Python 3.11+ &nbsp;·&nbsp; PyTorch ≥ 2.9.1, < 3 &nbsp;·&nbsp;
CPU and [optional CUDA scan](docs/cuda.md) &nbsp;·&nbsp; [Apache 2.0](LICENSE)

## Try one intervention

Start in a fresh Python environment. The [first example](examples/intervention.py)
runs on CPU with a fixed seed. No model or dataset download is needed.

```bash
git clone https://github.com/mikhailbovt/IPOM.git
cd IPOM
python -m pip install .
python examples/intervention.py
```

Reverse an object's velocity **after** the shared context has formed.
The predicted path changes. A drawing made from that path changes a round
later. The lamp and the context stay fixed, so the lighting stays identical.

```text
velocity   2.000000
 context   0.000000
    path   0.024474
    glow   0.000000
  stroke   0.000866
```

These are maximum absolute differences on the reference CPU. Try moving the
intervention before the context update in the [timing test](tests/test_model.py).
That single change gives the lighting region a route to the edited value.

## One kernel, two histories

Two instances learn to operate the same instrument. They agree on all four
predicted trajectories. A decision from day zero changes the target each uses
to evaluate those trajectories on simulated day 1,825. Swap just that
contribution between the two instances and the selected programs swap too.

[![Two owners share the same four paths. With different goals, the first chooses A and the second chooses B.](docs/assets/choice.svg)](benchmarks/results/choice.md)

[Recalculate this choice](benchmarks/results/choice.md) from the four endpoints,
or [run the lifetime experiment](benchmarks/lifetime/README.md) from scratch.
The task uses a defined cue language, a growing evidence archive and an
explicit rule for converting a remembered decision into a target.

## Build a system

| Task | Interface | Example |
| --- | --- | --- |
| Named modules and local changes | [`IPOM` and `NativeCore`](docs/api.md#modular-model) | [Intervention](examples/intervention.py) |
| A shared causal network with private carries | [`Kernel` and `CommonReason`](docs/stream.md) · [`KernelStack`](docs/stack.md) | [Two bridges](examples/depth.py) |
| A question learned from its consequences | [`Endpoint`](docs/questions.md) | [Questions](examples/questions.py) |
| Hypothetical plans and delayed corrections | [`Session`](docs/session.md) · [`Planner`](docs/choice.md) | [Correct a choice](examples/decide.py) |
| Learned rules, ownership and recovery | [`SystemImage`](docs/manifest.md) · [`Life`](docs/life.md) | [Upgrade and resume](examples/lifetime.py) |

The [architecture guide](docs/architecture.md) maps the three execution
profiles and their state layouts. The [documentation index](docs/README.md)
covers training, intervention, routing, storage and deployment.

### Run a job across three processes

Choose a fresh output directory. The [working line](examples/line/README.md)
learns from measurements, compares six routes, executes one step and exits.
The last command resumes the selected program at its next step.

```bash
python examples/line/demo.py start ../my-line
python examples/line/demo.py route ../my-line
python examples/line/demo.py finish ../my-line
```

Try [recalibrating an optical drive](examples/optics/README.md) or
[withdrawing a witness](examples/registry/README.md). Each application
ships with synthetic inputs and a [reproduction guide](docs/reproduction.md).

## What the benchmarks show

| Question | Result in the reference run |
| --- | --- |
| Can candidate actions share a computation? | With eight observations and 64 requests each, [520 kernel rows](benchmarks/README.md#one-observation-many-requests) produce the same outputs within tolerance as 1,024 rows. |
| Does looking two moves ahead help? | [376 of 384](benchmarks/results/README.md#lifetime) cost-minimizing choices, versus 219 when ranking by the first move alone. |
| Can a system keep learning after a restart? | [128 of 128](benchmarks/results/README.md#lifetime) complete synthetic histories passed on 32 independently trained kernels. |
| Does a change to one primitive preserve the rest? | The [SCAN adapter](benchmarks/scan/README.md) revised 7,706 programs and preserved 13,203 independent commands. |
| How much does address capacity matter? | [MQAR](benchmarks/mqar/README.md) at length 1,024 went from 0 to 1,000 perfect sequences when first-write capacity rose from 4,096 to 8,192 slots. |

**The comparison depends on the budget.** With each learner's own memory,
IPOM had the highest complete-case rate at comparable parameter count.
At comparable forward work, both MoE variants and the Transformer scored
higher. Giving each learner the same regression rule narrowed the spread to
less than one percentage point. [See all six learners and the paired intervals](benchmarks/results/README.md#operator-comparison).

The two public task adapters test explicit mechanisms. The learned-operator
experiments use small synthetic worlds. These results establish no general
ranking of architectures. The package ships without pretrained weights.

## Verify locally

```bash
python -m pip install ".[dev]"
python -m pytest -q
python scripts/check_guides.py
python scripts/check_applications.py ../local-run
python -I -B benchmarks/branching.py
python benchmarks/mqar/run.py quick
```

The application check needs a fresh output directory. See [installation and
recovery](docs/install.md) for trusted snapshots and [benchmark setup](benchmarks/README.md)
for the exact reference environment.

## License and citation

Copyright © 2026–2027 Mikhail Bovt. Distributed under the [Apache License 2.0](LICENSE).
[Notice](NOTICE) · [Cite this software](CITATION.cff) · [Contributing](.github/CONTRIBUTING.md)
