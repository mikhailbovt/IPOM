# Changelog

[IPOM](README.md) · [Documentation](docs/README.md) · [Verification](docs/install.md)

## 0.2.0 · 2027-01-02

This release follows an operation through learning, a hypothetical execution,
a correction and a restart. The [working line](examples/line/README.md)
is a complete example that you can run in separate processes.

### Architecture

- [Streaming kernels](docs/stream.md) share parameters across regional interfaces. Stacks, grouped calls and private carries let several participants advance independently.
- [Typed sessions](docs/session.md) track the sources of a result. A correction can invalidate dependent work while preserving a separate branch.
- [Planning](docs/choice.md) evaluates candidate programs against the same snapshot. An [interrupted execution](docs/sequence.md) can resume at the next operation.
- [Feedback](docs/feedback.md) can change one owner's parameters. [Withdrawal](docs/associations.md) and [relearning](docs/relearning.md) address corrections to earlier evidence.
- [System images](docs/manifest.md), [journals](docs/journal.md) and [versioned lives](docs/life.md) bind the running system to its code, coefficients, state and accepted history.

### Examples and evaluation

- Added [three applications and a collection of focused examples](examples/README.md) with synthetic inputs.
- Added [a paired comparison](benchmarks/comparison/README.md) with six learners, two budget rules and two memory conditions.
- Added [a lifetime experiment](benchmarks/lifetime/README.md) with learned operations, private histories, control interventions and continuation in a fresh process.
- Added a [CPU benchmark](benchmarks/README.md#one-observation-many-requests) for sharing the observation across many requests, including a check for spillover from a local edit.
- Added [MQAR](benchmarks/mqar/README.md) and [SCAN](benchmarks/scan/README.md) adapters, [reference tables](benchmarks/results/README.md) and verification commands.

### Upgrading from 0.1.0

All 14 original top-level names remain available. The [API index](docs/reference.md)
lists the 140 public names in this release. Existing token-model users can
start with the [intervention](examples/intervention.py) and
[streaming](examples/streaming.py) checks in a fresh environment.

Choose a [profile](docs/architecture.md#which-mechanism-runs) before loading
parameters. The token model and the streaming kernel have distinct layouts.
Retain the original code, weights and history until you have tested recovery
on a copy. See the [installation and recovery guide](docs/install.md).

## 0.1.0 · 2026-12-27

The first public version introduced the token model, a regional core,
named workspace slots, fast associations, state branching and continuation
of partial blocks.
