# IPOM documentation

[Home](../README.md) · [API by topic](api.md) · [All public names](reference.md) · [Examples](../examples/README.md) · [Benchmarks](../benchmarks/README.md)

Start with one question. **If I change a measurement now, which earlier
computations can I still use?** The answer depends on when the measurement
enters the system, who reads it and which observations support each value.

## First run

1. [Install and verify the library](install.md). If you downloaded the release kit, start with the [offline instructions](start.md).
2. Run [one intervention](../examples/intervention.py). Reverse a velocity and inspect the path, light and drawing.
3. Read [the architecture](architecture.md) alongside [the timing test](../tests/test_model.py). Move the edit across a context update.
4. [Reproduce a complete application](reproduction.md). Stop the process between two actions, continue it and correct one input.

## Choose an execution profile

| Start here | What you pass between calls | Next example |
| --- | --- | --- |
| [Differentiable model](api.md#modular-model) | Token state, named slots and module proposals | [Fork a state](../examples/intervention.py) · [Continue a block](../examples/streaming.py) |
| [Streaming kernel](stream.md) | A dense input and a private recurrent carry | [Run two bridges](../examples/depth.py) |
| [Typed application](session.md) | An explicit address, a revision and the evidence behind a value | [Learn and withdraw a rule](../examples/parcel.py) |

A deployment can share the same frozen operator **K** between owners. Each
owner can still have a different carry **H**, workspace **W**, associations
**A**, learned parameters **Ψ**, executable programs **C** and evidence **E**.
The [state map](architecture.md#inside-a-deployed-system) describes who
changes each part and how long the change lasts.

## Follow a computation

| Goal | Guides in reading order |
| --- | --- |
| Send a question to another region | [Learn a discrete question](questions.md) → [route distinct requests](assignment.md) → [price a measurement](../examples/inquiry.py) |
| Extend one operator to many regions | [Stack layers](stack.md) → [run groups](groups.md) → [wake passive regions](paging.md) → [grow a stream](growth.md) |
| Change how a recurrence runs | [Choose a CPU implementation](ordered-scan.md) → [test the optional CUDA path](cuda.md) |
| Compare possible futures | [Learn a short program](programs.md) → [rank imagined outcomes](choice.md) → [revise alternatives](effects.md) → [resume an interrupted program](sequence.md) |
| Explain a result | [Count independent observations](belief.md) → [inspect evidence](journal.md) → [withdraw an association](associations.md) |

## Train and correct

- **From a consequence.** [Assign credit after a hard decision](credit.md), then [accept delayed feedback](feedback.md) and [fit an individual map](online.md).
- **From measurements.** [Align two spaces](alignment.md), [learn a response grid](basis.md) and [change an observation law](panel.md).
- **As skills change.** [Use a descriptor to perform work](catalog.md) and [retire a learned rule](relearning.md). Inspect both the revised result and an independent one.

## Deploy and evaluate

| Task | Where to go |
| --- | --- |
| Publish a set of compatible operators | [System images](manifest.md) · [Share immutable coefficients](storage.md) |
| Recover after a restart or upgrade | [Life across releases](life.md) · [Physical history layouts](history.md) · [Recovery checklist](install.md) |
| Try an end-to-end example | [Working line](../examples/line/README.md) · [Optical bench](../examples/optics/README.md) · [Witness registry](../examples/registry/README.md) |
| Inspect the evidence for a claim | [Reproduction commands](../benchmarks/README.md) · [Measured results](../benchmarks/results/README.md) · [One choice from first principles](../benchmarks/results/choice.md) |

The [release notes](../CHANGELOG.md) describe version boundaries. The
[reference](reference.md) maps each exported name to its guide and source.
