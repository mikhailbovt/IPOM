# Public interfaces

[Architecture](architecture.md) · [Shapes and calls](api.md) · [Runnable examples](../examples/README.md)

Import these names directly from `ipom`. The first column links to the code
that exposes the names. Follow the last column for usage and limits. Names
outside [the export list](../src/ipom/__init__.py) are implementation details.

## Training and communication

| Source | Names | Guide |
| --- | --- | --- |
| [stream](../src/ipom/stream.py) | `Kernel`, `StreamOutput` | [Run a causal sequence or a single tick.](stream.md) |
| [stack](../src/ipom/stack.py) | `KernelStack`, `RegionalStack` | [Compose levels and pack every private carry.](stack.md) |
| [binding](../src/ipom/binding.py) | `Binding`, `CommonReason` | [Project one observation into requests and replies.](stream.md) |
| [endpoint](../src/ipom/endpoint.py) | `Endpoint`, `SymbolStep`, `read_symbol` | [Send and interpret a bounded message.](questions.md) |
| [alignment](../src/ipom/alignment.py) | `Alignment`, `Misalignment`, `PairedBridge` | [Relate two coordinate systems and reject a poor fit.](alignment.md) |
| [growth](../src/ipom/growth.py) | `Replication` | [Replicate channels and lift a prior carry.](growth.md) |
| [accelerator](../src/ipom/accelerator.py) | `NativeScan`, `build_scan` | [Select an optional local implementation of the ordered scan.](ordered-scan.md) |
| [cuda](../src/ipom/cuda.py) | `CudaScan` | [Run the ordered scan on a supported NVIDIA device.](cuda.md) |

## Regional learning

| Source | Names | Guide |
| --- | --- | --- |
| [learning](../src/ipom/learning.py) | `Estimate`, `LocalMap`, `ridge` | [Fit coefficients from paired examples.](session.md) |
| [online](../src/ipom/online.py) | `OnlineRidge`, `ProbePlan` | [Update a regional map and select probes.](online.md) |
| [practice](../src/ipom/practice.py) | `Allocation`, `allocate_practice` | [Share a measurement budget across regions.](online.md) |
| [protection](../src/ipom/protection.py) | `ProtectedReadout` | [Plan and learn under fixed linear commitments.](online.md#preserve-an-observable-effect) |
| [readout](../src/ipom/readout.py) | `DualReadout`, `Predictions` | [Combine long-lived and recent estimates.](feedback.md) |
| [keys](../src/ipom/keys.py) | `KeyMemory` | [Recall an associated value by a key.](programs.md) |
| [windowed](../src/ipom/windowed.py) | `AssociationStorage`, `AssociationStream`, `AssociationWindow` | [Bound a set of observations and reconstruct after withdrawal.](associations.md) |
| [basis](../src/ipom/basis.py) | `BasisLearner`, `Coordinates`, `OutsideBasis`, `ResponseBasis` | [Learn a response basis and fit private coordinates.](basis.md) |
| [effects](../src/ipom/effects.py) | `DifferenceBank`, `Pairs` | [Estimate changes from pairs of observations.](effects.md) |
| [credit](../src/ipom/credit.py) | `draw`, `expected_cost`, `terminal_credit` | [Learn from delayed or enumerated costs.](credit.md) |
| [deliberation](../src/ipom/deliberation.py) | `Deliberation`, `run_bounded` | [Decide when to stop.](credit.md#bounded-inference) |

## State and decisions

| Source | Names | Guide |
| --- | --- | --- |
| [ports](../src/ipom/ports.py) | `Access`, `Call`, `Change`, `Lineage`, `Region`, `Schema` | [Declare schemas, regions, access and calls.](session.md) |
| [exchange](../src/ipom/exchange.py) | `MissingContext`, `Pending`, `Receipt`, `Session` | [Prepare and accept a synchronous round.](session.md) |
| [alternatives](../src/ipom/alternatives.py) | `run_alternatives` | [Map several temporary branches over one starting revision.](session.md) |
| [program](../src/ipom/program.py) | `Cursor`, `Primitive`, `Program`, `Search`, `Selection`, `infer_in_session`, `infer_sequence` | [Infer and execute an ordered selection.](programs.md) |
| [induction](../src/ipom/induction.py) | `ProgramStudy`, `Unresolved` | [Learn a personal program from an observed endpoint.](sequence.md) |
| [execution](../src/ipom/execution.py) | `Execution` | [Inspect a partially completed program.](sequence.md) |
| [choice](../src/ipom/choice.py) | `AmbiguousChoice`, `Decision`, `DecisionBand`, `Planner`, `choose_program` | [Choose controls and record the alternatives that mattered.](choice.md) |
| [belief](../src/ipom/belief.py) | `Belief`, `Inquiry`, `Reading`, `SensorModel` | [Estimate conditional beliefs and price a measurement.](belief.md) |
| [panel](../src/ipom/panel.py) | `SensorPanel`, `UpdateChoice`, `choose_update` | [Compare local and joint changes to sensing laws.](panel.md) |
| [measured](../src/ipom/measured.py) | `MeasuredCatalog` | [Index actual responses in a live session.](assignment.md#measured-responses) |
| [routing](../src/ipom/routing.py) | `Assignment`, `Matcher`, `Screening`, `Shortlist` | [Select compatible activities before running them.](assignment.md) |
| [catalog](../src/ipom/catalog.py) | `RankedSlots`, `SplitCatalog`, `SplitOperator` | [Search shared descriptors and open selected operators.](catalog.md) |
| [paging](../src/ipom/paging.py) | `Allowance`, `Page`, `Pager`, `Traffic` | [Budget active regions, file reads and dependencies.](paging.md) |
| [groups](../src/ipom/groups.py) | `StreamGroup` | [Share one stack call across independent paged regions.](groups.md) |

## Deployment and recovery

| Source | Names | Guide |
| --- | --- | --- |
| [manifest](../src/ipom/manifest.py) | `Component`, `RuntimePolicy`, `SystemManifest` | [Specify the common kernel, release graph and runtime.](manifest.md) |
| [image](../src/ipom/image.py) | `Driver`, `Package`, `Provider`, `RegionContext`, `SystemImage` | [Bind reviewed local implementations to data packages.](manifest.md) |
| [store](../src/ipom/store.py) | `LayerStore`, `LayerUnavailable` | [Load immutable layers with a per-stack byte limit.](storage.md) |
| [life](../src/ipom/life.py) | `Candidate`, `Draft`, `Life`, `ResetPlan`, `Transition`, `Window` | [Review versions and continue a particular history.](life.md) |
| [experience](../src/ipom/experience.py) | `Example`, `Learner`, `LearningDecision`, `Personal`, `Retain` | [Fit a personal profile from prior predictions and measurements.](feedback.md) |
| [renew](../src/ipom/_renew.py) | `RebuildPlan` | [Inspect surviving evidence for a suspended profile.](feedback.md) |
| [journal](../src/ipom/journal.py) | `Acknowledgement`, `Conflict`, `Corrupt`, `Evidence`, `Inspection`, `Journal`, `Record`, `Snapshot`, `Stamp` | [Inspect and commit one journal revision.](journal.md) |
| [delta](../src/ipom/delta.py) | `DeltaJournal`, `RowDeltaJournal`, `copy_journal` | [Choose a physical encoding or copy an exact history.](history.md) |
| [interval](../src/ipom/interval.py) | `IntervalJournal` | [Share source membership across control records.](history.md#reusing-source-membership) |
| [shared](../src/ipom/shared.py) | `SharedJournal`, `TraceJournal` | [Share workspace and event matrices inside an evidence file.](history.md#sharing-matrix-columns) |
| [codec](../src/ipom/codec.py) | `decode`, `encode` | [Serialize data and CPU tensors within bounded blocks.](journal.md) |

## Differentiable token model

| Source | Names | Guide |
| --- | --- | --- |
| [model](../src/ipom/model.py) | `IPOM` | [Link named modules and compare alternative inputs.](api.md) |
| [workspace](../src/ipom/workspace.py) | `IPOMState`, `ModuleSpec`, `Proposal`, `Slot` | [Describe and inspect states and proposals.](api.md) |
| [core](../src/ipom/core/__init__.py) | `CoreConfig`, `CoreState`, `Edge`, `NativeCore`, `NonlinearCapsule` | [Configure the regional graph and token stream.](architecture.md) |
| [associative](../src/ipom/associative.py) | `AssociativeConfig`, `AssociativeState`, `NativeAssociativeMemory`, `delta_update` | [Read and update a per-lane association matrix.](api.md) |
