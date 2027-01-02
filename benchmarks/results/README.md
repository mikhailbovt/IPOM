# Reference results · IPOM 0.2.0

[IPOM](../../README.md) / [Benchmarks](../README.md) / Results

[Operator comparison](#operator-comparison) · [Lifetime](#lifetime) · [Recall and composition](#recall-and-composition) · [CSV files](#data-files)

The spread between six learners narrows sharply when they use **the same
regression rule**. With their own memory paths, complete-case rates range
from 22.36% to 87.34%. With the shared rule, all six clear 98% under
both budgets.

## Operator comparison

A case asks the learner to fit three laws, choose an action, revise one law
while preserving an independent response, restore the state in another
process and compose a fourth law. **Every part has to pass.** A model can
make many accurate predictions and still fail the case.

Each cell below covers 32 training starts × 2 families × 256 worlds ×
2 questions = **32,768 cases**. Learners share the training streams
and evaluation worlds within a pair. The two memory paths are evaluated
on the same trained models. There are 384 training runs.

| Learner | Own, size | Own, work | Shared rule, size | Shared rule, work |
| --- | ---: | ---: | ---: | ---: |
| **IPOM** | 83.27% | 82.94% | 99.61% | 99.46% |
| Transformer | 78.40% | 83.68% | 99.75% | 99.43% |
| MoE, total | 76.57% | 87.34% | 99.75% | 99.71% |
| MoE, active | 76.48% | 85.81% | 99.71% | 99.64% |
| Single operator | 30.92% | 41.42% | 99.55% | 98.90% |
| SSM | 22.36% | 40.37% | 99.78% | 99.76% |

- **Size** matches trainable parameters to within 8% of IPOM. The active MoE variant uses a nominal active count, the other uses total parameters.
- **Work** matches forward linear multiply-accumulates to within 3% on one training example. The [resource counts](budgets.csv) also give backward products. Memory traffic and elapsed time can differ.
- **Own** uses the learner's memory path. **Shared rule** fits the same regularized linear map on six features produced by each learner. A separate analytic control given a fixed feature class solves 1,006 of 1,024 cases.

### What each learner computes

The [six implementations](../comparison/nets/networks.py) see the same
demonstrations. Their own-memory paths have different inductive biases.

| Implementation | How it uses a demonstration |
| --- | --- |
| IPOM | `CommonReason` processes the observation and command through one kernel. A delta update writes the outcome under a normalized six-dimensional key. |
| Single operator | A two-layer `KernelStack` summarizes the support sequence. A learned projection turns its carry into an affine map for the query. |
| Transformer | Two causal blocks use three attention heads each. Each question gets its own prefix of demonstrations. |
| MoE, both sizes | The attention model routes each row to two of four feed-forward experts. The two variants use different expert widths. |
| SSM | Two blocks use a gated diagonal state recurrence. A projection reads the last position. |

For the shared rule, each learner encodes each input separately. A ridge
regression fits six features to two outputs using the demonstrations.
Training includes both prediction paths. This control changes the readout
and how examples interact, so the gap cannot be attributed to storage alone.

### How certain is the difference?

![Difference in complete-case rates with each learner's own memory. The direction changes for the Transformer and both expert models when the budget changes.](comparison.svg)

The point is **IPOM minus the named learner**, in percentage points. Lines
show the multiplicity-adjusted bootstrap intervals. Positive values favor
IPOM. Read the exact counts and both physical families in [contrasts.csv](contrasts.csv).
Run `python benchmarks/plot.py` from the repository root to check the figure.

| Own memory | Size · difference [interval] | Work · difference [interval] |
| --- | ---: | ---: |
| Transformer | +4.87 [+0.80, +9.00] | −0.74 [−4.04, +2.59] |
| MoE, total | +6.70 [+2.83, +10.62] | −4.40 [−7.61, −1.17] |
| MoE, active | +6.79 [+2.89, +10.75] | −2.86 [−6.18, +0.47] |
| Single operator | +52.35 [+47.57, +57.07] | +41.53 [+35.09, +47.88] |
| SSM | +60.91 [+56.48, +65.40] | +42.58 [+36.34, +48.38] |

Only **4 of 20** comparisons clear the full decision rule. IPOM outperforms
the single operator and SSM tested here under both budgets with their own
memory. Neither direction clears the rule against either MoE variant or the
Transformer. For example, a size-matched lead of 6.70 points over total MoE
has a lower bound of 2.83, below the required five-point margin.

The [protocol](../comparison/README.md#read-the-evidence) requires valid
controls, matching signs across families, an exact sign-flip test at
0.05/20 and the entire corrected interval beyond ±5 points. It resamples
starts and paired worlds in 65,536 draws, keeping the two questions together.
An undecided contrast can still have a meaningful effect. These small
synthetic tasks cannot rank general-purpose models.

## Lifetime

The [lifetime protocol](../lifetime/README.md) trains **32 kernels**. Each
serves two owners in each of two families. All **128 histories** passed the
complete episode, including a restart halfway through a program and a
subsequent lesson. The histories are clustered by trained kernel. The
statistical sample has 32 independent starts.

### What survived five simulated years?

A history begins with 32 records and receives 128 more per simulated day.
At nine ages the system must identify the permitted evidence for a query
or decline to answer. Of 110,592 probes, 67,072 required a substantive
answer and 43,520 required refusal. All matched the specified response.

| Day | Events per owner | Active index | Evidence per owner | Correct with index alone | Correct with evidence |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 32 | 14 KiB | 1,152 B | 9,880 | 12,288 |
| 30 | 3,872 | 14 KiB | 139,392 B | 3,584 | 12,288 |
| 180 | 23,072 | 14 KiB | 830,592 B | 5,376 | 12,288 |
| 1,825 | 233,632 | 14 KiB | 8,410,752 B | 5,376 | 12,288 |

The index stays at 14,336 bytes. Evidence grows by **36 bytes per event**.
At day 1,825 the index-only control gets the 5,376 refusals right and misses
all 6,912 substantive answers. The archive is essential. These figures
exclude model weights, application state, database overhead and process
memory. See [all nine ages](ages.csv).

The shared kernel stays fixed during personal use. Across 1,792 scheduled
feedback opportunities, 768 changed personal parameters and 1,024 left
them unchanged. The test covers a specified cue language, local update
rules and 29,904,896 generated events. It gives no estimate of recall
in open conversation or reliability over real elapsed years.

### Did an old decision change a new action?

The owners face four two-step programs per menu. Each uses its original
day-zero decision to shift a target according to a fixed rule. The pair
selects different programs in 121 of 192 paired ordinary menus.
[Recalculate the first pair](choice.md) using just four endpoints.

| Ranking method | Optimal on 384 ordinary menus |
| --- | ---: |
| Analytic reference | 384 |
| **Learned two-step forecasts** | **376** |
| Nearest example | 245 |
| Remove the personal target offset | 241 |
| Rank by the first move | 219 |
| Suppress the shared context contribution | 185 |
| Use the paired owner's offset | 140 |

The learned policy also solved 256 of 256 diagnostic menus, scored separately.
On the eight ordinary misses it chose the second-best program. Its worst
excess cost was 0.004267 against a limit of 0.01. Maximum forecast RMSE
was 0.024545 against a limit of 0.055. Passing the episode allows small
errors on ordinary menus.

All [eleven intervention tests](effects.csv) met their thresholds. The scored
quantity depends on the intervention. Some measure excess physical cost,
some forecast error and others error on a learned operation. Each uses
whole training starts. See the [independent scorer](../lifetime/review/outcomes.py)
and [all 18 policies](choices.csv) for definitions and controls.

## Recall and composition

| Adapter | Result | Why the control matters |
| --- | --- | --- |
| [MQAR](../mqar/README.md) | First-write with 8,192 slots answers 508,000 of 508,000 supervised queries across seven settings. | At length 1,024 with 4,096 slots, 248,220 of 256,000 answers are correct, yet every sequence has at least one error. |
| [SCAN](../scan/README.md) | The composed rule table solves 4,182 simple, 3,920 length and 7,706 held-out jump programs. | A stored-clause strategy also solves all simple cases, then falls to 776 and 326 on the other splits. |

MQAR supplies a key distribution and an addressing policy. SCAN supplies a
grammar and tests learned tables, including targeted changes to a primitive.
Neither score measures the end-to-end neural acquisition of language.

## Data files

| Experiment | Published tables |
| --- | --- |
| Operator comparison | [Complete cases](operators.csv) · [Paired contrasts](contrasts.csv) · [Resource counts](budgets.csv) |
| Lifetime | [Recall by age](ages.csv) · [Program choices](choices.csv) · [Effects](effects.csv) |
| Mechanism adapters | [MQAR](mqar.csv) · [SCAN](scan.csv) |

[Reproduce the tables](../README.md#reproduce-the-tables) from the fixed
inputs. Times and storage reservations describe the reference environment.
The counts above are observations under these protocols, with no claim of
transfer to larger systems.
