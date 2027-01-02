# Local changes to an observation law

[IPOM](../README.md) / [Sensor calibration](belief.md) / [Runnable example](../examples/calibrate.py)

When two instruments share a failure mode, estimating each marginal perfectly
can still produce unreliable joint predictions. A `SensorPanel` keeps a trusted
base and a small number of changed conditional tables. Try the example to see
a task with two individually uninformative instruments.

## Candidate construction

Start with `SensorPanel(base)`, where `base` is a frozen `SensorModel`.
For a correction, call `SensorPanel.fit(base, labels, readings, groups=...,
allowed=..., strength=...)`. Inputs are dense CPU int64 class indices
`[N]` and symbol indices `[N, channels]`. Supply complete calibration cases.
The caller establishes root identity, availability and column order.

A group is an increasing tuple of one or two channel indices. Use disjoint
groups, in lexicographic order, and an explicit frozenset of channels the owner
permits you to change. An update to `((0, 2), (1,))` creates a joint table
for channels 0 and 2 and a new marginal for channel 1. Other channels keep
their existing rows. Interpret the positive `strength` as the number of
pseudo-observations **per state** contributed by the base distribution.
For pairs this prior is the product of the two original marginals.
Counts are normalized over all outcomes within each state.

## Use a panel

`log_likelihood(readings, present=mask)` returns one log likelihood per
item and hypothetical state. `condition(prior, readings, present=mask)`
returns posterior probabilities. Supply one positive normalized CPU float64
prior row per item. An optional boolean mask has the same shape as the
readings. A masked position still needs an in-range placeholder. Only available
values contribute. If one member of a pair is absent, the panel sums over
that member. If a whole group is absent, its likelihood contribution is one.

For S states and K symbols, a joint pair needs S K² numbers and has
S (K² − 1) free coordinates. No higher-order joint tensor is materialized.
Other groups must still be conditionally independent. Fit a new complete
candidate from the same base for each comparison. A saved candidate contains
replacement tables, group indices, the sample count, shrinkage strength and
a reference to the base. Keep the base, expected digest, current permissions,
training lineage and column semantics with the owner. The in-memory reference
implementation makes a private copy of the base for each object.

## Decide whether to change anything

`choose_update` uses a separate validation set. Each row of `losses` holds
per-case losses of a candidate. Row zero is the current system. Use the same
row order for `retention`, with one loss per protected task, and `prices`,
with one nonnegative scalar price per candidate and zero for row zero. Both
matrices use CPU float64. The caller supplies all thresholds.

1. Reject a candidate if the loss on **any** protected task increases by more
   than `max_harm`.
2. Rank the remaining changes by average validation loss plus price.
3. Keep row zero if the best change has no gain or misses `minimum`.
4. Keep row zero and report `ambiguous` when the best two interventions tie
   or have a gap smaller than `separation`. Collect distinguishing evidence.
5. Otherwise return the selected index. `gain` and `gap` describe candidate
   scores before the decision, even when the result retains row zero.

A successful decision alone grants no permission to write. Recheck the base,
current evidence, access and independent regression tests before publication.
Use a further held-out split to estimate realized quality.

## A common correction in competing proposals

A close comparison may involve several proposals that all contain the same
table. For example, repairing one channel may be almost as good as
replacing three. To permit only the part tested on its own, call
`SensorPanel.choose` with the same scores and thresholds.

```python
from hashlib import sha256
import torch
from ipom import SensorModel, SensorPanel

model = SensorModel(torch.full((2, 2, 2), 0.5, dtype=torch.float64))
truth = torch.tensor([0, 1, 0, 1])
readings = torch.tensor([[0, 0], [1, 1], [0, 1], [1, 0]])
access = frozenset({0, 1})
edits = [SensorPanel(model)]
for groups in (((0,),), ((0,), (1,))):
    edits.append(
        SensorPanel.fit(
            model,
            truth,
            readings,
            groups=groups,
            allowed=access,
            strength=2.0,
        )
    )

# Illustrative validation losses. Compute these on separate data in use.
losses = torch.tensor([[0.8], [0.52], [0.51]], dtype=torch.float64)
pin = sha256(truth.numpy().tobytes() + readings.numpy().tobytes()).hexdigest()
choice = SensorPanel.choose(
    edits,
    losses,
    torch.zeros_like(losses),
    [0.0, 0.0, 0.0],
    allowed=access,
    evidence=[pin, pin],
    minimum=0.1,
    separation=0.02,
    max_harm=0.0,
)
assert (choice.index, choice.reason) == (1, "common")
```

Index zero must hold the unchanged base. Each following candidate requires
one lowercase SHA-256 digest in `evidence`. The owner verifies this binding
to the authorized calibration material, including its schema, event
identities and ordering. The example uses fixed-size arrays. A digest is
not proof that a measurement is reliable.

An ordinary decision is unchanged. For an ambiguous decision, consider
**all** candidates within the gap of the best eligible score, including
exact ties. They must share calibration, sample count and prior strength.
Every overlapping channel must have identical grouping and probabilities.
The exact intersection must be a unique candidate in this set. It must
independently meet the improvement and retention thresholds. Otherwise
the result stays ambiguous. The reported gain for `common` belongs to
the correction selected. The gap still describes the two leading scores.
No untested combination can win. Use the selected, verified object only
after the usual publication checks.
