# Count independent observations

[IPOM](../README.md) / [API](api.md) / [Run the example](../examples/inquiry.py)

`SensorModel` represents a finite observation law for mutually exclusive states.
The output of inference is a hypothesis. Keep the original evidence in its
own authorized history and label each new prediction as inferred.

## Fit a law

The response table has shape `[channels, states, symbols]`. Each row over
symbols is a strictly positive distribution. You can supply it directly or fit
it on independently labeled calibration data.

```python
import torch
from ipom import SensorModel

channel = torch.tensor([0, 0, 0, 0, 0, 0])
state = torch.tensor([0, 0, 0, 1, 1, 1])
symbol = torch.tensor([0, 0, 1, 0, 1, 1])
model = SensorModel.fit(channel, state, symbol, shape=(1, 2, 2), smoothing=0.5)
```

All index vectors are int64. Probability and cost tensors are dense CPU
float64 values. Each channel and state pair needs observations. The positive
pseudocount is added to **each symbol**. Store the ordering and meaning of all
three axes with the application contract. Pin the bytes from `model.to_bytes()`
with an independently trusted SHA-256 when calling `SensorModel.restore`.

## Update a hypothesis

Pass the original, strictly positive `[batch, states]` prior and the available
`Reading` records to `model.condition(prior, readings, now=clock)`. One reading
contains a single symbol per item, in the same order as the prior. Separate
batches if the measurement is available for only part of the group.

| Field | Contract |
|---|---|
| `root` | Identity of a physical event shared by all citations |
| `channel` | Zero-based index of the calibrated observation type |
| `symbols` | One observed symbol index per batch item |
| `observed`, `received` | Integer ticks on one clock, in that order |
| `until` | Optional first tick at which evidence is expired |

The application supplies trusted root identities, authorization and a clock.
Future reports are rejected. Citations may arrive at different times but must
agree about the event. A later citation cannot extend the interval. Pass
`withdrawn=frozenset(...)` to remove known roots and their citations.
Recompute using the original prior whenever the clock, evidence, authorization
or model changes. For a corrected observation retire the old root, store
the correction with a new root and invalidate dependent releases.

The result lists active, expired and withdrawn roots separately. With no active
roots the prior survives unchanged. Distinguish this from a measured empty
location. Use an explicit residual class when the named possibilities are
incomplete. Compatible claims require a joint model or separate questions.

## Decide whether to measure

`model.inquire(probabilities, losses, channel=k, price=p)` takes a nonnegative
loss matrix of shape `[actions, states]`. Include a decline action if needed.
The method compares the minimum current expected loss against the price plus
the expected minimum loss after one more independent observation. It returns
the current action, both risks and a purchase mask. It cannot make a purchase,
read the answer or confer permission to act. Recheck authority before
releasing anything.

## When to distrust the result

Conditioning multiplies likelihoods across distinct active roots given the
state. A shared unmarked cause, drift, selection effects or a missing state can
produce confident mistakes. A citation identifier alone cannot establish
independence. Validate calibration, coverage, error cost and the realized
value of extra measurements on held-out deployments. Discard the profile if
these assumptions do not hold.
