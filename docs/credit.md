# Credit after a hard decision

[IPOM](../README.md) / [API](api.md) / Outcome feedback

A controller can pick an address, use its actual content in a later round and
receive a score only at the end. The contents of two alternatives may describe
incompatible worlds. Sample one action, execute it in its own state, then use
its log probability when assigning credit. See the [two-move example](../examples/outcome.py).

## Inputs

These functions use dense float32 or float64 tensors on a single device.
All action scores and costs must be finite. Use a fixed number of legal actions
per call and at least two actions per decision.

| Call | Shapes | Result |
|---|---|---|
| `expected_cost(logits, costs, entropy=0.0)` | `[..., A]` for both inputs | Scalar loss for a complete menu |
| `draw(logits, uniform)` | `[..., A]`, `[...]` | One int64 index per row |
| `terminal_credit(logits, actions, costs)` | `[S, B, T, A]`, `[S, B, T]`, `[S, B]` | Scalar loss to minimize |

Provide a detached tape in [0, 1) with the same dtype as the logits.
The inverse CDF uses double precision and takes the next interval at a boundary.
Finite random number resolution and probability underflow can make rare events
unreachable. Check exploration explicitly. To reproduce a run, retain the tape
or its generator state and the exact numerical execution contract.

## When every cost is available

A practice simulator can sometimes exercise every legal action on the same
initial conditions. [Learn a correction](../examples/menu.py) by scoring these
alternatives with [one observation](stream.md) and minimizing a finite sum.

```text
mean_over_contexts sum_a p(a) [cost(a) + entropy * log p(a)]
```

Here `p` is the softmax over the final axis. The optional nonnegative float
weights an entropy bonus. The reported objective includes that bonus.
Evaluate the unregularized cost separately. Costs can be detached observations
or differentiable expressions. A missing outcome is not a zero cost. Remove
unavailable actions before scoring and only train on the complete menu when
outcomes are available for all members. Neither the logits nor their cost
average chooses a state to publish.

## What to repeat

Run S ≥ 2 conditionally independent trials of each of B tasks for T steps.
At each step use the logits **on that trial's own history**, sample with a fresh
uniform value, execute the action and save both the action and scores. Use
`torch.stack` along time to assemble the tensors. Reusing scores across samples
is valid only where histories produce the same conditional distribution. If
your program stops early, pad with parameter-independent dummy decisions and
ensure those decisions have no physical effects.

For cost L of each trial, the reported loss is the mean of L. Its gradient is
the mean of the following first derivatives.

```text
dL + (L - mean_cost_of_other_trials_for_this_task) * sum_t d log P(action_t | history_t)
```

The independent baseline has zero expected contribution because the derivative
of the sum of probabilities vanishes. The cost multiplying the score is detached.
Direct derivatives through the realized continuous path remain active. A missing
response must incur its actual terminal cost. Silently dropping those trials
changes the objective.

This is a **first-order, on-policy** estimator. Use greedy decisions only in a
separate evaluation. Shared draws between trials, interference via batch-wide
statistics, uncontrolled mutation, a stale policy or reusing a logit after
changing its history can invalidate the estimator. Shapes alone cannot certify
these conditions. Higher derivatives of this surrogate do not in general give
the derivatives of expected cost. Sampling can have high variance. Compare
against an exact calculation on a small case before scaling up.

## Bounded inference

Use `ipom.run_bounded` to evaluate a learned policy with a separate allowance
for each lane. Its last logit requests a new observation or another computation.
A tied maximum selects the first index. An exhausted request produces no answer.
For example, a two-way readout can stop with action 0 or continue with action 1.

```python
import torch
import ipom


def decide(rows, state, tick):
    x = state[:, 0]
    return torch.stack((x, 2 - x), dim=-1)


def advance(rows, state, tick):
    return state + 1


out = ipom.run_bounded(
    torch.tensor([[2.0], [0.0], [0.0]]), decide, advance, limit=torch.tensor([1, 1, 0])
)
assert out.answer.tolist() == [0, 0, -1]
assert out.advances.tolist() == [0, 1, 0]
assert out.complete.tolist() == [True, True, False]
assert out.actions.tolist() == [[0, -1], [1, 0], [1, -1]]
```

Pass a finite floating-point matrix as private state. The callbacks receive
original row indices, copies of the current active rows, and the round number
starting at zero. Return a finite score matrix with the same action vocabulary
at every call. Return an updated state of matching shape and dtype from
`advance`. A limit counts successful advances. Each lane gets one more
decision than its limit if it stays active that long. A value of −1 in
`actions` means the lane had already stopped or exhausted its allowance.
A value of −1 in `answer` means the final request was denied.

The loop runs without gradients. It charges no external services and writes
nothing to a shared workspace. Keep callbacks independent across rows and
free of side effects. If they perform external actions, the host is responsible
for authorization, idempotency, charges and recovery, including after exceptions.
The decision tape uses one int64 per original lane and executed round.
Bound both the batch and the maximum allowance before accepting untrusted work.
