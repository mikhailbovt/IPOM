# Decide from imagined outcomes

A rejected proposal can still be a cause of a decision. If its input was
wrong, the old choice may no longer be justified. The [rail example](../examples/decide.py)
makes this visible with two operations, a measured order and a correction.

```bash
python examples/decide.py
```

A rail starts at 2. An observation establishes the order *shift, then gain*.
The first control pair produces (2 + 1) × 3 = 9. The second produces
(2 + 4) × 2 = 12. For a target of 12, the second pair wins. When the first
shift is corrected to 2, the first pair also reaches 12 and wins the tie.

## Defer an unresolved action

A small difference between forecast costs need not survive execution.
`DecisionBand` can veto a publication. Fit it on a **separate** set of
independent scenes with measured outcomes for every alternative. Each column
represents a whole scene. Rows represent alternatives in matching order.
Both tables contain the planner's nonnegative mean squared distances to the
goal. This arithmetic example uses a placeholder image digest.

```python
import torch
from ipom import DecisionBand

predicted = torch.tensor([[1.0, 1.0, 1.0], [4.0, 4.0, 4.0]], dtype=torch.float64)
observed = torch.tensor([[1.0, 1.0, 1.0], [4.0, 4.0, 6.25]], dtype=torch.float64)
band = DecisionBand.fit(
    predicted, observed, image="a" * 64, region="pilot", source="calibration-set-2", alpha=0.25
)
assert band.radius == 0.5
assert band.possible(predicted).all()
loaded = DecisionBand.restore(band.to_bytes(), expected=band.digest)
assert loaded == band
```

For a real call supply the active `image.digest` and the name of the planning
region. Pass `band=loaded` to `choose_program`. If a single lane has multiple
plausible winners the entire call raises `AmbiguousChoice` before changing
the draft. Inspect `possible`, `scores` and `calls` on the exception, charge
the work and cancel or amend the draft. No external action has been authorized.
After a successful guarded choice, the event records the digest of the band.
Keep the calibration file and evidence under the application's access policy.

The calibration score is the maximum absolute error in **root** mean squared
distance across options. With n cases use the one-based rank
ceil((n + 1)(1 − alpha)). A rank beyond n requires more calibration data.
If the new error is at most this quantile q, every actual winner lies within
2q of the minimum predicted distance. Under exchangeable scenes, this
[split conformal](https://arxiv.org/abs/2107.07511) construction gives marginal
coverage. The guarantee is per new scene. It gives no conditional guarantee on
accepted choices, an entire batch, a selected subgroup or a population that
has shifted. A profile can change while the system image stays fixed.
Retire calibration after revocation, distribution changes or policy changes.
The host must verify provenance and exchangeability separately.

## Declare the role

```python
# Application fragment. Supply the host objects described on this page.
policy = ipom.Planner("order", options=2, steps=2)
initial = policy.package("pilot", "1", position, command, baseline=True)
ready = policy.package("pilot", "2", position, command)
drivers = [application_driver, policy.driver()]
```

Each package depends on the region called `order`. Use one package at a time.
The fixed baseline always selects the first option. Deploy it while obtaining
the terminal measurements needed to learn a [program](../src/ipom/induction.py).
After the program passes review, replace only the baseline package in the
system image. Keep the complete port declarations and policy unchanged.
Changing existing ports can change the identities of already trained regions.
Check every changed handler in the replacement candidate before publication.
A new planner needs a real choice on that disposable review window.

The fixed baseline uses an ordinary `Call` with input roles `initial`, `target`
and `action0` through `action3` in option-major order. Output roles are
`selected0` and `selected1`. The active policy rejects ordinary calls.
A caller must specify a work limit.

## Compare on a single revision

```python
# Application fragment. Supply the host objects described on this page.
options = (("a", "b"), ("c", "d"))
scratch = ("mid", "end")
selected = ("first", "second")
decision = ipom.choose_program(draft, "pilot", "x", "goal", options, scratch, selected, limit=4)
```

- All arguments above name real ports on the draft. Define exact schemas
  for both value and control. Give the planner read access to the initial
  state, target, all controls and terminal scratch output. Grant it write
  access to the selected control slots.
- Each primitive needs access to its input state, the respective possible
  controls, the selected control and its output scratch slot. Scratch
  slots must be free. Options may share a control address across options.
  Use distinct addresses within each plan.
- Work is the number of batched primitive calls across all alternatives,
  capped at 4096 and at the caller's limit. The real execution costs another
  two calls here. Include batch width and the cost of each primitive when
  sizing a deployment.
- Each option runs in a separate disposable branch. Each lane independently
  minimizes the mean squared error of its final position, with the first
  minimum winning. The score table has shape `(options, batch)`. A model that
  mixes lanes cannot use this rule to construct a valid combined action.
- The one committed local round advances only the planner's clock. Both
  inferred commands depend on the program, its support, target, initial
  position and every alternative, including the rejected ones. The log
  retains the chosen indices and simulated work. No scratch forecast enters
  real working state. The returned scores are private diagnostics.

## Act, pause and correct

```python
# Application fragment. Supply the host objects described on this page.
draft.begin_program("order", "x", selected, scratch)
draft.advance_program()
pause = draft.commit("pause").stamp
# Reopen the same owner's journal with the same image and drivers.
draft = book.edit(pause, image=digest, drivers=drivers)
draft.advance_program()
removed = draft.observe("a", scalar(2), source="late")
```

The terminal value is recomputed. It is an inference until the environment
has supplied an observation. The correction above invalidates the two
selected actions and both derived positions. A different target behaves
the same way. During an active prefix, finish it or explicitly interrupt it
before applying a correction. A physical operation already performed in the
world needs an application-specific policy for handling late corrections.

This example uses trusted, deterministic arithmetic for the primitives.
The kernel package demonstrates packaging compatibility. These arithmetic
callbacks do not train or use neural weights. See [two learned participants](../examples/questions.py)
for a separate neural example.
