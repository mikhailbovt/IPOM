# Learning a short program

`infer_sequence` takes a finite list of allowed programs, typed inputs, actions
and final observed outcomes. Every program consumes one primitive per step.
A candidate's loss is the mean squared error of the final prediction. A
`Selection` contains every candidate loss and the gap between the two best
losses. The selected program is absent if the best loss exceeds the
threshold, the gap is too small or two candidates tie.

A program records ordered primitive names, their catalog versions, an
observation schema, an action schema and supporting evidence. Both program
selection and runtime depend on every primitive involved in the comparison,
including the candidates that lost. This conservative rule allows a source
withdrawal to invalidate dependent results. Charge the whole closure when
setting session capacity. Only selected primitives actually run during use.

## Binding and interruption

Each primitive must have a corresponding stateless region of the same name
and version. The application is responsible for binding the same operation
that was evaluated during selection. The region reads roles `value` and
`action`, and writes `value`. Supply a distinct result address for each
step. The call to `start` validates package versions, support, the complete
binding, dependencies and read/write permissions before any execution.

```python
# Application fragment. Supply the host objects described on this page.
cursor = program.start(session, "input", ("dial_a", "dial_b"), ("mid", "output"))
receipt = cursor.advance()
if observation_changed:
    cursor.cancel()
else:
    receipt = cursor.advance()
```

Each step publishes a separate round. Cancellation preserves the last
committed step. A new observation, a change of a region or a source
withdrawal interrupts an existing cursor. Restart against a fresh, verified
state. Plan on a session branch to avoid publishing intermediate outputs
into the parent. See [the session contract](session.md).

## Fast associations

`KeyMemory` uses a small delta-update matrix and a presence mask. The
caller supplies integer labels. The keys are one-hot vectors. Observing
one label changes only one column. A rate of 1 replaces that column within
floating-point precision. Reading an absent label raises `KeyError`.
A write consumes budget even when the value already agrees. Two devices
assigned the same label interfere. Resolve identity before updating the
matrix.

This primitive represents associations under a finite orthogonal coding
assumption. It does not recover arbitrary unobserved values. For a learned
dense key space use the separate associative layer and measure interference.

## Learning from an observed endpoint in a session

Use `infer_in_session` when the primitives have actual regional contracts.
Create an owner session containing observations and commands. Give each
candidate the same number of steps, output addresses and terminal target
batch. Register the source of the demonstrations with `cite`. Pass its ID
in `support`. Each complete order runs on a fresh alternative. Candidate
identities, losses, the margin and optional page traffic remain inspectable
even on abstention. No intermediate result becomes a fact in the parent.

Supply the same `pager` to the search and to `program.start` for paged
operators. Every step reserves the closure of **all** versions involved in
selection, including unused alternatives. An individual handler sees only
its declared page dependencies. Call `cursor.advance()` once per step and
inspect `cursor.traffic` after each successful publication. Changing W or
a version invalidates the cursor. See [paging](paging.md) for the cost model.

The observed endpoint is trusted training input. The runtime does not infer
its legitimacy or prove that a finite catalog contains the generating law.
The caller must keep held-out answers outside training and candidate execution.
