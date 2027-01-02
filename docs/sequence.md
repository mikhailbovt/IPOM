# A program that survives interruption

[Run the example](../examples/sequence.py) with `python examples/sequence.py`.
Two measurements reveal that an instrument adds the first control to its
input, then multiplies by the second control. Multiplication before addition
would give a different answer. The example uses arithmetic so that you can
check the order on paper. Trained stateless regions can serve the same roles.

| Input | First control | Second control | Add then multiply | Multiply then add |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3 | 3 | 15 | 9 |
| 1 | 3 | 2 | 8 | 5 |
| 4 | 5 | 6 | 54 | 26 |

The first two rows are training questions. The last row is a new use of the
program. Its intermediate result is 9. An imagined first control of −2
produces 12 at the end and leaves the real computation untouched.

## State and authority

The owner of a program is a region. Its initial handler predicts an outcome,
which can be as simple as an identity forecast for a new instrument. Issue a
request with `feedback_delay` and later supply the independently observed
terminal measurement. Follow [the rules for delayed feedback](feedback.md).
The host must know the schemas, address permissions, primitive set and search
space. It need not tell the learner which order was used.

Each primitive is a stateless region with inputs `value` and `action` and
output `value`. All primitives agree on the two schemas. The owner's direct
regional requirements equal the set of all candidate primitives. The owner
reads a starting value and one control per step. It writes a single forecast
with the value schema. The owner's dependency closure must fit the capacity.

```python
# Application fragment. Supply the host objects described on this page.
from itertools import product
from ipom import ProgramStudy

study = ProgramStudy(
    initial="start",
    actions=("first", "second"),
    outputs=("mid", "final"),
    candidates=tuple(product(("raiseBy", "scaleBy"), repeat=2)),
    max_loss=0.0,
    min_margin=0.01,
    budget=16,
)
change = book.acquire(
    head,
    image=image.digest,
    drivers=[driver],
    region="composition",
    learner=study,
)
change.check(reviewed_suite_bytes, review)
active = change.publish("trained").stamp
```

`initial` and `actions` are the owner's logical input roles. `outputs`
are concrete addresses for disposable trials. The application supplies a
trusted review function and separately identifies its source material.
The review must execute the new order to completion on the shadow. Returning
a passing check without exercising it cannot authorize a release.

The fit consumes all completed questions for a fresh owner once. For each
question the learner reconstructs the inputs actually used at issue time.
Every candidate runs in its own branch. Each terminal result is scored by
the mean squared error over batch lanes and output coordinates, then averaged
over questions. The best candidate must pass the absolute limit and beat the
runner-up by at least the requested margin. An exact tie always fails.
`Unresolved.assessment` contains the losses and margin for a rejected fit.
No rejected search changes the journal.

The example charges 2 questions × 4 orders × 2 steps = 16 batched calls.
The limit applies to search. Measure the cost of review, repeated proposals
and actual execution separately. Each batch lane supplies evidence for the
same order. The learner estimates no unknown order length or unlisted
primitive. Recognition of one order on training measurements alone does
not establish prediction quality on new inputs.

## Continue safely

```python
# Application fragment. Supply the host objects described on this page.
draft = book.edit(active, image=image.digest, drivers=[driver])
# Observe fresh inputs x, a and b here.
draft.begin_program("composition", "x", ("a", "b"), ("mid", "final"))
draft.advance_program()
cut = draft.commit("halfway").stamp
```

Keep the exact cut and image digest outside the database. After reopening,
provide the same approved driver implementations. The program reads its
current input addresses. Use fresh addresses or update an observation to
invalidate prior results before reusing its output slots.

```python
# Application fragment. Supply the host objects described on this page.
draft = book.edit(cut, image=expected_image, drivers=[driver])
while draft.execution is not None:
    draft.advance_program()
ack = draft.commit("completed", release="final")
```

An active `Execution` is an immutable view of the binding, starting revision
and completed step count. Its journal record depends on the active owner,
training evidence, inputs and intermediate results. The runtime checks the
entire binding on opening and before each step. A primitive advances its
clock only after a successful calculation. Restoring the plan runs no
primitive. A draft can contain any number of steps. Only the last committed
position survives a restart. Read a result externally through an
acknowledgement. If acknowledgement is lost, use `book.lookup` with the
same request identifier.

At most one program may be active per life. While it is active, finish or
call `interrupt_program(reason)` before issuing an answer, changing an
observation, learning, replacing a package, revoking support or starting
another program. Commit an interruption together with the changed facts.
It removes partial results and retains the cost of completed work. A stale
copy cannot publish over that commit. If an urgent event is waiting, the
host must prioritize the interruption.

For a counterfactual use `imagine_program` on an idle draft. It returns a
private session whose outputs carry the acquired owner's version and evidence.
Read it locally and cancel it. The alternate measurements, results and clocks
do not become facts. Once an owner has acquired a program, the old direct
forecast is disabled. The order remains compositional and interruptible.

This profile uses pure trusted local handlers. An arbitrary external side
effect in a handler would violate that contract. The journal cannot undo an
action taken outside the process. See [life and recovery](life.md) for the
boundaries of the transaction.
