# Learning after a prediction

A regional prediction is a claim. Only the owner can admit a subsequent measurement
that evaluates it. This protocol keeps the original inputs and the issuing version
available after the same workspace address has been reused.

Run [examples/learning.py](../examples/learning.py) to issue two predictions, reopen
the journal, receive two outcomes in reverse order, train a personal readout, review
the result and answer a fresh input.

## The boundary between inference and training

| Operation | Result |
| --- | --- |
| `draft.commit("p", release="value", feedback_delay=1)` | Issue a fresh inference. Record its exact input binding, tensors, source identities, role, mechanism version, generation and earliest eligible cut. |
| `draft.pending()` | List unresolved request IDs. A true flag means the measurement has arrived. |
| `draft.feedback(stamp, target, source="label-id")` | Check the historical issue and the current grant. Add one real outcome to the draft. |
| `draft.dismiss("p")` | Close the opportunity to use this example. Previously published history remains. |
| `draft.commit("events")` | Make new outcomes or dismissals durable. |
| `book.acquire(head, image=digest, drivers=drivers, region="meter", learner=rule)` | Fit a candidate from all received, unused outcomes for this region in issue order. |
| `candidate.check(material, test)` | Exercise the affected closure on an isolated copy. |
| `candidate.publish("update")` | Commit the new memory, support and consumption of the examples together against the same head. |

Use the original publication's **Stamp** to identify an outcome. The default
`feedback_delay=None` keeps a question out of training. A nonnegative integer
counts subsequent **committed publications** required before the draft receiving the
label may begin. Zero still requires a separate transaction. These are logical
clocks. Check wall-clock eligibility, measurement provenance and holdout policy in
the host. Keep issue identifiers, provenance records and outcomes from other lives
out of the application. The runtime cannot authenticate a sensor.

This profile accepts direct observations and stateless prediction handlers. A
derived input, recurrent prediction, imagined branch or ordinary response without a
declared opportunity is ineligible. Serve those through the ordinary
[life API](life.md). Receiving outcomes leaves the active model unchanged.
Incomplete groups cannot train. Resolve or explicitly dismiss outstanding questions
before changing their producer. Losing a commit acknowledgement calls for
`book.lookup(request)` before deciding to try again.

## Providing a learning rule

`Learner.bind(name, reviewed_bytes, update)` registers a trusted local function.
The function receives an isolated `RegionContext` and a tuple of `Example` values
ordered by publication. Each example has request, issue, eligibility and receipt
metadata, the original role-keyed input tensors, prediction and authorized target.
The learner normally returns a data-only `Personal` value. The driver receives a fresh
copy through `context.personal` on future calls. A new user of the static image
starts with `None`.

The state distinguishes associative memory, fitted parameters, program data
and optimizer state. Each application must validate the format and justify which
components it reads. Inference does not automatically call a learner. A custom
rule is responsible for its own numerical behavior, cost and evaluation. Use a
fresh regression suite with the relevant accuracy and retention criteria.
A successful transaction alone says nothing about future accuracy.

### Two readouts over the same features

```python
# Application fragment. Supply the host objects described on this page.
memory = DualReadout.empty(6, 2, batch=batch, penalty=0.01, rate=0.85)
memory = memory.update(features, outcomes)
quick, fitted = memory.predict(queries)
saved = memory.personal()
again = DualReadout.restore(saved)
```

Both inputs have shape `[batch, observations, width]`. Use finite FP32 or FP64
features and outcomes in [−1, 1]. Feature and target widths are at most 64.
Delta memory uses a unit key and the residual to the current estimate. The fitted
path uses [online ridge regression](online.md) on the raw features. Fast recall
can suffer interference. The two outputs stay separate so the caller can test
which one helps. Fit and prediction are differentiable. The published state is
detached.

Serving retains one matrix for fast associations and another for fitted weights.
The optimizer record stores the packed triangular factor and transformed targets
for further fitting. Storing serving coefficients has a cost. On restoration the
implementation checks them against a fresh triangular solve with fixed operand
layouts. The precision and environment must match the approved profile.

## Keep the current version after assessment

Sometimes the observed errors do not justify a new version. A trusted learner
may return `Retain("within tolerance")` instead of a new `Personal`. The owner
has to permit this explicitly. Neither an exception nor returning an identical
payload counts as a request to keep the current behavior.

```python
# Application fragment. Supply the host objects described on this page.
proposal = book.acquire(
    head,
    image=image.digest,
    drivers=drivers,
    region="meter",
    learner=rule,
    allow_retention=True,
)
if proposal.retention is not None:
    print(proposal.retention.reason)
proposal.check(suite, review)
ack = proposal.publish("assessment")
decision = book.learning_decision(ack.stamp, image=image.digest)
```

In both cases run a real review on a private copy before publishing. For
retention the review must exercise the original producer. A stale head,
unresolved feedback, an incompatible dependency or a failed review prevents
publication. A program study cannot opt into retention. For a manual withdrawal
without a learner assessment use `draft.dismiss`.

Retention closes the assessed questions in issue order. Their targets remain
in the evidence log. They do not enter the active skill's support. Existing
versions, carries, workspace values, sources and invocation counts survive.
The transaction advances the journal and records its own assessment. Later
withdrawal of an unused outcome does not retire the skill unless the same
source has another dependency path.

`learning_decision` requires the current head and exact image digest. It
describes the **most recent activation** and returns `None` if that activation
was not a learning action. An ordinary observation does not replace the record.
A subsequent release or reset replaces it. A decision records the rule and
code digest, prior and resulting versions, accepted request and observation
identifiers, and any retention reason. Check the current region status before
use. A later revocation can suspend behavior that was once active. Treat all
decision metadata as private. Keep reason strings short and free of user data.

## Corrections and scope

A private change alters the effective region identity and the identities of all
hard consumers. Independent regions retain their versions. Personal state is part
of the journal head. The static application image can keep its original digest.
Inspect both the approved image and the exact head when comparing users.

Correcting a current input supersedes its workspace value. Withdrawing a source
with `draft.revoke` also retires dependent outcome evidence, predictions and
learned state. Incompatible private updates are removed from the active graph.
The affected handler stays suspended across restarts. To return to the base
behavior, use a [reviewed reset](life.md) or stage a new approved release
with `discard=("meter",)` and check the result. A replacement cannot silently reuse a personal readout in a different
basis. Affected personal consumers require explicit disposition too.

The journal keeps earlier records for audit. This protocol does not establish
physical deletion or statistical unlearning of any separate model. Keep the
trusted learning implementation, training permissions, test material and
measurement sources outside the distributed application image.

A region can also acquire an [ordered program](sequence.md) from its measurements.

## Rebuilding one suspended profile

When only some of a profile's evidence was withdrawn, start again from
the original producer with all surviving authorized measurements. The
[calibration example](../examples/learning.py) includes a measurement
reviewed for retention. This measurement never becomes a training grant.

```python
# Application fragment. Supply the host objects described on this page.
draft = book.edit(prior, image=image.digest, drivers=drivers)
draft.revoke("outcome-1")
stopped = draft.commit("withdraw").stamp
plan = book.plan_rebuild(stopped, image=image.digest, region="meter", prior=prior)
# Check the owner, scope, surviving requests, observations and lost sources.
candidate = book.rebuild(plan, drivers=drivers, learner=learner, reason="invalid measurement")
candidate.check(material, review)
active = candidate.publish("refit").stamp
decision = book.learning_decision(active, image=image.digest)
```

Keep the accepted `prior` and `stopped` stamps outside the journal. This
operation is available immediately after a committed batch of withdrawals
alone. A separate process can open the stopped head. The previous cut
supplies the versioned edges of the old training grant. All example data
must still be authorized in the current head. The plan lists the previous
training record version (`origin`), initial producer, surviving request
and response IDs in issue order and the lost training sources. Revocation
can also cancel downstream responses outside the training set.

The host explicitly authorizes a new fit. `rebuild` recomputes the plan and
supplies the learner with no old personal state. Surviving examples must
come from the same application image and the producer that can be deployed
without the suspended profile. Only one local learner is supported.
No questions are reopened for ordinary training. The new decision identifies
the prior cut, withdrawn grants and reason. Test the new predictions and all
affected consumers before publication. A failed attempt leaves the original
suspension in force.

A later commit, mismatched grant or version, missing dependency, or empty
set of survivors closes this path. Review a reset, collect new measurements
or explicitly migrate the application. Host policy still governs deadlines,
the right to train again, causal relationships outside the journal and
whether survival of the observations is scientifically valid.
