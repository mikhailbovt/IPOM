# Continue a life across releases

A `SystemImage` supplies mechanisms. A `Life` binds one application and one owner to a
sequence of atomic publications. It keeps the image, evidence, workspace, private
carry and per-region clocks in the same journal. New processes need a verified head,
the expected image digest and the authorized local drivers. They can reopen the
system without the original image directory. When an image uses a
[layer store](storage.md), keep all referenced layers as well. Every execution
requires explicit access to that store.

Run [examples/lifetime.py](../examples/lifetime.py) for a complete CPU example.
It installs a release, issues a result, closes the file, upgrades one mechanism and
then returns to the old mechanism while keeping a newer observation.

## First admission

```python
# Application fragment. Supply the host objects described on this page.
with Life(path, owner="operator", application="instrument", create=True) as book:
    candidate = book.stage(book.head(), image, [driver])
    verdict = candidate.check(reviewed_test_bytes, regression)
    if not all(verdict.values()):
        raise RuntimeError(verdict)
    head = candidate.publish("initial-install").stamp
```

- The name must match the [application manifest](manifest.md). Choose the same
  memory profile for the image and the file. The default is `delta-v1`. For the
  full layout, set `memory="journal-v1"` on both. The choice stays fixed.
- The owner approves the candidate image and driver registry before staging.
  If a region declares support identifiers, provide the exact new material through
  `evidence={"sample-id": reviewed_bytes}`. Each name refers to one immutable body.
  An existing proof remains available until withdrawn. A proof, sensor event and
  transaction have distinct roles. Do not turn a prediction into a new source.
- The host supplies a trusted regression function. It receives an isolated
  `Window`, exercises every changed, active handler, and returns a nonempty mapping
  of named, strictly boolean checks. It must run at least one successful round,
  even for metadata changes. A failed or incomplete attempt clears prior approval.
  Test observations, state and predictions disappear when the callback returns.
  The approval records suite and trace digests, checked names and coverage.
  Keep the reviewed suite, criteria and expected data separately. A passing callback
  only certifies the criteria the application actually measured.
- Keep the returned `Stamp` and digest externally. Never treat a possibly replaced
  file as its own freshness authority. `head()` reports the local head.

## Execute and release

```python
# Application fragment. Supply the host objects described on this page.
with Life(path, owner="operator", application="instrument") as book:
    draft = book.edit(head, image=image.digest, drivers=[driver])
    draft.observe("reading", observation, source="sample-132")
    draft.run(Call("meter", {"x": "reading"}, {"y": "estimate"}))
    ack = draft.commit("request-132", release="estimate")
    if ack.response is not None:
        output = decode(ack.response)
    head = ack.stamp
```

A draft works against its pinned base. `read` and `explain` expose local previews.
`run` follows the [synchronous round contract](session.md). Only invoked regions
advance their clocks. A replacement observation corrects the old fact at that
address. The former fact's dependent predictions and private state expire. Give
distinct events distinct addresses when both must be current. `imagine` returns
a temporary branch for comparison. No branch is committed. Cancel a draft to
discard all of its operations.

`commit` binds observations, executed calls, invalidations and state changes to
the same revision. A release must identify a real inference produced by this
draft and still valid at commit. The journal rechecks the pinned head and entire
active graph in the write transaction. Use only the resulting response bytes to
authorize a delivery. They carry the owner, image, address, local revision and
tensor. Copies read earlier could already be obsolete.

A submitted draft is sealed. Retrying with the same request and release returns
the prior acknowledgement without the response. If the process died, use
`book.lookup(request)` and check the expected head before continuing. A known
request cannot authorize a repeat delivery. Different contents under the same
request raise `Conflict`. A stale writer must start again from a newly verified
base. External systems must acknowledge their own effects.

## Change a release

```python
# Application fragment. Supply the host objects described on this page.
proposal = book.stage(head, other, drivers, replaces=image.digest)
print(proposal.change.reset, proposal.change.removed)
proposal.check(reviewed_test_bytes, regression)
head = proposal.publish("change-17").stamp
```

Both admission and activation refer to the same base. Any intervening commit
makes activation conflict. Review the resulting transition before approving it.

| Field | Meaning |
| --- | --- |
| `changed` | Component declarations or dependencies that differ, including additions and removals |
| `removed` | Derived workspace slots no longer supported |
| `reset` | Regions that lost a materialized carry |
| `retained` | Regions with unchanged effective identities and continuing invocation counts |

A continuing region may lose carry derived from a changed upstream producer through
a workspace read. The invocation count remains historical. Changed regions start
from zero. Current observations must retain their address, entity and schema.
Changing units, changing batch size or erasing an observation during installation
requires an explicit conversion or a separate withdrawal. Automatic migration of
incompatible private tensors is disabled.

To roll back, submit the earlier authorized image as a new candidate against
the **current** head. Newer observations stay active. To withdraw a source, call
`draft.revoke(id)` and commit. Dependent results disappear and dependent
handlers stay disabled on restart. The original release can still be inspected.
An image that needs a withdrawn source cannot be admitted again.

## Operational limits

This local CPU profile uses one writer at a time, optimistic conflict detection,
passive clocks, trusted pure callbacks and a dedicated [journal](journal.md).
It validates and materializes the active image on each edit. Plan memory for the
original blocks, decoded tensors, contexts and shadow copy. Bound the active graph
to 4,096 records, every encoded block to 256 MiB and 100,000 nodes, including
metadata such as source sets and the per-commit operation log. Checkpoint before
these limits. Journal history grows with use. See [physical layouts](history.md).

For delayed outcomes, persistent readouts and explicitly supplied optimizer data,
see [personal learning](feedback.md). The runtime does not capture arbitrary Python
objects, external locks, pending background work or wall-clock timers. Retired bytes can remain in the journal.
Use appropriate access controls, retention rules and backups. Execution of
untrusted handlers and exactly-once remote actions require separate mechanisms.

The default physical store for `delta-v1` is `DeltaJournal`. For an explicit
alternative, see [row storage and verified copies](history.md#separate-the-encoding-from-block-placement)
for ordinary workloads, [interval storage](history.md#reusing-source-membership) for
long source histories and [shared storage](history.md#sharing-matrix-columns)
for repeated columns in large batched values.

## Reusing a verified parse

Set `prepared=True` on `Life` to retain bounded parse results for this connection.
The default is `False`. Both modes use the same files, stamps, callback order,
eligibility rules and transaction boundaries. Switching modes on reopen requires
no migration within the same engine version.

```python
# Application fragment. Supply the host objects described on this page.
with Life(path, owner=user, application=app, memory=layout, prepared=True) as life:
    draft = life.edit(stamp, image=expected, drivers=registry)
    # Run the desired rounds and either cancel or commit this draft.
    draft.cancel()
    print(life.preparation())
```

The journal still fetches every active record and its body during publication.
The physical representation must match the content address. A packed record
can reuse an expansion when its stored bytes are equal to the verified input.
The journal checks its digest, generation, source and current parents again.
Only a structural pass inside publication can skip conversion of a body after
a successful decode of that exact content. Snapshots and operators always get
freshly decoded payloads. No handler, permission check or output is memoized.
Each edit builds the live region set from current evidence and authorized drivers.
A new manifest must be restored against its pin and execution environment.

`preparation()` returns a detached report. Each of the four indexes stores at most
4,096 entries. The decoded header index is charged by input length up to 4 MiB.
The expansion index charges both packed and logical bytes up to 4 MiB.
A validated body costs one 64-character digest, up to 256 KiB across the index.
The feedback index charges each response's input length plus a 64-byte key,
up to 2 MiB. It retains names and a tuple of source labels. It stores no
prediction, target, tensor or permission. Each use checks the exact bytes
by digest, owner, active dependencies, labels and current support. A pending
question must still match its original bytes. Removing evidence takes effect
immediately even if the index still holds its metadata.
The current manifest is eligible up to 8 MiB of canonical bytes.
Measure resident memory separately from these accounting limits.
`python_bytes` estimates reachable Python storage once per object, using a
dictionary copy to estimate each mapping proxy's backing table. Include allocator
overhead, database pages, application code and temporary tensor copies in
deployment budgets. Calling the report walks the index, so keep it outside
time-sensitive steps. With preparation off, or after closing the book, the
report is empty. Names, versions and metadata can stay in memory until eviction
or close. Closing drops the references owned by the connection and does not
securely erase memory or invalidate Python objects still held by a caller.
