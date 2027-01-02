# Durable evidence and continuation

Use a journal when a life needs to survive a process boundary. The application
declares its immutable contract, checks the content of incoming observations
and chooses schema identifiers. Each transaction binds the complete active
set of named records to one generation. The head of W can advance many times
under one fixed model contract.

```python
from ipom import Journal, Record, decode

with Journal("example.db", owner="client", contract="reader-v1", create=True) as db:
    previous = db.snapshot().stamp
    published = db.publish(
        previous,
        "request-1",
        {
            "input": Record("observation", "scalar", 5, source="sample-1"),
            "answer": Record("inferred", "scalar", 10, ("input",)),
        },
        release="answer",
    )
    assert decode(published.response) == 10

with Journal("example.db", owner="client", contract="reader-v1") as db:
    assert db.lookup("request-1").response is None
    view = db.snapshot(expected=published.stamp)
    assert view.read("input", "scalar") == 5
    receipt = db.publish(view.stamp, "withdraw", {}, drop=("input",))
    assert receipt.removed == ("answer", "input")
    assert db.verify() == receipt.stamp
```

## Commit semantics

- An application chooses an idempotency key before starting a write. Keep
  the base stamp, request and original intent until the outcome is known.
  Retry the same request with the same contents or call `lookup`. A known
  request returns its original receipt without issuing the response again.
  Different contents under one key raise `Conflict`. A new request needs the
  exact current stamp, even for two clients on the same machine.
- Complete all related changes in one publication. Bind observations and
  base packages to unique source versions. Replacing or dropping an address
  removes every downstream record unless recomputed in the same transaction.
  The receipt lists names that disappeared. Replacements keep a name and
  receive fresh version identifiers. Unaffected names retain their identities.
- Declare the *entire* dependency set. Name the source of the weights, the
  observations, permissions, control signals and schemas that affect a
  decision. The journal checks the graph and its versions. It cannot infer
  a dependency omitted by an application. Retiring an observation prevents
  future reads through the active graph. Its historical bytes remain on disk.
  This is logical withdrawal, not physical erasure or unlearning.
- An imagined record requires a branch. Its descendants must stay within
  that alternative. To record an observation, supply a separately verified
  input. Only a current inference is eligible for release. Read response
  bytes from the first acknowledgement of a release. They were revalidated
  inside the publishing transaction. A stored snapshot by itself does not
  authorize a later effect.
- Global parameters, a running stream, optimizer moments, sample cursors,
  random generator states and pending operations are distinct records. Bind
  each to the versions it consumes. Changing a model may retire the stream
  while leaving its original observations intact. To roll back, re-admit a
  verified prior implementation over current facts with a new publication
  identifier. Never replace a live database with an old copy.

## Persistence boundary

This local profile uses SQLite, the rollback journal and full synchronization.
Keep all SQLite side files together after a crash. Use an offline copy of a
closed store or a verified backup procedure. A failed commit can have an
uncertain result from the caller's perspective. Resolve it before attempting
another update. Remote delivery and external actions need their own
acknowledgement protocol. Application identity and incoming source validation
are the responsibility of trusted local code. A digest detects inconsistent
bytes. Protection against replacement of the entire store requires a trusted
external anchor and access control.

A snapshot verifies all live records. `verify()` additionally checks every
generation and all retired payloads it references. The current graph is
bounded at 4,096 records. Historical storage can grow without bound. The
reference implementation favors full revalidation over high write throughput.

## Encoding

`encode` and `decode` accept finite floats, signed 64-bit integers, booleans,
UTF-8 strings, bytes, null, lists, string-key dictionaries and dense finite CPU
tensors. The first version stores contiguous little-endian tensor values.
Autograd graphs, aliases, device placement and layout are not preserved.
A snapshot block is limited to 256 MiB, 100,000 values, 48 levels and 16
tensor dimensions. Split large models into named blocks. Serialized data
contains no Python callables. Restore only under the expected schema and
explicitly validate application-specific shapes, ranges and permissions.

## Inspecting a historical cut

Keep a returned Stamp for later review. Calling `journal.review(stamp)`
returns an immutable table of versions, source IDs, branch labels, creation
generations, schemas and exact parent versions at that cut. A later observation
does not appear in an earlier inspection. The `issued` field is only a historical
address. It provides no response bytes and no current authorization.

Review validates the selected header, its immediate links, active contents and
dependencies in a read transaction. It does not verify the entire chain or
supply a trusted freshness anchor. Use `verify()` for all history. Use
`snapshot()` and `publish()` to interact with the current state. An archive
can retain sensitive metadata and retired data. Revocation changes what can
be used, and does not promise physical deletion.
