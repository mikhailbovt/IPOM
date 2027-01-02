# Physical layouts for the same life

A journal stores the evidence for one owner under one contract. The caller
controls access to the files. All layouts retain the full history, including
withdrawn values. Withdrawal invalidates their use. It does not erase them.

- `Journal` stores a self-contained logical frame for each revision.
- `DeltaJournal` records the changed versions and removals. It stores an anchor
  every 32 revisions and a separate, verified map for the live head. Payloads
  and logical identities are unchanged. Historical inspection can cost more.
- `RowDeltaJournal` uses the exact same delta encoding and checkpoint interval.
  It stores each block in a row and maintains a separate index for its digest.
  This can reduce page overflow for medium blocks. The extra index can increase
  the size of a history dominated by short records.
- `IntervalJournal` stores intervals of source membership for the control
  records of a `Life`. Choose it when many revisions share a growing set of
  sources. Reconstructing that set costs additional time.
- `SharedJournal` also reuses matching columns of large batched workspace
  values and releases. This can reduce storage for composited observations.
- `TraceJournal` additionally shares whole matrices in recorded events with
  workspace slots and other events in the same file.
- All layouts reconstruct a logical frame before checking its digest. Verification
  detects inconsistencies relative to known stamps. The database alone does
  not establish who authored a change or protect against rollback of a whole
  file. Retain the expected head in a separately trusted location.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from ipom import DeltaJournal, Journal, Record, copy_journal

with TemporaryDirectory() as folder:
    root = Path(folder)
    scope = dict(owner="mill", contract="gauges-v1")
    with Journal(root / "old.db", **scope, create=True) as current:
        head = current.snapshot().stamp
        ack = current.publish(
            head,
            "visit-1",
            {
                "sample": Record("observation", "kg", 40.0, source="scale-1"),
                "estimate": Record("inferred", "kg", 39.5, ("sample",)),
            },
            release="estimate",
        )
        copy_journal(current, root / "new.db", expected=ack.stamp, target=DeltaJournal)
    with DeltaJournal(root / "new.db", **scope) as journal:
        assert journal.verify() == ack.stamp
        assert journal.lookup("visit-1").response is None
        snapshot = journal.snapshot(expected=ack.stamp)
        assert snapshot.read("estimate", "kg") == 39.5
```

## Migration and recovery

1. Pause publication and record the trusted current stamp. Back up the source
   under exclusive administrative control. Keep its contract and package versions.
2. In a private local directory on a filesystem supporting hard links, use
   `copy_journal` with a new destination. The routine verifies the source,
   checks the staged database and rechecks the source head before installing.
   The target must be absent, including any leftover SQLite sidecars.
3. Open the new file with its declared layout and verify the known stamp.
   Make it the sole authoritative writer. Concurrent writable copies of one
   life may produce divergent histories. The library does not merge them.
4. To return to the full layout after more changes, perform another migration
   from the current verified head to a new path, with `target=Journal`.
   Reopening the original file would discard subsequent changes.

A crash may leave a private staging directory. Check the installed destination
and its stamp before switching writers or removing staging data. Keep SQLite
rollback sidecars with their database during recovery. Process interruption
tests do not certify power-loss durability on every filesystem. The data files
contain personal history. Apply the same retention and access controls to
archives, copies, logs and staging areas as to the active database.

## Separate the encoding from block placement

| Memory policy | Physical store | File format | Selection |
| --- | --- | ---: | --- |
| `journal-v1` | `Journal` | 1 | Default for this policy |
| `delta-v1` | `DeltaJournal` | 2 | Default for this policy |
| `delta-v1` | `RowDeltaJournal` | 3 | Explicit |
| `delta-v1` | `IntervalJournal` | 4 | Explicit |
| `delta-v1` | `SharedJournal` | 5 | Explicit |
| `delta-v1` | `TraceJournal` | 6 | Explicit |

The delta stores have distinct layout markers. Each opens its own format.
Within the same release, a trusted owner can switch placement for
a live system by copying its entire history with a pinned head. The memory policy
and application manifest stay fixed.

```python
# Application fragment. Supply the host objects described on this page.
from ipom import DeltaJournal, Life, RowDeltaJournal

scope = dict(owner=user, application=app, memory="delta-v1")
with Life(original, storage=DeltaJournal, **scope) as source:
    source.copy_storage(new_path, expected=trusted_stamp, target=RowDeltaJournal)
with Life(new_path, storage=RowDeltaJournal, **scope) as moved:
    assert moved.storage is RowDeltaJournal
    assert moved.verify() == trusted_stamp
    draft = moved.edit(trusted_stamp, image=image_digest, drivers=drivers)
    draft.cancel()
```

`Life.copy_storage` refuses a change to the manifest's memory policy. Raw
`copy_journal` can create an administrative archive under another policy, but
does not amend a deployment or change its environment digest. An archive alone
does not authorize execution. Moving files between engine releases requires
a separate, validated release migration. Keep the original writable only
until the cutover. Retain a trusted record of the active path and its layout.

## Reusing source membership

Use `storage=IntervalJournal` when creating a life or `target=IntervalJournal`
when migrating it. Reopen with the same storage class and `memory="delta-v1"`.
Markers 2 and 3 remain valid choices for short histories.

Suppose each revision introduces one source. Listing all the names again
at every revision writes a quadratic number of names. Format 4 records a
half-open interval for each uninterrupted membership in the live or retired
set of a newly stored control block. Repeated identical blocks refer to
their first representation. Only the journal reads these coordinates.
Applications get the same ordered lists, version stamps and release bytes.

The database updates the intervals, record blocks and head in one transaction.
Each read reconstructs the complete logical bytes and checks their digest.
A prepared connection still reads the intervals. The normal per-block size and
node limits apply to the expanded data. Reading the head costs at least the
size of its current lists. Full verification may take quadratic time. If most
names change every time, interval storage can also grow quadratically.
In format 4, other payloads keep the row encoding. Measure full verification,
peak memory and commit time on a representative copy before switching writers.

## Sharing matrix columns

Choose `storage=SharedJournal` or migrate with `target=SharedJournal`.
This layout adds one level of exact byte references within one file to the
interval layout. It can help when a workspace value reuses a large observation
and an outgoing packet appends that value unchanged to a command.

For a two-dimensional workspace, carry or dispatch value of at least 4096
bytes and at most 4096 rows, the writer looks for a sequence of matching
columns at the right edge. A short suffix narrows the search. At most eight
candidate widths are checked per part. An exact match is required. The
format uses at most eight raw parts per value. Parts contain bytes only.
Every read validates them and the hash of the fully assembled logical body.

Data order affects which fragments can be reused. A verified copy visits
dependencies in publication order, preserving opportunities for reuse.
During migration this takes additional reads of the changed headers and
memory for parent names in the current graph. Unrelated data can grow
because the table, index and references have a cost. A missing or damaged
part can affect every value using it. Test recovery and retain independent
backups. Each workspace read still returns its own authorized tensor. No
source or access right is inherited through byte sharing. Revocation
invalidates descendants while retaining the audit history. There is no
cross-file sharing, reference counting or automatic removal of old data.

## Sharing observations with events

Choose `storage=TraceJournal` when your events record large inputs that
also appear verbatim in workspace slots. Use `target=TraceJournal` to copy
a verified journal. This format uses the same interval index and matrix
column references. It also stores up to sixteen whole two-dimensional
tensors per interval record in the segment table. The same minimum byte
size and maximum row count apply. Positions come from the encoder. An
unrelated string that happens to contain the same bytes stays inline.

A matrix that only matches part of a previous event may still be stored
in full. Sparse histories, small events and overwritten inputs can show
very little benefit. The complete event is reconstructed on every read.
Benchmark the sustained write path and the cost of verification on restart.
An earlier reader cannot open this layout. To downgrade the layout, make
a new verified copy before switching readers. Application and environment
compatibility still need to be established separately.
