"""Evidence frames may share exact payloads without sharing rights or tensor owners."""

import sqlite3

import pytest
import torch

from ipom import Conflict, Corrupt, Record, SharedJournal, TraceJournal, copy_journal, encode
from ipom._prepared import Prepared

SCOPE = dict(owner="bench", contract="collector")
CELL = "ipom-cell-v1"
CONTROL = "ipom-frame-v1"


def observed(x):
    return Record("observation", CELL, {"value": x}, source="sample")


def trace(data):
    return Record(
        "state", CONTROL, {"live": ["a", "b"], "retired": ["c"], **data}, ("observation",)
    )


def events(db):
    return db._db.execute("SELECT digest,data FROM blocks WHERE substr(data,1,1)=x'02'").fetchall()


@pytest.mark.parametrize("size", [0, 1, 2, 15, 16, 17, 44])
@pytest.mark.parametrize("prepared", [False, True])
def test_bounds_and_order(tmp_path, size, prepared):
    items = [torch.full((16, 64), float(i)).T for i in range(size)]
    x = torch.zeros(64, 16)
    with TraceJournal(tmp_path / "one", create=True, **SCOPE) as db:
        if prepared:
            db._prepared = Prepared()
        # Include equal bytes inside an opaque value as well as values before,
        # between and after the interval fields.
        control = trace(
            dict(a=items[:1], b=encode(x), log=[{"value": t} for t in items[1:3]], z=items[3:])
        )
        step = db.publish(db.verify(), "first", {"observation": observed(x), "control": control})
        [(_, v)] = events(db)
        assert v[17] == min(16, size)
        assert db._db.execute("SELECT count(*) FROM segments").fetchone() == (
            max(1, min(size, 16)),
        )
        assert encode(db.snapshot().read("control", CONTROL)) == encode(control.value)
        db.snapshot().read("observation", CELL)["value"].fill_(2)
        assert encode(db.snapshot().read("control", CONTROL)) == encode(control.value)
        assert db.verify() == step.stamp
        copy_journal(db, tmp_path / "two", expected=step.stamp, target=SharedJournal)
    with SharedJournal(tmp_path / "two", **SCOPE) as original:
        assert encode(original.snapshot().read("control", CONTROL)) == encode(control.value)
        copy_journal(original, tmp_path / "three", expected=step.stamp, target=TraceJournal)
    for name in ("one", "three"):
        with TraceJournal(tmp_path / name, **SCOPE) as db:
            assert db.verify() == step.stamp
            assert encode(db.snapshot().read("control", CONTROL)) == encode(control.value)
            assert events(db)[0][1] == v
            ack = db.publish(step.stamp, "revoke", {}, drop=("observation",))
            assert sorted(ack.removed) == ["control", "observation"]
            assert not db.snapshot().records
            with pytest.raises(Conflict):
                db.publish(ack.stamp, "again", {"observation": observed(x)})
            assert db.verify() == ack.stamp


def test_only_eligible_matrices(tmp_path):
    x = torch.ones(128)
    others = [
        x,
        None,
        bytes(8200),
        torch.ones(4097, 2),
        torch.zeros(0, 99),
        torch.ones(32, 32, 32),
        torch.zeros(1, 4095, dtype=torch.uint8),
    ]
    with TraceJournal(tmp_path / "file", **SCOPE, create=True) as db:
        record = trace(dict(log=others))
        stamp = db.publish(
            db.verify(), "first", {"observation": observed(x), "control": record}
        ).stamp
        assert events(db)[0][1][17] == 0
        assert db._db.execute("SELECT count(*) FROM segments").fetchone() == (0,)
        assert encode(db.snapshot().read("control", CONTROL)) == encode(record.value)
        assert db.verify() == stamp


@pytest.mark.parametrize("offset", [17, 18, 22, 26, 30, 62, 74, "payload", "lost"])
def test_failed_publication_and_orphan_extent(tmp_path, offset):
    with TraceJournal(tmp_path / "db", **SCOPE, create=True) as db:
        db._prepared = Prepared()
        origin = db.verify()
        append = db._append

        def corrupt(*args):
            stamp = append(*args)
            if offset == "payload":
                db._db.execute("UPDATE segments SET data=zeroblob(length(data))")
            elif offset == "lost":
                db._db.execute("DELETE FROM segments")
            else:
                [(digest, raw)] = events(db)
                bogus = raw[:offset] + bytes([raw[offset] ^ 255]) + raw[offset + 1 :]
                db._db.execute("UPDATE blocks SET data=? WHERE digest=?", (bogus, digest))
            return stamp

        x = torch.randn(32, 32)
        submission = {
            "observation": observed(torch.ones(1)),
            "control": trace(dict(log=[x, x.flip(1)])),
        }
        db._append = corrupt
        with pytest.raises(Corrupt):
            db.publish(origin, "first", submission)
        assert not events(db) and not db._db.execute("SELECT * FROM segments").fetchall()
        assert db.verify() == origin
        db._append = append
        head = db.publish(origin, "again", submission).stamp
        assert db.verify() == head
        db._save_segment(1, bytes(5000))
        with pytest.raises(Corrupt):
            db.verify()


@pytest.mark.parametrize(
    "original,wrong", [(TraceJournal, SharedJournal), (SharedJournal, TraceJournal)]
)
def test_marker_alone_is_not_a_migration(tmp_path, original, wrong):
    path = tmp_path / "db"
    with original(path, **SCOPE, create=True):
        pass
    with sqlite3.connect(path) as handle:
        handle.execute("UPDATE identity SET format=?", (wrong._disk,))
    handle.close()
    with pytest.raises(Corrupt):
        wrong(path, **SCOPE)


def test_migrate_in_publication_order_even_with_a_retained_parent(tmp_path):
    x = torch.randn(16, 1000)
    prefix = torch.ones(16, 5)
    y = torch.cat((prefix, x), 1)
    with TraceJournal(tmp_path / "from", **SCOPE, create=True) as book:
        first = book.publish(book.verify(), "base", {"outside": observed(torch.ones(3))})
        second = book.publish(
            first.stamp,
            "second",
            {
                "aaa": Record("inferred", CELL, {"value": y}, ("outside", "zzz")),
                "zzz": Record("state", CELL, {"value": x}, ("outside",)),
            },
            release="aaa",
        )
        third = book.publish(
            second.stamp,
            "replace",
            {
                "aaa": Record("state", CELL, {"value": x}, ("outside",)),
            },
            drop=("zzz",),
        )
        copy_journal(book, tmp_path / "to", expected=third.stamp, target=TraceJournal)
        with TraceJournal(tmp_path / "to", **SCOPE) as other:
            assert other.verify() == book.verify() == third.stamp
            for table in ("segments", "blocks"):
                query = "SELECT * FROM " + table + " ORDER BY digest"
                assert book._db.execute(query).fetchall() == other._db.execute(query).fetchall()
            assert other._db.execute("SELECT width FROM segments ORDER BY width").fetchall() == [
                (20,),
                (4000,),
            ]
