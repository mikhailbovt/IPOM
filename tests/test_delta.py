"""Logical identity across two storage formats, including retired evidence."""

import sqlite3

import pytest
import torch

from ipom import Conflict, Corrupt, DeltaJournal, Journal, Record, copy_journal, decode

OPTIONS = {"owner": "engineer", "contract": "room 1.2"}


def edit(t):
    name = f"sensor{t % 3}"
    data = torch.tensor([t, t + 3], dtype=torch.double)
    return {
        name: Record("observation", "pressure", data, source=f"meter.{t}"),
        "hidden": Record("state", "carry", data * -1, (name,)),
        "option": Record("imagined", "forecast", 7, ("hidden",), branch="north"),
        "answer": Record("inferred", "report", t, ("hidden",)),
    }


@pytest.mark.parametrize("before", [DeltaJournal, Journal])
@pytest.mark.parametrize("target", [DeltaJournal, Journal])
def test_round_trip(tmp_path, before, target):
    src, dst = tmp_path / "source.db", tmp_path / "copy.db"
    with before(src, **OPTIONS, create=True) as first:
        initial = first.snapshot().stamp
        stamps = [initial]
        for t in range(67):
            ack = first.publish(stamps[-1], str(t), edit(t), release="answer")
            assert decode(ack.response) == t
            stamps.append(ack.stamp)
        removed = first.publish(stamps[-1], "drop", {}, drop=("sensor0",))
        assert set(removed.removed) == {"sensor0", "hidden", "answer", "option"}
        stamps.append(removed.stamp)
        assert copy_journal(first, dst, expected=stamps[-1], target=target) == first.verify()
        with target(dst, **OPTIONS) as second:
            assert first.snapshot().versions == second.snapshot().versions
            for t in (0, 1, 2, 30, 31, 32, 33, 34, 62, 63, 64, 65, 66, 67, 68):
                assert second.review(stamps[t]) == first.review(stamps[t])
            assert second.lookup("66").response is None
            retry = second.publish(stamps[-3], "66", edit(66), release="answer")
            assert retry.repeated and retry.response is None
            assert first.publish(stamps[-1], "future", edit(99), release="answer") == (
                second.publish(stamps[-1], "future", edit(99), release="answer")
            )
            assert first.verify() == second.verify()


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
def test_no_replace(tmp_path, suffix):
    path = tmp_path / "target.db"
    previous = tmp_path / (path.name + suffix)
    previous.write_bytes(b"original")
    with (
        Journal(tmp_path / "root.db", **OPTIONS, create=True) as db,
        pytest.raises(FileExistsError),
    ):
        copy_journal(db, path, expected=db.verify(), target=DeltaJournal)
    assert previous.read_bytes() == b"original"


@pytest.mark.parametrize("storage", [DeltaJournal, Journal])
def test_only_the_current_owner_and_stamp(tmp_path, storage):
    a = tmp_path / "a.db"
    b = tmp_path / "b.db"
    with storage(a, **OPTIONS, create=True) as db:
        before = db.snapshot().stamp
        after = db.publish(before, "arrive", edit(1)).stamp
        with pytest.raises(Conflict):
            copy_journal(db, b, expected=before, target=DeltaJournal)
        assert not b.exists() and db.verify() == after
        with pytest.raises(Conflict):
            db.publish(after, "illegal", {}, release="option")
        with pytest.raises(Conflict):
            db.publish(after, "other", edit(1))
        with pytest.raises(ValueError):
            db.publish(after, "promote", {"r": Record("inferred", "output", 1, ("option",))})
        for kind in (DeltaJournal, Journal):
            with pytest.raises(Conflict):
                kind(a, owner="other", contract=OPTIONS["contract"])
        wrong = Journal if storage is DeltaJournal else DeltaJournal
        with pytest.raises(Conflict):
            wrong(a, **OPTIONS)


@pytest.mark.parametrize("place", ["history", "blocks", "headmap", "latest", "request", "source"])
def test_corruption(tmp_path, place):
    path = tmp_path / "live.db"
    with DeltaJournal(path, **OPTIONS, create=True) as db:
        last = db.publish(db.snapshot().stamp, "confirmed", edit(1)).stamp
    sql = {
        "history": "UPDATE history SET data=substr(data,1,10) WHERE generation=1",
        "blocks": "UPDATE blocks SET data=x'0211'",
        "headmap": "UPDATE headmap SET names=x'00000000'",
        "latest": "UPDATE latest SET generation=0",
        "request": "UPDATE history SET request='other' WHERE generation=1",
        "source": "DELETE FROM sources",
    }
    con = sqlite3.connect(path)
    try:
        con.execute(sql[place])
        con.commit()
    finally:
        con.close()
    with pytest.raises(Corrupt), DeltaJournal(path, **OPTIONS) as db:
        db.review(last)


@pytest.mark.parametrize("i", [1, 2, 3, 7, 10, 16])
def test_detect_withdrawn_history_damage(tmp_path, i):
    path = tmp_path / "live.db"
    with DeltaJournal(path, **OPTIONS, create=True) as db:
        head = db.verify()
        for t in range(17):
            head = db.publish(head, str(t), edit(t)).stamp
        db._db.execute("UPDATE history SET data=x'02' WHERE generation=?", (i,))
        with pytest.raises(Corrupt):
            db.verify()
        with pytest.raises(Corrupt):
            copy_journal(db, tmp_path / "new.db", expected=head, target=Journal)
        assert not (tmp_path / "new.db").exists()


@pytest.mark.parametrize("kind", ["training", "intent", "state", "program", "inferred"])
def test_exact_user_dictionary(tmp_path, kind):
    name = "channel" * 100
    payload = dict(name=name, at=1, life="00", body="00", kind="base", parents={}, branch=None)
    with DeltaJournal(tmp_path / "state.db", **OPTIONS, create=True) as db:
        changes = {
            name: Record("base", "identity", 5, source="input"),
            "object": Record(kind, "typed", payload, (name,)),
        }
        db.publish(db.snapshot().stamp, "memo", changes)
        head = db.snapshot(expected=db.verify())
        assert head.read("object", "typed") == payload
