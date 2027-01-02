"""Source sets may share storage, never authority or unverified reads."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from ipom import (
    Conflict,
    Corrupt,
    DeltaJournal,
    IntervalJournal,
    Journal,
    Life,
    Record,
    RowDeltaJournal,
    copy_journal,
    decode,
    encode,
)

OWNER = {"owner": "operator", "contract": "source-set"}
SCOPE = {"owner": "client", "application": "sensors", "storage": IntervalJournal}
SCHEMA = "ipom-frame-v1"


def _fixture():
    spec = spec_from_file_location("fixture", Path(__file__).with_name("test_life.py"))
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


sensor = _fixture()


def publish(db, i, value, *, schema=SCHEMA, key="control"):
    records = {
        "root": Record("observation", "signal", i, source=f"seen-{i}"),
        key: Record("state", schema, value, ("root",)),
        "answer": Record("inferred", "count", i, (key,)),
    }
    ack = db.publish(db.snapshot().stamp, f"request-{i}", records, release="answer")
    assert decode(ack.response) == i
    assert encode(db.snapshot().read(key, schema)) == encode(value)
    return ack.stamp


def state(live, retired, **kwargs):
    return dict(live=live, retired=retired, **kwargs)


def periods(db):
    return db._db.execute("SELECT * FROM periods ORDER BY label,start").fetchall()


@pytest.mark.parametrize("old", [Journal, DeltaJournal, RowDeltaJournal, IntervalJournal])
def test_both_directions_and_reused_blocks(tmp_path, old):
    first = tmp_path / "initial.db"
    new = tmp_path / "fresh.db"
    last = tmp_path / "returned.db"
    names = sorted(["alpha", "b", "a1", "a", "\u03b4", "\U0001f98b", "\u00e9", "e\u0301"])
    mixed = state(names, [], branch={"live": ["nested"]}, mirror=torch.eye(4), stamp=True)
    examples = [
        state([], []),
        mixed,
        state([], names),
        mixed,
        state(["c"], ["a"]),
        state([], []),
        state(names, ["other"]),
        state(["a"], []),
    ]
    examples.extend(state(names, [], i=i) for i in range(69))
    with old(first, **OWNER, create=True) as a:
        stamps = [publish(a, i, x) for i, x in enumerate(examples)]
        tip = a.verify()
        assert copy_journal(a, new, expected=tip, target=IntervalJournal) == tip
        with IntervalJournal(new, **OWNER) as b:
            assert a.snapshot().versions == b.snapshot().versions
            for stamp in stamps:
                assert a.review(stamp) == b.review(stamp)
            assert len(periods(b)) < len(examples)
            assert b.lookup("request-1").response is None
            edited = publish(b, 91, state(["new"], names))
            assert publish(a, 91, state(["new"], names)) == edited
            assert copy_journal(b, last, expected=edited, target=old) == edited
        with old(last, **OWNER) as c:
            assert c.verify() == a.verify() == edited
            assert c.review(edited) == a.review(edited)
            assert c.review(stamps[2]) == a.review(stamps[2])


@pytest.mark.parametrize(
    "value",
    [
        33,
        None,
        {},
        {"live": []},
        state(1, []),
        state([], [True]),
        state(["b", "a"], []),
        state(["x"], ["x"]),
        state(["a", "a"], []),
        state([""], []),
        state(["\0"], []),
        state(["a" * 257], []),
        state([], [["mixed"]]),
        state([b"name"], []),
    ],
)
def test_unrelated_data_retains_its_exact_value(tmp_path, value):
    with IntervalJournal(tmp_path / "db", **OWNER, create=True) as db:
        publish(db, 0, value)
        publish(db, 1, state(["a"], []), schema="other")
        publish(db, 2, state(["b"], []), key="other")
        assert not periods(db)
        assert db.verify() == db.snapshot().stamp


@pytest.mark.parametrize("layout", [Journal, DeltaJournal, RowDeltaJournal])
def test_layout_change_requires_a_copy(tmp_path, layout):
    path = tmp_path / "one"
    with IntervalJournal(path, **OWNER, create=True) as db:
        publish(db, 0, state(["start"], []))
        with pytest.raises(Conflict):
            layout(path, **OWNER)
        db._db.execute("UPDATE identity SET format=?", (layout._disk,))
        with pytest.raises((Corrupt, ValueError)):
            layout(path, **OWNER)


def test_boundaries_on_first_occurrence_not_every_reference(tmp_path):
    with IntervalJournal(tmp_path / "db", **OWNER, create=True) as db:
        publish(db, 0, state(["d"], []))
        publish(db, 1, state([], ["d"]))
        publish(db, 2, state(["d"], []))  # duplicate content
        publish(db, 3, state(["c", "d"], []))
        assert periods(db) == [
            (b"c", 4, None, 0),
            (b"d", 1, 2, 0),
            (b"d", 2, 4, 1),
            (b"d", 4, None, 0),
        ]
        assert db.verify().generation == 4


def test_historical_damage_and_spurious_future_boundary(tmp_path):
    with IntervalJournal(tmp_path / "db", **OWNER, create=True) as db:
        publish(db, 0, state(["d"], []))
        last = publish(db, 1, state(["c"], []))
        db._db.execute("UPDATE periods SET stop=8 WHERE label=?", (b"c",))
        with pytest.raises(Corrupt):
            db.verify()
        db._db.execute("UPDATE periods SET stop=NULL WHERE label=?", (b"c",))
        assert db.verify() == last
        db._db.execute("DELETE FROM periods WHERE label=?", (b"d",))
        assert db.snapshot().stamp == last
        with pytest.raises(Corrupt):
            db.verify()
        with pytest.raises(Corrupt):
            copy_journal(db, tmp_path / "broken", expected=last, target=RowDeltaJournal)
        assert not (tmp_path / "broken").exists()


@pytest.mark.parametrize(
    "target", ["name", "status", "prefix", "truncate", "tag", "origin", "erase"]
)
@pytest.mark.parametrize("prepared", [False, True])
def test_abort_transaction_and_repeat(tmp_path, target, prepared):
    one = sensor.image()
    with Life(tmp_path / "sensors", create=True, prepared=prepared, **SCOPE) as book:
        stamp = sensor.start(book, one)
        edit = book.edit(stamp, image=one.digest, drivers=sensor.drivers())
        edit.observe("a", sensor.V * 2, source="incoming")
        edit.run(sensor.L)
        db = book._journal
        before = periods(db)
        original = db._append

        def damage(*args):
            head = original(*args)
            if target == "name":
                db._db.execute("UPDATE periods SET label=? WHERE label=?", (b"wrong", b"incoming"))
            elif target == "status":
                db._db.execute("UPDATE periods SET retired=1 WHERE label=?", (b"incoming",))
            elif target == "erase":
                db._db.execute("DELETE FROM periods WHERE label=?", (b"incoming",))
            else:
                raw, digest = db._db.execute(
                    "SELECT data,digest FROM blocks WHERE substr(data,1,9)=?",
                    (b"\x02" + head.generation.to_bytes(8, "big"),),
                ).fetchone()
                broken = {
                    "prefix": raw[:9] + bytes([255]) * 4 + raw[13:],
                    "truncate": raw[:12],
                    "tag": b"\x07" + raw[1:],
                    "origin": raw[:1] + stamp.generation.to_bytes(8, "big") + raw[9:],
                }[target]
                db._db.execute("UPDATE blocks SET data=? WHERE digest=?", (broken, digest))
            return head

        db._append = damage
        with pytest.raises(Corrupt):
            edit.commit("next", release="p")
        assert periods(db) == before
        assert book.lookup("next") is None and book.verify() == stamp
        db._append = original
        ack = edit.commit("next", release="p")
        assert ack.response and book.verify() == ack.stamp
        assert edit.commit("next", release="p").response is None


@pytest.mark.parametrize("prepared", [False, True])
def test_two_connections_migration_and_revocation(tmp_path, prepared):
    path = tmp_path / "source"
    one = sensor.image()
    with Life(path, create=True, prepared=prepared, **SCOPE) as book:
        stamp = sensor.start(book, one)
        with Life(path, prepared=prepared, **SCOPE) as rival:
            stale = rival.edit(stamp, image=one.digest, drivers=sensor.drivers())
            stale.run(sensor.L)
            edit = book.edit(stamp, image=one.digest, drivers=sensor.drivers())
            edit.revoke("blue")
            now = edit.commit("withdraw").stamp
            with pytest.raises(Conflict):
                stale.commit("lose", release="p")
            assert rival.verify() == book.head() == now
            assert rival.lookup("lose") is None
        dst = tmp_path / "ordinary"
        assert book.copy_storage(dst, expected=now, target=RowDeltaJournal) == now
    with Life(dst, owner="client", application="sensors", storage=RowDeltaJournal) as other:
        assert other.verify() == now
        draft = other.edit(now, image=one.digest, drivers=sensor.drivers())
        assert draft.addresses() == ("a", "b", "q")
        with pytest.raises(ValueError):
            draft.observe("a", sensor.V, source="blue")
        with pytest.raises(KeyError):
            draft.run(sensor.L)
        draft.cancel()
        assert other.copy_storage(tmp_path / "again", expected=now, target=IntervalJournal) == now
    with Life(tmp_path / "again", **SCOPE) as final:
        assert final.verify() == now
        assert final.lookup("predict").response is None


def test_aggregate_binary_lengths_and_empty_lists(tmp_path):
    names = sorted(
        {"z" * i for i in range(1, 257)}
        | {
            "\U0001f320" * 256,
            "\u00f1" * 128,
            "\u00ff" * 255,
            "\u754c" * 171,
            "a|b,c",
            "a||b",
            'q"uote',
            "\u0300",
            "e.\u0301",
        }
    )
    with IntervalJournal(tmp_path / "history", **OWNER, create=True) as db:
        for i, active in enumerate((0, 1, 257, len(names))):
            item = state(names[:active], names[active:], i=i)
            saved = encode(item)
            publish(db, i, item)
            assert encode(item) == saved
        assert db.verify().generation == 4


def test_raw_publication_remains_authoritative(tmp_path, monkeypatch):
    with IntervalJournal(tmp_path / "history", **OWNER, create=True) as db:
        live = ["original"]
        item = state(live, [])
        submit = db._store_value

        def mutate(*args):
            if args[0] == "control":
                live.append("substitution")
            return submit(*args)

        monkeypatch.setattr(db, "_store_value", mutate)
        with pytest.raises(Corrupt):
            publish(db, 0, item)
        assert not periods(db)
        assert db.verify().generation == 0
