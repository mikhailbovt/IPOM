import sqlite3

import pytest
import torch

from ipom import Conflict, Corrupt, Journal, Record, decode


@pytest.fixture
def path(tmp_path):
    return tmp_path / "weights + state.db"


def journal(path, create=False):
    return Journal(path, owner="one", contract="v1", create=create)


def facts():
    return {
        "module": Record("base", "kernel-v1", torch.arange(3), source="kernel"),
        "fact": Record("observation", "measure", torch.tensor([1.0, 3.0]), source="meter"),
        "other": Record("observation", "note", "keep", source="note"),
        "rule": Record("program", "map", 2.0, ("module", "fact")),
        "hidden": Record("state", "recurrent", [0.0, 0.0], ("rule",)),
        "guess": Record("imagined", "output", False, ("hidden",), branch="possible"),
        "answer": Record("inferred", "output", True, ("hidden",)),
    }


def test_snapshot_independent_identity_and_release(path):
    with journal(path, True) as db:
        original = db.snapshot().stamp
        saved = db.publish(original, "id", facts(), release="answer")
        assert decode(saved.response) is True and not saved.repeated
        prior = db.snapshot()
        prior.read("module", "kernel-v1").zero_()
        assert db.snapshot().read("module", "kernel-v1").tolist() == [0, 1, 2]
        assert db.verify() == saved.stamp
    with journal(path) as db:
        head = db.snapshot(expected=saved.stamp)
        assert head.read("other", "note") == "keep"
        with pytest.raises(ValueError):
            head.read("other", "wrong-version")
        assert db.lookup("id").stamp == head.stamp
        assert db.lookup("unused") is None
        repeat = db.publish(original, "id", facts(), release="answer")
        assert repeat.repeated and repeat.response is None and repeat.released is None
        assert db.verify() == saved.stamp


@pytest.mark.parametrize("remove", ["fact", "module", "rule", "hidden"])
def test_withdrawal_is_transitive(path, remove):
    with journal(path, True) as db:
        initial = db.snapshot().stamp
        before = db.publish(initial, "initial", facts())
        other = db.snapshot().versions["other"]
        commit = db.publish(before.stamp, "withdraw", {}, drop=(remove,))
        assert remove in commit.removed
        assert {"answer", "hidden", "guess"}.issubset(commit.removed)
        assert db.snapshot().versions["other"] == other
        with pytest.raises(Conflict):
            db.publish(commit.stamp, "release", {}, release="answer")
        repeat = db.publish(initial, "initial", facts())
        assert repeat.repeated and "answer" not in db.snapshot().records
        assert db.verify() == commit.stamp


def test_two_clients_one_head(path):
    with journal(path, True) as db, journal(path) as second:
        start = second.snapshot().stamp
        base = db.publish(start, "begin", facts()).stamp
        with pytest.raises(Conflict):
            second.snapshot(expected=start)
        with pytest.raises(Conflict):
            second.publish(start, "late", facts())
        assert second.publish(start, "begin", facts()).repeated
        with pytest.raises(Conflict):
            second.publish(start, "begin", facts(), release="answer")
        new = second.publish(
            base,
            "replacement",
            {
                "fact": Record("observation", "measure", 4, source="current"),
            },
        )
        assert set(new.removed) == {"answer", "guess", "rule", "hidden"}
        assert db.snapshot().stamp == new.stamp
        with pytest.raises(Conflict):
            db.publish(base, "retroactive", {}, release="answer")
        with pytest.raises(Conflict):
            db.publish(new.stamp, "duplicate", {"fact": facts()["fact"]})
        assert db.verify() == new.stamp


def test_atomic_and_no_duplicate_ingress(path):
    with journal(path, True) as db:
        start = db.snapshot().stamp
        data = facts()
        data["also"] = data["fact"]
        with pytest.raises(Conflict):
            db.publish(start, "double", data)
        assert db.verify() == start and db.lookup("double") is None
        with pytest.raises(Conflict):
            db.publish(start, "unknown", {}, drop=("absent",))
        ok = db.publish(start, "true", facts())
        assert ok.stamp.generation == 1


@pytest.mark.parametrize("kind", ["state", "inferred", "training", "program", "intent"])
def test_no_promotion(path, kind):
    with journal(path, True) as db:
        start = db.snapshot().stamp
        data = facts()
        data["bad"] = Record(kind, "new", 2, ("guess",))
        with pytest.raises(ValueError):
            db.publish(start, "promote", data)
        good = facts()
        good["child"] = Record("imagined", "new", 2, ("guess",), branch="possible")
        ack = db.publish(start, "ok", good)
        with pytest.raises(Conflict):
            db.publish(ack.stamp, "bad", {}, release="child")
        assert db.verify() == ack.stamp


@pytest.mark.parametrize("kind", ["missing", "cycle", "branch"])
def test_invalid_graph(path, kind):
    with journal(path, True) as db:
        state = db.snapshot().stamp
        data = facts()
        if kind == "missing":
            del data["hidden"]
        elif kind == "cycle":
            data["hidden"] = Record("state", "h", 1, ("answer",))
        else:
            data["cross"] = Record("imagined", "x", 2, ("guess",), branch="another")
        with pytest.raises(ValueError):
            db.publish(state, "fail", data)
        assert db.verify() == state


@pytest.mark.parametrize(
    "kind", ["observation", "base", "unknown", "inferred", "imagined", "state"]
)
def test_invalid_source(kind):
    with pytest.raises(ValueError):
        Record(kind, "value", 1)
    with pytest.raises(ValueError):
        Record(kind, "value", 1, ("x",), source="other")


@pytest.mark.parametrize("change", ["blob", "node", "identity", "index", "head", "lost", "pointer"])
def test_refuses_damage(path, change):
    with journal(path, True) as db:
        tag = db.publish(db.snapshot().stamp, "root", facts()).stamp
        key = db.snapshot().versions["fact"]
    db = sqlite3.connect(path)
    try:
        if change == "blob":
            node = decode(
                db.execute("SELECT data FROM blocks WHERE digest=?", (key,)).fetchone()[0]
            )
            db.execute("UPDATE blocks SET data=x'23' WHERE digest=?", (node["body"],))
        elif change == "node":
            db.execute("DELETE FROM blocks WHERE digest=?", (key,))
        elif change == "identity":
            db.execute("UPDATE identity SET life='different'")
        elif change == "lost":
            db.execute("DELETE FROM history WHERE generation=1")
        elif change == "pointer":
            db.execute("UPDATE latest SET generation=20")
        elif change == "index":
            db.execute("DELETE FROM sources WHERE id='meter'")
        else:
            db.execute("UPDATE history SET data=x'01' WHERE digest=?", (tag.digest,))
        db.commit()
    finally:
        db.close()
    with pytest.raises(Corrupt):
        journal(path)


def test_never_overwrites_an_existing_store(path):
    with journal(path, True) as first:
        with pytest.raises(FileExistsError):
            journal(path, True)
        with pytest.raises(Conflict):
            Journal(path, owner="two", contract="v1")
        with pytest.raises(Conflict):
            Journal(path, owner="one", contract="v2")
        with journal(path.parent / "other.db", True) as other, pytest.raises(Conflict):
            other.publish(first.snapshot().stamp, "request", facts())
