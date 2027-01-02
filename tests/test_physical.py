"""The journal encoding and its physical page layout have distinct identities."""

import sqlite3
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from ipom import (
    Conflict,
    Corrupt,
    DeltaJournal,
    Journal,
    Life,
    Record,
    RowDeltaJournal,
    copy_journal,
)

TYPES = (Journal, DeltaJournal, RowDeltaJournal)
COMPACT = (DeltaJournal, RowDeltaJournal)
SCOPE = {"owner": "meter", "contract": "calibrated"}
APP = {"owner": "workshop", "application": "line"}


def _models():
    spec = spec_from_file_location("workshop", Path(__file__).with_name("test_experience.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source", TYPES)
@pytest.mark.parametrize("target", TYPES)
def test_continuation_through_checkpoints(tmp_path, source, target):
    data, replica = tmp_path / "a", tmp_path / "b"
    with source(data, **SCOPE, create=True) as a:
        stamps = [a.verify()]
        for i in range(34):
            update = {
                "sample": Record(
                    "observation", "volts", torch.full((21,), float(i)), source=str(i)
                ),
                "answer": Record("inferred", "level", bool(i % 2), ("sample",)),
            }
            stamps.append(a.publish(stamps[-1], str(i), update, release="answer").stamp)
        assert copy_journal(a, replica, expected=stamps[-1], target=target) == stamps[-1]
        with target(replica, **SCOPE) as b:
            assert b.verify() == a.verify()
            for number in (0, 1, 31, 32, 33, 34):
                assert a.review(stamps[number]) == b.review(stamps[number])
            assert b.lookup("33").response is None
            for store in (a, b):
                found = store.publish(stamps[-2], "33", update, release="answer")
                assert found.repeated and found.response is None
            closed = a.publish(stamps[-1], "withdraw", {}, drop=("sample",))
            assert b.publish(stamps[-1], "withdraw", {}, drop=("sample",)) == closed
            assert set(closed.removed) == {"answer", "sample"}
            assert a.verify() == b.verify() == closed.stamp


@pytest.mark.parametrize("source", TYPES)
@pytest.mark.parametrize("reader", TYPES)
def test_physical_identity(tmp_path, source, reader):
    path = tmp_path / "l"
    with source(path, create=True, **SCOPE) as original:
        stamp = original.verify()
    if source is reader:
        with reader(path, **SCOPE) as valid:
            assert valid.verify() == stamp
    else:
        with pytest.raises(Conflict):
            reader(path, **SCOPE)
    with pytest.raises(Conflict):
        source(path, owner="other", contract=SCOPE["contract"])


@pytest.mark.parametrize("store", COMPACT)
def test_format_stamp_must_agree_with_blocks(tmp_path, store):
    path = tmp_path / "wrong"
    with store(path, create=True, **SCOPE) as db:
        db._db.execute("UPDATE identity SET format=?", (5 - store._disk,))
    mismatched = next(s for s in COMPACT if s is not store)
    with pytest.raises(Corrupt):
        mismatched(path, **SCOPE)


@pytest.mark.parametrize("store", COMPACT)
@pytest.mark.parametrize("prepared", [True, False])
def test_migrate_mid_lesson(tmp_path, store, prepared):
    data, transient, returned = [tmp_path / name for name in ("begin", "moved", "resume")]
    other = next(s for s in COMPACT if s is not store)
    api = _models()
    with Life(data, **APP, storage=store, create=True, prepared=prepared) as a:
        assert a.storage is store
        image = api.begin(a)
        first = api.ask(a, api.A, "alpha", delay=1)
        second = api.ask(a, api.B, "beta")
        with pytest.raises(Conflict):
            a.copy_storage(transient, expected=first.stamp, target=other)
        assert not transient.exists()
        with pytest.raises(ValueError):
            a.copy_storage(transient, expected=second.stamp, target=Journal)
        assert a.copy_storage(transient, expected=second.stamp, target=other) == second.stamp
        with pytest.raises(FileExistsError):
            a.copy_storage(transient, expected=second.stamp, target=other)
    with Life(transient, **APP, storage=other, prepared=prepared) as b:
        assert b.lookup("question-beta").response is None
        feedback = b.edit(second.stamp, image=image, drivers=api.HOST)
        feedback.feedback(second.stamp, api.B + 1, source="outcome2")
        feedback.feedback(first.stamp, api.A + 2, source="outcome1")
        feedback.commit("answers")
        changed = api.approve(api.teach(b, api.fit([])), "acquire")
        trial = b.edit(changed, image=image, drivers=api.HOST)
        private = trial.imagine("branch", inA=-api.A)
        private.run(api.P)
        assert torch.equal(private.read("left"), 1.5 - api.A)
        trial.run(api.P)
        assert torch.equal(trial.read("left"), api.B + 1.5)
        trial.run(api.M)
        assert set(trial.revoke("outcome2")) >= {"sum", "left"}
        tip = trial.commit("withdraw").stamp
        assert b.copy_storage(returned, expected=tip, target=store) == tip
    with Life(returned, **APP, storage=store, prepared=prepared) as c:
        assert c.verify() == tip
        active = api.edit(c)
        assert active.versions().keys() == {"frozen"}
        assert torch.equal(active.read("right"), api.B + 1)
        with pytest.raises(KeyError):
            active.run(api.P)
        with pytest.raises(Conflict):
            c.edit(second.stamp, image=image, drivers=api.HOST)
        release = api.application("new")
        upgrade = c.stage(tip, release, api.HOST, replaces=image, discard=("predict",))
        installed = api.approve(upgrade, "reviewed")
        with pytest.raises(Conflict):
            c.edit(installed, image=image, drivers=api.HOST)
        back = c.stage(installed, api.application(), api.HOST, replaces=release.digest)
        current = api.approve(back, "rollback")
        assert c.verify() == current
        now = c.edit(current, image=image, drivers=api.HOST)
        assert torch.equal(now.read("inA"), api.B)
        now.run(api.P)
        assert torch.equal(now.read("left"), api.B)
        with pytest.raises(ValueError):
            now.observe("inA", api.A, source="outcome2")


@pytest.mark.parametrize("cls", COMPACT)
@pytest.mark.parametrize("field", ["digest", "row"])
def test_damaged_transfer_rejected(tmp_path, cls, field):
    root, dst = tmp_path / "root", tmp_path / "dst"
    with cls(root, **SCOPE, create=True) as source:
        rec = Record("base", "id", 27, source="init")
        head = source.publish(source.verify(), "write", {"root": rec}).stamp
        check = sqlite3.connect(root)
        try:
            with check:
                if field == "digest":
                    check.execute("DELETE FROM blocks")
                else:
                    check.execute("UPDATE blocks SET data=x'00'")
        finally:
            check.close()
        with pytest.raises(Corrupt):
            copy_journal(source, dst, expected=head, target=RowDeltaJournal)
    assert not dst.exists()


@pytest.mark.parametrize(
    "policy,target",
    [
        ("delta-v1", Journal),
        ("journal-v1", DeltaJournal),
        ("journal-v1", RowDeltaJournal),
        ("journal-v1", True),
        ("other", Journal),
        ("delta-v1", object),
    ],
)
def test_explicit_storage_only(tmp_path, policy, target):
    path = tmp_path / "live"
    with pytest.raises(ValueError):
        Life(path, **APP, memory=policy, storage=target, create=True)
    assert not path.exists()
