"""A remembered parse result must never authorize a stale read."""

import shutil
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch

from ipom import Conflict, Corrupt, Life, decode, encode
from ipom._prepared import Prepared, _Pool


def _fixture(module):
    spec = spec_from_file_location(module, Path(__file__).with_name(module + ".py"))
    loaded = module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


workshop = _fixture("test_experience")
fixture = _fixture("test_life")
STORES = ["journal-v1", "delta-v1"]


def open_book(path, layout, fresh=True, prepared=True):
    return Life(
        path, owner="client", application="sensors", memory=layout, create=fresh, prepared=prepared
    )


@pytest.mark.parametrize("layout", STORES)
@pytest.mark.parametrize(
    "target", ["record", "body", "source", "parent", "marker", "system", "image"]
)
@pytest.mark.parametrize("enabled", [True, False])
def test_check_every_byte_inside_transaction(tmp_path, layout, target, enabled):
    image = fixture.image(layout)
    with open_book(tmp_path / "life", layout, prepared=enabled) as book:
        head = fixture.start(book, image)
        draft = book.edit(head, image=image.digest, drivers=fixture.drivers())
        draft.run(fixture.L)
        db = book._journal
        snapshot = db.snapshot()
        names = snapshot.versions

        def key(digest):
            return bytes.fromhex(digest) if layout == "delta-v1" else digest

        def damage(digest):
            (raw,) = db._db.execute(
                "SELECT data FROM blocks WHERE digest=?", (key(digest),)
            ).fetchone()
            replacement = raw[:-1] + bytes([raw[-1] ^ 16])
            db._db.execute("UPDATE blocks SET data=? WHERE digest=?", (replacement, key(digest)))

        append = db._append

        def fail_after_write(*args):
            stamp = append(*args)
            if target == "record":
                damage(names["carry_right"])
            elif target == "parent":
                damage(names["part_right"])
            elif target == "system":
                damage(names["system"])
            elif target == "image":
                damage(image.manifest.components["kernel"].digest)
            elif target == "body":
                damage(decode(db._block(names["slot_b"]))["body"])
            elif target == "source":
                db._db.execute(
                    "DELETE FROM sources WHERE id=?", (snapshot.records["slot_b"].source,)
                )
            else:
                db._db.execute("UPDATE latest SET generation=0")
            return stamp

        db._append = fail_after_write
        with pytest.raises((ValueError, Corrupt)):
            draft.commit("publish", release="p")
        assert book.verify() == head and book.lookup("publish") is None
        db._append = append
        ack = draft.commit("publish", release="p")
        assert ack.response and book.verify() == ack.stamp
        assert draft.commit("publish", release="p").response is None


@pytest.mark.parametrize("layout", STORES)
def test_independent_and_fresh(tmp_path, layout):
    path = tmp_path / "life"
    image = fixture.image(layout)
    with open_book(path, layout) as book:
        initial = fixture.start(book, image)
        first = book._journal.snapshot()
        first.records["slot_a"].value["value"].fill_(5)
        first.records["control"].value["live"].clear()
        first.records["carry_left"].value["sources"].clear()
        raw = next(
            n
            for n in first.records
            if n.startswith("blob_") and isinstance(first.records[n].value, dict)
        )
        first.records[raw].value.clear()
        original = book.edit(initial, image=image.digest, drivers=fixture.drivers())
        assert torch.equal(original.read("a"), fixture.V)
        original.run(fixture.L)
        with open_book(path, layout, False) as other:
            assert other.preparation()["headers"] == 0
            d = other.edit(initial, image=image.digest, drivers=fixture.drivers())
            d.revoke("blue")
            tip = d.commit("withdraw").stamp
        with pytest.raises(Conflict):
            original.commit("old", release="p")
        calls = []
        active = book.edit(tip, image=image.digest, drivers=fixture.drivers(calls))
        assert calls == ["right"] and set(active.versions()) == {"right"}
        with pytest.raises(KeyError):
            active.run(fixture.L)
        with pytest.raises(Corrupt):
            book.edit(tip, image=image.digest, drivers=[])
        stats = book.preparation()
        assert stats["manifest_hits"] > 0 and stats["python_bytes"] > 0
        assert stats["headers_hits"] and (stats["expanded_hits"] > 0) == (layout == "delta-v1")
        stats["manifest_hits"] = -42
        assert book.preparation()["manifest_hits"] > 0
    assert book.preparation() == {}


@pytest.mark.parametrize("layout", STORES)
def test_image_replacement(tmp_path, layout):
    a, b = fixture.image(layout), fixture.image(layout, gain=3.5)
    with open_book(tmp_path / "life", layout) as book:
        tip = fixture.start(book, a)
        x = book.edit(tip, image=a.digest, drivers=fixture.drivers())
        before = x.read("p")
        k = x._frame.image.manifest.identities()
        k["left"] = None
        x.cancel()
        c = book.stage(tip, b, fixture.drivers(), replaces=a.digest)
        c.check(fixture.PROBE, fixture.regression)
        head = c.publish("next").stamp
        with pytest.raises(Conflict):
            book.edit(head, image=a.digest, drivers=fixture.drivers())
        y = book.edit(head, image=b.digest, drivers=fixture.drivers())
        assert y._frame.image.manifest.identities() == b.manifest.identities()
        y.run(fixture.L)
        assert torch.equal(y.read("p"), before * 3.5)
        stamp = y.commit("after", release="p").stamp
        assert book.verify() == stamp


@pytest.mark.parametrize("prepared", [True, False])
def test_update_and_revoke(tmp_path, prepared):
    path = tmp_path / "life"
    with Life(path, owner="client", application="line", create=True, prepared=prepared) as book:
        image = workshop.begin(book)
        result = workshop.learn_two(book, [])
        head = workshop.approve(result, "acquire")
        job = book.edit(head, image=image, drivers=workshop.HOST)
        job.run(workshop.P)
        assert torch.equal(job.read("left"), workshop.B + 1.5)
        after = job.commit("trained", release="left")
        with Life(path, owner="client", application="line", prepared=not prepared) as next_book:
            current = next_book.edit(after.stamp, image=image, drivers=workshop.HOST)
            current.revoke("label2")
            new = current.commit("withdraw").stamp
        assert book.verify() == new
        assert "predict" not in book.edit(new, image=image, drivers=workshop.HOST).versions()


@pytest.mark.parametrize("layout", STORES)
def test_evict_every_entry(tmp_path, layout):
    path, copy = tmp_path / "storage", tmp_path / "copy"
    image = fixture.image(layout)
    with open_book(path, layout) as book:
        tip = fixture.start(book, image)
    shutil.copyfile(path, copy)
    with open_book(path, layout, False) as a, open_book(copy, layout, False, False) as b:
        cache = a._journal._prepared
        cache.headers = _Pool(480)
        cache.expanded = _Pool(750)
        cache.bodies = _Pool(128)
        for i in range(4):
            outcomes = []
            for db in (a, b):
                x = db.edit(tip, image=image.digest, drivers=fixture.drivers())
                x.run(fixture.L, fixture.R)
                x.run(fixture.M)
                outcomes.append(x.commit(str(i), release="r"))
            assert outcomes[0] == outcomes[1]
            tip = outcomes[0].stamp
        assert a.verify() == b.verify() == tip
        assert a.preparation()["bodies"] <= 2 and not b.preparation()


def test_limits_and_deduplication():
    memo = _Pool(50000)
    for i in range(4200):
        memo.put(i, i, 10)
    assert list(memo.rows) == list(range(104, 4200))
    assert memo.used == 40960
    memo.put(104, 12, 11)
    memo.put(10000, 1, 50001)
    assert memo.used == 40960
    assert memo.take(104) == 104 and memo.take(10000) is None
    memo.put(4, 10, 50000)
    assert memo.used == 50000 and memo.take(104) is None


def test_no_retention_of_malformed_tensors():
    cache = Prepared()
    with pytest.raises(ValueError):
        cache.checked("bad", encode(1.0)[:-1], False)
    assert cache.report()["bodies"] == 0
    cache.entry("field", encode({"at": torch.ones(10)}))
    assert cache.report()["headers"] == 0


@pytest.mark.parametrize("mode", ["1", 1, [], {}, None])
def test_explicit_mode_only(tmp_path, mode):
    with pytest.raises(ValueError):
        open_book(tmp_path / "invalid", STORES[0], prepared=mode)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("layout", STORES)
def test_environment_is_rechecked(tmp_path, monkeypatch, layout):
    import ipom.manifest as declarations

    image = fixture.image(layout)
    with open_book(tmp_path / "life", layout) as book:
        tip = fixture.start(book, image)
        pointer = image.digest
        old = declarations.environment()
        monkeypatch.setattr(declarations, "environment", lambda: {**old, "system": "unknown"})
        with pytest.raises(Corrupt):
            book.edit(tip, image=pointer, drivers=fixture.drivers())
        monkeypatch.undo()
        assert book.edit(tip, image=pointer, drivers=fixture.drivers()).read("q").isfinite().all()


@pytest.mark.parametrize("limit", [0, 300, 2 << 20])
def test_feedback_warmth_and_eviction(tmp_path, limit):
    path = tmp_path / "life"
    with Life(path, owner="client", application="line", create=True, prepared=True) as book:
        image = workshop.begin(book)
        feedback = _Pool(limit)
        book._journal._prepared.feedback = feedback
        trained = workshop.approve(workshop.learn_two(book, []), "acquire")
        for _ in range(3):
            d = book.edit(trained, image=image, drivers=workshop.HOST)
            d.run(workshop.P)
            assert torch.equal(d.read("left"), workshop.B + 1.5)
            d.cancel()
        counts = book.preparation()
        assert counts["feedback_bytes"] <= limit and counts["feedback_misses"] >= 2
        if limit == 2 << 20:
            assert counts["feedback"] == 2 and counts["feedback_hits"] >= 6
        else:
            assert counts["feedback"] == 0
        for key, (cost, data) in feedback.rows.items():
            assert type(key) is str and cost > 64
            source, owner, parents, author = data
            assert type(data) is tuple and type(parents) is tuple
            assert all(type(x) is str for x in (owner, author, source, *parents))
        change = book.edit(trained, image=image, drivers=workshop.HOST)
        change.revoke("label2")
        head = change.commit("revoked").stamp
        assert "predict" not in book.edit(head, image=image, drivers=workshop.HOST).versions()
        assert book.verify() == head
    assert not book.preparation()


@pytest.mark.parametrize("warm", [True, False])
@pytest.mark.parametrize(
    "damage",
    [
        "name",
        "basis",
        "owner",
        "clock",
        "stamp",
        "type",
        "producer",
        "wrong",
        "support",
        "question",
    ],
)
def test_cached_parse_cannot_authorize_invalid_proof(tmp_path, damage, warm):
    path = tmp_path / "life"
    with Life(path, owner="client", application="line", create=True, prepared=warm) as book:
        image = workshop.begin(book)
        proposed = workshop.learn_two(book, [])
        if damage != "question":
            workshop.approve(proposed, "acquire")
        accepted = book.head()
        draft = book.edit(accepted, image=image, drivers=workshop.HOST)
        prepared = book._journal._prepared
        frame = draft._frame
        frame.validate(prepared=prepared)
        old = book.preparation().get("feedback", 0)
        assert old == (2 if warm else 0)
        raw = frame.proofs["label1"]
        record = decode(raw)
        question = record["question"]
        if damage == "name":
            record["source"] = "label3"
        elif damage == "basis":
            frame.practice.causes["label1"] = ["control"]
        elif damage == "owner":
            question["owner"] = "someone"
        elif damage == "clock":
            record["received"] = question["eligible"]
        elif damage == "stamp":
            record["stamp"] = ""
        elif damage == "type":
            question["producer"] = torch.zeros(3)
        elif damage == "producer":
            question["producer"] = "independent"
        elif damage == "wrong":
            record = decode(frame.proofs["label2"])
        elif damage == "support":
            del frame.practice.causes["label1"]
        else:
            frame.practice.questions[question["request"]]["prediction"].add_(1)
        frame.proofs["label1"] = encode(record)
        with pytest.raises((Corrupt, ValueError)):
            frame.validate(prepared=prepared)
        if damage in ("clock", "type", "stamp"):
            assert book.preparation().get("feedback", 0) == old
        draft.cancel()
        assert book.verify() == accepted
        book.edit(accepted, image=image, drivers=workshop.HOST).cancel()
