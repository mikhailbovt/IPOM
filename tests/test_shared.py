"""Physical sharing keeps logical permission checks, content and history intact."""

import sqlite3

import pytest
import torch

from ipom import (
    Conflict,
    Corrupt,
    DeltaJournal,
    IntervalJournal,
    Journal,
    Record,
    RowDeltaJournal,
    SharedJournal,
    TraceJournal,
    copy_journal,
    decode,
    encode,
)
from ipom._prepared import Prepared

SCOPE = dict(owner="station", contract="delivery")
CELL = "ipom-cell-v1"
OUT = "ipom-dispatch-v1"


def observation(x, source):
    return Record("observation", CELL, {"value": x, "tag": source}, source=source)


def parts(db):
    return db._db.execute(
        "SELECT height,width,data FROM segments ORDER BY height,width,digest"
    ).fetchall()


def output(z, *parents):
    return Record("inferred", OUT, {"value": z, "z": 1.0, "a": {"value": []}}, parents)


def sample(db, x, y):
    head = db.snapshot().stamp
    side = db.publish(
        head, "capture", {"light": observation(x, "day"), "extra": observation(x, "night")}
    )
    result = db.publish(
        side.stamp,
        "expose",
        {
            "screen": Record("state", CELL, {"value": y}, ("light",)),
            "message": output(torch.cat((y[:, :3], y), 1), "screen"),
        },
        release="message",
    )
    assert encode(decode(result.response)["value"]) == encode(torch.cat((y[:, :3], y), 1))
    return result


@pytest.mark.parametrize(
    "dtype",
    [
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.bool,
    ],
)
def test_full_and_partial_sharing_on_strided_data(tmp_path, dtype):
    data = torch.arange(1024 * 16).reshape(1024, 16) % 5
    x = data.to(dtype).T
    y = torch.cat((torch.ones(16, 80, dtype=dtype), x), 1)
    with SharedJournal(tmp_path / "file", **SCOPE, create=True) as book:
        ack = sample(book, x, y)
        widths = sorted(w for h, w, _ in parts(book))
        assert widths == [k * x.element_size() for k in (3, 80, 1024)]
        assert book.verify() == ack.stamp
        snap = book.snapshot()
        snap.read("extra", CELL)["value"].zero_()
        assert torch.equal(snap.read("light", CELL)["value"], x)
        assert torch.equal(book.snapshot().read("extra", CELL)["value"], x)
        assert book.lookup("expose").response is None
        current = book.publish(ack.stamp, "withdraw", {}, drop=("light",))
        assert set(current.removed) == {"light", "message", "screen"}
        assert book.verify() == current.stamp
        assert list(book.snapshot().records) == ["extra"]
        assert torch.equal(book.snapshot().read("extra", CELL)["value"], x)
        with pytest.raises(ValueError, match="missing parent screen"):
            book.publish(
                current.stamp, "stale", {"message": output(y, "screen")}, release="message"
            )
        with pytest.raises(Conflict):
            book.publish(current.stamp, "repeat", {"light": observation(x, "day")})


@pytest.mark.parametrize(
    "layout", [Journal, DeltaJournal, RowDeltaJournal, IntervalJournal, SharedJournal, TraceJournal]
)
def test_migrate_twice(tmp_path, layout):
    x = torch.randn(10, 100, dtype=torch.double)
    y = torch.cat((x, -x, x), 1)
    src = tmp_path / "src"
    mid = tmp_path / "mid"
    last = tmp_path / "last"
    with layout(src, **SCOPE, create=True) as db:
        result = sample(db, x, y)
        copy_journal(db, mid, expected=result.stamp, target=SharedJournal)
        with SharedJournal(mid, **SCOPE) as b:
            assert b.verify() == result.stamp
            assert b.snapshot().versions == db.snapshot().versions
            assert b.review(result.stamp) == db.review(result.stamp)
            assert b.lookup("expose").response is None
            now = b.publish(result.stamp, "later", {"next": observation(-x, "dark")})
            copy_journal(b, last, expected=now.stamp, target=layout)
        with layout(last, **SCOPE) as c:
            assert c.verify() == now.stamp
            assert c.review(result.stamp) == db.review(result.stamp)
            assert torch.equal(c.snapshot().read("next", CELL)["value"], -x)
    if layout is not SharedJournal:
        with pytest.raises(Conflict):
            layout(mid, **SCOPE)


def test_distinguish_sign_bit_shape_order_and_suffix_collision(tmp_path):
    x = torch.zeros(64, 64, dtype=torch.double)
    x[:2, 3] = -0.0
    items = [x, x.flip(0), x.reshape(32, 128), x.abs(), x.view(torch.int64)]
    with SharedJournal(tmp_path / "db", **SCOPE, create=True) as db:
        step = db.snapshot().stamp
        for i, item in enumerate(items):
            data = observation(item, f"input-{i}")
            ack = db.publish(step, str(i), {"one": data})
            step = ack.stamp
            assert encode(db.snapshot().read("one", CELL)) == encode(data.value)
        # Equal bytes in different dtypes can share a segment. Different
        # shapes, manifests and labels still belong to the logical record.
        assert len(parts(db)) == 4
        assert db.verify() == step


def test_bounded_reference_count(tmp_path):
    blocks = [torch.full((8, 128), float(i), dtype=torch.double) for i in range(14)]
    with SharedJournal(tmp_path / "file", **SCOPE, create=True) as db:
        current = db.snapshot().stamp
        for i, x in enumerate([*blocks, torch.cat(blocks, 1)]):
            current = db.publish(current, str(i), {"active": observation(x, f"source-{i}")}).stamp
            assert torch.equal(db.snapshot().read("active", CELL)["value"], x)
        counts = [
            b[0]
            for (b,) in db._db.execute(
                "SELECT substr(data,14,1) FROM blocks WHERE substr(data,1,1)=x'03'"
            )
        ]
        assert max(counts) == 8 and min(counts) == 1
        assert db.verify() == current


@pytest.mark.parametrize(
    "body",
    [
        torch.zeros(3, 4),
        torch.zeros(8000),
        torch.zeros(32, 32, 32),
        torch.zeros(4097, 3),
        torch.zeros(1, 0),
        b"other",
    ],
)
def test_ordinary_values_are_not_split(tmp_path, body):
    with SharedJournal(tmp_path / "f", **SCOPE, create=True) as db:
        result = db.publish(
            db.verify(),
            "open",
            {
                "small": observation(body, "small"),
                "opaque": Record(
                    "base", "value-v1", {"value": torch.ones(100, 40)}, source="other"
                ),
            },
        )
        assert not parts(db)
        assert db.verify() == result.stamp


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "target", ["part", "tail", "drop", "count", "width", "offset", "reference"]
)
def test_release_never_skips_verification(tmp_path, prepared, target):
    with SharedJournal(tmp_path / "file", **SCOPE, create=True) as db:
        if prepared:
            db._prepared = Prepared()
        x = torch.randn(16, 256, dtype=torch.double)
        stamp = db.publish(db.verify(), "arrive", {"first": observation(x, "primary")}).stamp
        original = parts(db)
        append = db._append

        def damage(*args):
            answer = append(*args)
            if target == "part":
                db._db.execute("UPDATE segments SET data=zeroblob(length(data))")
            elif target == "tail":
                db._db.execute("UPDATE segments SET ending=x'ff'")
            elif target == "drop":
                db._db.execute("DELETE FROM segments")
            else:
                digest, raw = db._db.execute(
                    "SELECT digest,data FROM blocks WHERE substr(data,1,1)=x'03' ORDER BY rowid DESC"
                ).fetchone()
                offset = {"count": 13, "width": 9, "offset": 5, "reference": 14}[target]
                wrong = raw[:offset] + bytes([raw[offset] ^ 255]) + raw[offset + 1 :]
                db._db.execute("UPDATE blocks SET data=? WHERE digest=?", (wrong, digest))
            return answer

        db._append = damage
        writes = {"message": output(torch.cat((x, x), 1), "first")}
        with pytest.raises(Corrupt):
            db.publish(stamp, "issue", writes, release="message")
        assert db.lookup("issue") is None and db.verify() == stamp
        assert parts(db) == original
        db._append = append
        ack = db.publish(stamp, "issue", writes, release="message")
        assert ack.response and db.verify() == ack.stamp
        assert db.publish(stamp, "issue", writes, release="message").response is None


def test_cannot_ignore_detached_or_historical_corruption(tmp_path):
    path = tmp_path / "file"
    with SharedJournal(path, **SCOPE, create=True) as book:
        x = torch.ones(16, 256)
        ack = book.publish(book.verify(), "take", {"first": observation(x, "one")})
        tip = book.publish(ack.stamp, "withdraw", {}, drop=("first",)).stamp
        assert book.verify() == tip
    with sqlite3.connect(path) as db:
        db.execute("UPDATE segments SET ending=x'00'")
    with SharedJournal(path, **SCOPE) as book:
        assert book.snapshot().stamp == tip
        with pytest.raises(Corrupt):
            book.verify()
        with pytest.raises(Corrupt):
            copy_journal(book, tmp_path / "bad", expected=tip, target=Journal)
