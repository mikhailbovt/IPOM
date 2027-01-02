"""Alternative physical layout for the same logical journal and revision stamps."""

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from struct import Struct
from tempfile import TemporaryDirectory

from .codec import decode, encode
from .journal import (
    _FORMAT,
    _KINDS,
    _SIZE,
    Conflict,
    Corrupt,
    Journal,
    Stamp,
    _check,
    _hash,
    _order,
)

_U32 = Struct(">I")
_U64 = Struct(">Q")
_INTERVAL = 32
_TAG = b"\x02"


def _text(name: str | None) -> bytes:
    data = (name or "").encode("utf8")
    return _U32.pack(len(data)) + data


def _items(names: Iterable[str]) -> bytes:
    keys = sorted(names)
    return _U32.pack(len(keys)) + b"".join(_text(s) for s in keys)


def _refs(versions: Mapping[str, str]) -> bytes:
    return _U32.pack(len(versions)) + b"".join(
        _text(k) + bytes.fromhex(versions[k]) for k in sorted(versions)
    )


class _Reader:
    def __init__(self, blob: bytes) -> None:
        _check(type(blob) is bytes and 0 < len(blob) <= (256 << 20) + 1)
        self.raw = blob
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        _check(end <= len(self.raw))
        part = self.raw[self.pos:end]
        self.pos = end
        return part

    def text(self) -> str:
        size = _U32.unpack(self.take(4))[0]
        try:
            return self.take(size).decode("utf8")
        except UnicodeDecodeError as exc:
            raise Corrupt("invalid name") from exc

    def names(self) -> list[str]:
        count = _U32.unpack(self.take(4))[0]
        _check(count <= _SIZE)
        keys = [self.text() for _ in range(count)]
        _check(keys == sorted(set(keys)))
        return keys

    def refs(self) -> dict[str, str]:
        count = _U32.unpack(self.take(4))[0]
        _check(count <= _SIZE)
        rows = {}
        previous = ""
        for _ in range(count):
            name = self.text()
            _check(name > previous)
            rows[name] = self.take(32).hex()
            previous = name
        return rows

    def done(self) -> None:
        _check(self.pos == len(self.raw))


def _pack_entry(item: dict) -> bytes:
    return (
        bytes([_KINDS.index(item["kind"])]) + _U64.pack(item["at"]) + bytes.fromhex(item["body"])
        + _text(item["name"]) + _text(item["schema"]) + _text(item["source"])
        + _text(item["branch"]) + _refs(item["parents"])
    )


def _unpack_entry(raw: bytes, life: str) -> bytes:
    src = _Reader(raw)
    kind = src.take(1)[0]
    _check(kind < len(_KINDS))
    fields = dict(
        life=life, kind=_KINDS[kind], at=_U64.unpack(src.take(8))[0],
        body=src.take(32).hex(), name=src.text(), schema=src.text(),
        source=src.text() or None, branch=src.text() or None, parents=src.refs(),
    )
    src.done()
    return encode(fields)


def _pack_frame(frame: dict) -> bytes:
    checkpoint = frame["generation"] % _INTERVAL == 0
    names = frame["names"]
    changed = names if checkpoint else {k: names[k] for k in frame["writes"]}
    return (
        _TAG + bytes.fromhex(frame["parent"]) + bytes.fromhex(frame["intent"])
        + _text(frame["release"]) + _items(frame["removed"]) + _refs(changed)
        + (_items(frame["writes"]) if checkpoint else b"")
    )


def _unpack_frame(generation: int, data: bytes) -> dict:
    buf = _Reader(data)
    _check(buf.take(1) == _TAG)
    parent = buf.take(32).hex() if generation else ""
    intent = buf.take(32).hex() if generation else ""
    release = buf.text() or None
    removed = buf.names()
    names = buf.refs()
    writes = buf.names() if generation % _INTERVAL == 0 else list(names)
    buf.done()
    _check(set(writes) <= names.keys() and set(removed).isdisjoint(names))
    return dict(
        generation=generation, parent=parent, intent=intent, release=release,
        removed=removed, names=names, writes=writes,
    )


class DeltaJournal(Journal):
    """Write changes, periodic anchors and one validated live map.

    Uses the same logical stamps, public methods and read permissions as Journal.
    The on-disk formats reject each other. Use copy_journal for migration.
    """

    _disk = 2
    _block_table = "CREATE TABLE blocks(digest BLOB PRIMARY KEY, data BLOB NOT NULL) WITHOUT ROWID"

    def _create_blocks(self) -> None:
        self._db.execute(self._block_table)
        self._db.execute(
            "CREATE TABLE headmap(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
            "generation INTEGER NOT NULL, names BLOB NOT NULL)"
        )

    def _put_block(self, digest: str, content: bytes, physical: bytes) -> None:
        self._db.execute(
            "INSERT OR IGNORE INTO blocks VALUES(?,?)", (bytes.fromhex(digest), physical)
        )
        _check(self._block(digest) == content)

    def _store(self, digest: str, data: bytes) -> None:
        self._put_block(digest, data, b"\x00" + data)

    def _store_entry(self, digest: str, data: bytes) -> None:
        self._put_block(digest, data, b"\x01" + _pack_entry(decode(data)))

    def _expand_body(self, tag: int, data: bytes) -> bytes:
        _check(tag == 0)
        return data

    def _block(self, digest: str) -> bytes:
        row = self._db.execute(
            "SELECT data FROM blocks WHERE digest=?", (bytes.fromhex(digest),)
        ).fetchone()
        _check(row is not None and type(row[0]) is bytes and len(row[0]) > 1)
        tag, data = row[0][0], row[0][1:]
        if tag != 1:
            data = self._expand_body(tag, data)
            _check(_hash(data) == digest)
            return data
        pool = self._prepared.expanded if self._prepared is not None else None
        ref = (self._life, digest)
        known = pool.take(ref) if pool is not None else None
        if known is not None and known[0] == data:
            result = known[1]
        else:
            result = _unpack_entry(data, self._life)
            _check(_hash(result) == digest)
            if pool is not None:
                pool.put(ref, (data, result), len(data) + len(result))
            return result
        _check(_hash(result) == digest)
        return result

    def _append(self, generation, request, parent, intent, names, replaced, writes, release) -> Stamp:
        logical = dict(
            owner=self.owner, contract=self.contract, life=self._life, layout=_FORMAT,
            generation=generation, request=request, parent=parent, intent=intent,
            names=names, removed=sorted(replaced), writes=sorted(writes), release=release,
        )
        stamp = Stamp(generation, _hash(encode(logical)))
        self._db.execute(
            "INSERT INTO history VALUES(?,?,?,?)", (generation, request, stamp.digest, _pack_frame(logical))
        )
        self._db.execute(
            "INSERT OR REPLACE INTO headmap VALUES(1,?,?)", (generation, _refs(names))
        )
        self._db.execute(
            "INSERT OR REPLACE INTO latest VALUES(1,?,?)", (generation, stamp.digest)
        )
        return stamp

    def _expand(self, row, prior=None, current=None) -> tuple[Stamp, dict]:
        _check(row is not None)
        generation, request, digest, data = row
        _check(type(generation) is int and generation >= 0 and type(request) is str)
        fields = _unpack_frame(generation, data)
        patch = fields["names"]
        deleted = fields["removed"]
        if current is not None:
            _check(all(current.get(k) == v for k, v in patch.items()))
            _check(set(deleted).isdisjoint(current))
            if generation % _INTERVAL == 0:
                _check(current == patch)
            names = current
        elif generation % _INTERVAL == 0:
            names = patch
        else:
            _check(prior is not None and set(deleted) <= prior.keys())
            names = prior.copy()
            for k in deleted:
                del names[k]
            names.update(patch)
        _check(len(names) <= _SIZE)
        fields.update(
            names=names, owner=self.owner, contract=self.contract, life=self._life,
            layout=_FORMAT, request=request,
        )
        _check(_hash(encode(fields)) == digest)
        return Stamp(generation, digest), fields

    def _frame(self, row) -> tuple[Stamp, dict]:
        _check(row is not None)
        last = row[0]
        _check(type(last) is int and last >= 0)
        view = self._db.execute("SELECT generation,names FROM headmap WHERE singleton=1").fetchone()
        _check(view is not None and view[0] >= last)
        if view[0] == last:
            reader = _Reader(view[1])
            current = reader.refs()
            reader.done()
            return self._expand(row, current=current)
        first = last - last % _INTERVAL
        rows = self._db.execute(
            "SELECT * FROM history WHERE generation BETWEEN ? AND ? ORDER BY generation",
            (first, last),
        ).fetchall()
        _check(len(rows) == last - first + 1 and rows[-1] == row)
        prior = None
        previous = None
        for index, record in enumerate(rows):
            stamp, frame = self._expand(record, prior)
            _check(stamp.generation == first + index)
            if previous is not None:
                _check(frame["parent"] == previous)
            previous, prior = stamp.digest, frame["names"]
        return stamp, frame

    def _current(self) -> tuple[Stamp, dict]:
        stamp, frame = super()._current()
        # Protect the physical contract even if a format marker was edited.
        definition = self._db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='blocks'"
        ).fetchone()
        _check(definition == (self._block_table,))
        view = self._db.execute("SELECT generation FROM headmap WHERE singleton=1").fetchone()
        _check(view == (stamp.generation,))
        return stamp, frame

    def _frames(self):
        prior = None
        for row in self._db.execute("SELECT * FROM history ORDER BY generation"):
            stamp, frame = self._expand(row, prior)
            prior = frame["names"]
            yield stamp, frame


class RowDeltaJournal(DeltaJournal):
    """The delta encoding with a separate row table and content-key index.

    This format may save overflow space for medium entries. The extra index
    has a fixed cost. Use an explicit, verified copy to change physical layouts.
    """

    _disk = 3
    _block_table = "CREATE TABLE blocks(digest BLOB NOT NULL PRIMARY KEY, data BLOB NOT NULL)"


def _transfer(source: Journal, out: Journal, expected: Stamp) -> None:
    """Copy verified logical data into a newly created, private destination."""
    with source._transaction(False), out._transaction(True):
        if source._current()[0] != expected:
            raise Conflict("source changed during migration")
        out._life = source._life
        out._db.execute("UPDATE identity SET life=?", (out._life,))
        out._identity = out._db.execute("SELECT owner,contract,life,format FROM identity").fetchall()
        # The destination contains only its provisional genesis record.
        _check(out._db.execute("SELECT generation FROM history").fetchall() == [(0,)])
        out._db.execute("DELETE FROM history WHERE generation=0")
        # Logical writes are listed by name. Publish lays out dependencies
        # first, which lets later composite values reuse their columns.
        # Keep only the active parent names between revisions.
        graph = {}
        for stamp, frame in source._frames():
            for name in frame["removed"]:
                del graph[name]
            changed = set(frame["writes"])
            for name in changed:
                entry = decode(source._block(frame["names"][name]))
                graph[name] = tuple(entry["parents"])
            _check(graph.keys() == frame["names"].keys())
            for name in _order(graph):
                if name not in changed:
                    continue
                version = frame["names"][name]
                raw = source._block(version)
                item = decode(raw)
                payload = item["body"]
                out._store_value(name, item["schema"], stamp.generation, payload, source._block(payload))
                out._store_entry(version, raw)
                if item["source"] is not None:
                    out._db.execute(
                        "INSERT INTO sources VALUES(?,?)", (item["source"], stamp.generation)
                    )
            result = out._append(
                stamp.generation, frame["request"], frame["parent"], frame["intent"],
                frame["names"], frame["removed"], frame["writes"], frame["release"],
            )
            _check(result == stamp)
        _check(out._current()[0] == expected)


def _vacant(path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        probe = path.with_name(path.name + suffix)
        if probe.exists() or probe.is_symlink():
            raise FileExistsError(probe)


def copy_journal(
    source: Journal,
    destination: Path,
    *,
    expected: Stamp,
    target: type[Journal],
) -> Stamp:
    """Copy a verified life to a new local file, preserving the entire logical chain.

    Migration is an administrative action requiring access to the full source,
    including retired evidence. Keep a single authoritative writer. The target
    must support same-volume hard links. Existing files are never replaced.
    """
    from .interval import IntervalJournal
    from .shared import SharedJournal, TraceJournal

    layouts = (Journal, DeltaJournal, RowDeltaJournal, IntervalJournal, SharedJournal, TraceJournal)
    if type(source) not in layouts or not any(target is t for t in layouts) or not isinstance(expected, Stamp):
        raise ValueError("expected a journal, stamp and explicit storage format")
    path = Path(destination).absolute()
    _vacant(path)
    if source.verify() != expected:
        raise Conflict("source stamp mismatch")
    with TemporaryDirectory(dir=path.parent, prefix=".ipom-migration-") as work:
        staged = Path(work) / "life.db"
        with target(staged, owner=source.owner, contract=source.contract, create=True) as out:
            _transfer(source, out, expected)
        with target(staged, owner=source.owner, contract=source.contract) as installed:
            _check(installed.verify() == expected)
        # A writer may have advanced the source during validation. Fail closed.
        with source._transaction(True):
            if source._current()[0] != expected:
                raise Conflict("source advanced before installation")
            _vacant(path)
            os.link(staged, path)
    return expected
