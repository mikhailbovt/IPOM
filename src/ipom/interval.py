"""An interval index for source membership in long-lived delta journals."""

from struct import Struct

from .codec import _MAX_NODES, _MAX_SIZE, _encode, decode
from .delta import RowDeltaJournal
from .journal import Record, _check

_HEADER = Struct(">QII")
_COUNT = Struct(">I")
_SOURCES = ("live", "retired")
# Each v1 string starts with its tag and a four-byte length. Binding a
# table of prefixes keeps embedded zeroes in the binary representation.
_PREFIXES = b"".join(b"s" + _COUNT.pack(i) for i in range(1025))
_GATHER = """SELECT count(*),count(CASE WHEN retired=1 THEN 1 END),
       count(CASE WHEN typeof(label)='blob' AND length(label) BETWEEN 1 AND 1024
                       AND typeof(retired)='integer' AND retired IN (0,1) THEN 1 END),
       cast(group_concat(CASE WHEN retired=0 AND length(label)<=1024
                        THEN substr(:prefixes,5*length(label)+1,5)||label END, '') AS BLOB),
       cast(group_concat(CASE WHEN retired=1 AND length(label)<=1024
                        THEN substr(:prefixes,5*length(label)+1,5)||label END, '') AS BLOB)
  FROM (SELECT label,retired FROM periods
         WHERE start<=:point AND (stop IS NULL OR stop>:point)
         ORDER BY label LIMIT :bound)"""
_PERIODS = (
    "CREATE TABLE periods(label BLOB NOT NULL, start INTEGER NOT NULL CHECK(start>0), "
    "stop INTEGER CHECK(stop>start), retired INTEGER NOT NULL CHECK(retired IN(0,1)), "
    "PRIMARY KEY(label,start)) WITHOUT ROWID"
)


def _parts(value, generation: int, *, on_tensor=None) -> tuple[dict[bytes, int], bytes] | None:
    """Only canonical membership sets qualify. Other records are opaque payloads."""
    if type(value) is not dict:
        return None
    value = value.copy()
    entries: dict[bytes, int] = {}
    for retired, key in enumerate(_SOURCES):
        names = value.get(key)
        if type(names) is not list:
            return None
        previous = ""
        for name in names:
            if type(name) is not str or name <= previous or len(name) > 256 or not name.isprintable():
                return None
            label = name.encode("utf8")
            if label in entries:
                return None
            entries[label] = retired
            previous = name
        value[key] = []
    offsets = {}
    small = _encode(value, offsets, on_tensor=on_tensor)
    first, after_first = offsets["live"]
    second, after_second = offsets["retired"]
    middle = small[after_first:second]
    header = _HEADER.pack(generation, first, len(middle))
    return entries, b"\x02" + header + small[:first] + middle + small[after_second:]


def _strings(n: int, raw: bytes | None) -> bytes:
    _check((n == 0 and raw is None) or (n > 0 and type(raw) is bytes))
    return b"l" + _COUNT.pack(n) + (raw or b"")


class IntervalJournal(RowDeltaJournal):
    """Share unchanged membership intervals across physical control blocks.

    Active and retired names remain part of the logical payload. Reading a
    revision still costs at least the size of the complete membership sets.
    The interval index is private to the storage codec, never a source of
    permissions or an independent history of observations.
    """

    _disk = 4
    _block_table = (
        "CREATE TABLE blocks(digest BLOB NOT NULL PRIMARY KEY, data BLOB NOT NULL CHECK(length(data)>1))"
    )

    def _create_blocks(self) -> None:
        super()._create_blocks()
        self._db.execute(_PERIODS)
        self._db.execute("CREATE UNIQUE INDEX open_period ON periods(label) WHERE stop IS NULL")

    def _current(self):
        result = super()._current()
        row = self._db.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='periods'"
        ).fetchone()
        _check(row == (_PERIODS,))
        return result

    def _frames(self):
        # Every boundary must refer to a frame that actually allocated an
        # interval block. In particular a future boundary cannot be dormant.
        edges = {g for g, in self._db.execute(
            "SELECT start FROM periods UNION SELECT stop FROM periods WHERE stop IS NOT NULL"
        )}
        for stamp, frame in super()._frames():
            g = stamp.generation
            if g in edges:
                _check("control" in frame["writes"])
                entry = decode(self._block(frame["names"]["control"]))
                prefix = self._db.execute(
                    "SELECT substr(data,1,9) FROM blocks WHERE digest=?", (bytes.fromhex(entry["body"]),)
                ).fetchone()
                _check(prefix == (b"\x02" + g.to_bytes(8, "big"),))
                edges.remove(g)
            yield stamp, frame
        _check(not edges)

    def _control(self, value, generation):
        return _parts(value, generation)

    def _store_value(
        self, name: str, schema: str, generation: int, digest: str, data: bytes, record: Record | None = None,
    ) -> None:
        if name != "control" or schema != "ipom-frame-v1":
            return self._store(digest, data)
        if self._db.execute("SELECT 1 FROM blocks WHERE digest=?", (bytes.fromhex(digest),)).fetchone():
            # An identical body keeps its original coordinate, even after a gap.
            _check(self._block(digest) == data)
            return
        # Publication already owns the encoded bytes. Avoid decoding them
        # again to collect names. _put_block still compares every reconstructed
        # byte with that immutable input, even if a caller changed the record.
        parts = self._control(decode(data) if record is None else record.value, generation)
        if parts is None:
            return self._store(digest, data)
        current, physical = parts
        prior = dict(self._db.execute("SELECT label,retired FROM periods WHERE stop IS NULL"))
        self._db.executemany(
            "UPDATE periods SET stop=? WHERE label=? AND stop IS NULL",
            ((generation, label) for label, flag in prior.items() if current.get(label) != flag),
        )
        self._db.executemany(
            "INSERT INTO periods VALUES(?,?,NULL,?)",
            ((label, generation, flag) for label, flag in current.items() if prior.get(label) != flag),
        )
        self._put_block(digest, data, physical)

    def _expand_body(self, tag: int, data: bytes) -> bytes:
        if tag != 2:
            return super()._expand_body(tag, data)
        _check(_HEADER.size < len(data) <= _MAX_SIZE + _HEADER.size)
        generation, first, middle = _HEADER.unpack_from(data)
        rest = data[_HEADER.size:]
        second = first + middle
        _check(0 < generation < 1 << 63 and first < second <= len(rest))
        # UTF-8 byte order preserves scalar order. The sorted subquery
        # supplies both aggregates in one scan. SQL counts every row,
        # including malformed ones. The payload digest checks the result.
        count, retired, valid, live_data, retired_data = self._db.execute(
            _GATHER, dict(prefixes=_PREFIXES, point=generation, bound=_MAX_NODES + 1)
        ).fetchone()
        _check(count == valid and count <= _MAX_NODES)
        left = _strings(count - retired, live_data)
        right = _strings(retired, retired_data)
        _check(len(rest) + len(left) + len(right) <= _MAX_SIZE)
        return b"".join((rest[:first], left, rest[first:second], right, rest[second:]))
