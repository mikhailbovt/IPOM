"""Share exact suffixes of batched values within a single evidence file."""

from struct import Struct

from torch import Tensor

from .codec import _MAX_SIZE, _encode, decode
from .interval import _HEADER, IntervalJournal, _parts
from .journal import Record, _check, _hash

# All coordinates and lengths describe bytes. A segment contains raw rows,
# never a reference, program, permission, record handle or revision.
_VIEW = Struct(">IIIB")
_ROWS = Struct(">I")
_MIN_BYTES = 4096
_MAX_ROWS = 4096
_MAX_PARTS = 8
_TAIL = 16
_SEGMENTS = (
    "CREATE TABLE segments(digest BLOB NOT NULL PRIMARY KEY, height INTEGER NOT NULL, "
    "width INTEGER NOT NULL, ending BLOB NOT NULL, data BLOB NOT NULL, "
    "CHECK(height>0 AND width>0 AND length(data)=height*width))"
)
_BY_END = "CREATE INDEX by_end ON segments(height,ending,width)"


def _matrix(value, raw: bytes) -> tuple[int, int, int] | None:
    """Locate the contiguous data of the top-level value tensor in codec v1."""
    if type(value) is not dict:
        return None
    tensor = value.get("value")
    if type(tensor) is not Tensor or tensor.ndim != 2:
        return None
    rows, columns = tensor.shape
    size = tensor.numel() * tensor.element_size()
    if not 0 < rows <= _MAX_ROWS or size < _MIN_BYTES or not columns:
        return None
    offsets = {}
    template = _encode(dict(value, value=None), offsets)
    start, end = offsets["value"]
    # Tag, type, rank and two four-byte dimensions precede the tensor data.
    begin = start + 11
    _check(begin + size == len(raw) - (len(template) - end))
    _check(raw[start:start+1] == b"t" and raw[start+2] == 2)
    return rows, begin, size


def _key(height: int, raw: bytes) -> bytes:
    return bytes.fromhex(_hash(_ROWS.pack(height) + raw))


def _strip(raw: bytes, stride: int, start: int, width: int) -> bytes:
    if not start and width == stride:
        return raw
    return b"".join(raw[i:i+width] for i in range(start, len(raw), stride))


class SharedJournal(IntervalJournal):
    """Reuse identical columns of matrix-valued workspace cells and releases.

    Sharing changes the physical journal only. Each logical body retains its
    independent digest and is returned as a complete, owned value. The format
    keeps old evidence after a withdrawal just like the other journals.
    """

    _disk = 5
    _block_table = (
        "CREATE TABLE blocks(digest BLOB NOT NULL PRIMARY KEY CHECK(length(digest)=32), "
        "data BLOB NOT NULL CHECK(length(data)>1))"
    )

    def _create_blocks(self) -> None:
        super()._create_blocks()
        self._db.execute(_SEGMENTS)
        self._db.execute(_BY_END)

    def _current(self):
        result = super()._current()
        declarations = dict(self._db.execute(
            "SELECT name,sql FROM sqlite_master WHERE name IN ('segments','by_end')"
        ))
        _check(declarations == {"segments": _SEGMENTS, "by_end": _BY_END})
        return result

    def _other_references(self):
        return set()

    def _frames(self):
        refs = self._other_references()
        for header, in self._db.execute(
            "SELECT substr(data,2,?) FROM blocks WHERE substr(data,1,1)=x'03'",
            (_VIEW.size + 32 * _MAX_PARTS,),
        ):
            _check(type(header) is bytes and len(header) >= _VIEW.size)
            count = _VIEW.unpack_from(header)[-1]
            stop = _VIEW.size + count * 32
            _check(1 <= count <= _MAX_PARTS and len(header) >= stop)
            refs.update(header[i:i+32] for i in range(_VIEW.size, stop, 32))
        _check(refs == {key for key, in self._db.execute("SELECT digest FROM segments")})
        yield from super()._frames()

    def _save_segment(self, height: int, value: bytes) -> bytes:
        ref = _key(height, value)
        self._db.execute(
            "INSERT OR IGNORE INTO segments VALUES(?,?,?,?,?)",
            (ref, height, len(value) // height, value[-_TAIL:], value),
        )
        return ref

    def _load_segment(self, ref: bytes, height: int, limit: int):
        row = self._db.execute(
            "SELECT height,width,ending,data FROM segments WHERE digest=? AND length(data)<=?",
            (ref, limit),
        ).fetchone()
        _check(row is not None)
        rows, width, ending, raw = row
        _check(type(raw) is bytes and type(rows) is int and rows == height)
        _check(type(width) is int and width > 0 and len(raw) == height * width)
        _check(ending == raw[-_TAIL:] and _key(height, raw) == ref)
        return width, raw

    def _split(self, raw: bytes, height: int) -> list[bytes]:
        stride = remaining = len(raw) // height
        refs = []
        while remaining:
            match = None
            if remaining >= _TAIL and len(refs) < _MAX_PARTS - 1:
                end = len(raw) - stride + remaining
                widths = self._db.execute(
                    "SELECT DISTINCT width FROM segments WHERE height=? AND ending=? "
                    "AND width BETWEEN ? AND ? ORDER BY width DESC LIMIT 8",
                    (height, raw[end-_TAIL:end], _TAIL, remaining),
                ).fetchall()
                for width, in widths:
                    _check(type(width) is int and _TAIL <= width <= remaining)
                    candidate = _strip(raw, stride, remaining - width, width)
                    ref = _key(height, candidate)
                    # The short ending is a search hint only. Compare all bytes.
                    row = self._db.execute("SELECT data FROM segments WHERE digest=?", (ref,)).fetchone()
                    if row is not None:
                        _check(row == (candidate,))
                        match = width, ref
                        break
            if match is None:
                value = _strip(raw, stride, 0, remaining)
                match = remaining, self._save_segment(height, value)
            width, digest = match
            refs.append(digest)
            remaining -= width
        return refs[::-1]

    def _store_value(
        self, name: str, schema: str, generation: int, digest: str, data: bytes, record: Record | None = None,
    ) -> None:
        if schema in ("ipom-cell-v1", "ipom-dispatch-v1") and len(data) >= _MIN_BYTES:
            shape = _matrix(decode(data) if record is None else record.value, data)
            if shape is not None:
                if self._db.execute("SELECT 1 FROM blocks WHERE digest=?", (bytes.fromhex(digest),)).fetchone():
                    _check(self._block(digest) == data)
                    return
                rows, begin, size = shape
                parts = self._split(data[begin:begin+size], rows)
                header = b"\x03" + _VIEW.pack(rows, begin, size, len(parts))
                compact = header + b"".join(parts) + data[:begin] + data[begin+size:]
                self._put_block(digest, data, compact)
                return
        super()._store_value(name, schema, generation, digest, data, record)

    def _expand_body(self, tag: int, data: bytes) -> bytes:
        if tag != 3:
            return super()._expand_body(tag, data)
        _check(len(data) > _VIEW.size)
        height, begin, size, count = _VIEW.unpack_from(data)
        _check(1 <= count <= _MAX_PARTS and 1 <= height <= _MAX_ROWS)
        rest = data[_VIEW.size+32*count:]
        _check(11 <= begin <= len(rest) and _MIN_BYTES <= size <= _MAX_SIZE - len(rest))
        _check(size % height == 0)
        pieces = []
        missing = size
        for i in range(_VIEW.size, _VIEW.size+32*count, 32):
            ref = data[i:i+32]
            width, raw = self._load_segment(ref, height, missing)
            pieces.append((width, raw))
            missing -= len(raw)
        _check(not missing)
        view = pieces[0][1] if count == 1 else b"".join(
            raw[j*width:(j+1)*width] for j in range(height) for width, raw in pieces
        )
        return rest[:begin] + view + rest[begin:]


# Format 6 starts every interval body with the existing generation and two
# field offsets. Then come a count and up to sixteen non-recursive extents.
_EXTENT = Struct(">III32s")
_LIMIT = 16


def _locations(header: bytes):
    _check(type(header) is bytes and len(header) > 0 and header[0] <= _LIMIT)
    at = 1
    result = []
    end = 0
    for _ in range(header[0]):
        _check(at + _EXTENT.size <= len(header))
        offset, rows, size, ref = _EXTENT.unpack_from(header, at)
        _check(1 <= rows <= _MAX_ROWS and size >= _MIN_BYTES and size % rows == 0)
        _check(end + 11 <= offset <= _MAX_SIZE - size)
        result.append((offset, rows, size, ref))
        end = offset + size
        at += _EXTENT.size
    return result, at


class TraceJournal(SharedJournal):
    """Also reuse exact matrices in the events of a control record.

    Sharing spans observations and workspace slots, even when a slot has
    since been overwritten. An event never borrows another record's rights.
    """

    _disk = 6
    _block_table = (
        "CREATE TABLE blocks(digest BLOB NOT NULL PRIMARY KEY CHECK(length(digest)=32), "
        "data BLOB NOT NULL CHECK(typeof(data)='blob' AND length(data)>1))"
    )

    def _other_references(self):
        refs = set()
        for header, in self._db.execute(
            "SELECT substr(data,?,?) FROM blocks WHERE substr(data,1,1)=x'02'",
            (2 + _HEADER.size, 1 + _LIMIT * _EXTENT.size),
        ):
            entries, _ = _locations(header)
            refs.update(ref for _, _, _, ref in entries)
        return refs

    def _control(self, value, generation):
        spans = []

        def record(start, tensor):
            if tensor.ndim == 2 and 0 < tensor.size(0) <= _MAX_ROWS and len(spans) < _LIMIT:
                size = tensor.numel() * tensor.element_size()
                if size >= _MIN_BYTES:
                    spans.append((start, tensor.size(0), size))

        parts = _parts(value, generation, on_tensor=record)
        if parts is None:
            return None
        members, physical = parts
        _, first, middle = _HEADER.unpack_from(physical, 1)
        # _parts elides two empty list headers (one byte tag and a
        # four-byte count) when it replaces the source lists by intervals.
        payload = physical[1+_HEADER.size:]
        descriptors = [physical[:1+_HEADER.size], bytes([len(spans)])]
        fields = []
        end = 0
        for start, height, size in spans:
            start -= 5 * (start > first)
            start -= 5 * (start > first + middle)
            fields.append(payload[end:start])
            end = start + size
            ref = self._save_segment(height, payload[start:end])
            descriptors.append(_EXTENT.pack(start, height, size, ref))
        fields.append(payload[end:])
        return members, b"".join(descriptors + fields)

    def _expand_body(self, tag: int, data: bytes) -> bytes:
        if tag != 2:
            return super()._expand_body(tag, data)
        head = data[:_HEADER.size]
        parts, skip = _locations(data[_HEADER.size:_HEADER.size+1+_LIMIT*_EXTENT.size])
        tail = data[_HEADER.size+skip:]
        _check(len(tail) + sum(field[2] for field in parts) <= _MAX_SIZE)
        chunks = [head]
        cursor = end = 0
        for offset, height, size, ref in parts:
            stop = cursor + offset - end
            _check(stop <= len(tail) and tail[stop-11:stop-10] == b"t" and tail[stop-9] == 2)
            width, raw = self._load_segment(ref, height, size)
            _check(width * height == size)
            chunks.extend((tail[cursor:stop], raw))
            cursor, end = stop, offset + size
        chunks.append(tail[cursor:])
        return super()._expand_body(tag, b"".join(chunks))
