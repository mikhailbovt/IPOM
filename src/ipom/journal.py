"""A versioned, one-owner store for active state and durable provenance."""

import sqlite3
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ._prepared import Prepared
from .codec import decode, encode
from .ports import _identifier, _names
from .workspace import check_name

_KINDS = ("observation", "base", "program", "training", "state", "intent", "inferred", "imagined")
_PRIMARY = ("observation", "base")
_SIZE = 4096
_FORMAT = 1


class Conflict(RuntimeError):
    """The transaction cannot be reconciled with this head or identifier."""


class Corrupt(RuntimeError):
    """The requested state cannot be reconstructed from intact evidence."""


def _hash(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _check(ok: bool) -> None:
    if not ok:
        raise Corrupt("inconsistent journal contents")


@dataclass(frozen=True)
class Stamp:
    generation: int
    digest: str

    def __post_init__(self) -> None:
        if (
            type(self.generation) is not int
            or self.generation < 0
            or type(self.digest) is not str
            or len(self.digest) != 64
            or not set(self.digest).issubset("0123456789abcdef")
        ):
            raise ValueError("invalid revision stamp")


@dataclass(frozen=True, eq=False)
class Record:
    """One named fact or derivative. Parents refer to names in the resulting snapshot."""

    kind: str
    schema: str
    value: Any
    parents: tuple[str, ...] = ()
    source: str | None = None
    branch: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.schema)
        _names(self.parents)
        if self.kind not in _KINDS:
            raise ValueError("unknown record kind")
        if self.kind in _PRIMARY:
            _identifier(self.source)
            if self.parents:
                raise ValueError("a primary record cannot be derived")
        elif self.source is not None or not self.parents:
            raise ValueError("a derivative needs parents and cannot declare an observation")
        if self.kind == "imagined":
            _identifier(self.branch)
        elif self.branch is not None:
            raise ValueError("only imagined records may identify an alternative")


@dataclass(frozen=True, eq=False)
class Snapshot:
    """Independent CPU copies and immutable revision identifiers."""

    stamp: Stamp
    records: Mapping[str, Record]
    versions: Mapping[str, str]

    def read(self, name: str, schema: str) -> Any:
        record = self.records[name]
        if schema != record.schema:
            raise ValueError("incompatible record schema")
        return record.value


@dataclass(frozen=True)
class Evidence:
    """Non-executable metadata about a particular historical address."""

    version: str
    generation: int
    kind: str
    schema: str
    parents: Mapping[str, str]
    source: str | None
    branch: str | None


@dataclass(frozen=True)
class Inspection:
    """A verified historical description without values or rights to publish."""

    stamp: Stamp
    request: str
    issued: str | None
    addresses: Mapping[str, Evidence]


@dataclass(frozen=True)
class Acknowledgement:
    stamp: Stamp
    request: str
    removed: tuple[str, ...]
    repeated: bool
    released: str | None
    response: bytes | None = None


def _source(record: Record, raw: bytes) -> dict:
    return dict(kind=record.kind, schema=record.schema, parents=sorted(record.parents),
                source=record.source, branch=record.branch, body=_hash(raw))


def _order(graph: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Topological order without recursion, rejecting cycles and hidden dependencies."""
    missing = {k: len(v) for k, v in graph.items()}
    ready = sorted(k for k, size in missing.items() if not size)
    children: dict[str, list[str]] = {k: [] for k in graph}
    for key in sorted(graph):
        for name in graph[key]:
            if name not in children:
                raise ValueError("missing parent " + name)
            children[name].append(key)
    result = []
    while ready:
        name = ready.pop()
        result.append(name)
        for child in children[name]:
            missing[child] -= 1
            if not missing[child]:
                ready.append(child)
    if len(result) != len(graph):
        raise ValueError("cyclic records")
    return result


def _affected(previous: Mapping[str, Record], roots: set[str]) -> set[str]:
    lost = roots.intersection(previous)
    graph = {k: v.parents for k, v in previous.items()}
    for name in _order(graph):
        if not lost.isdisjoint(graph[name]):
            lost.add(name)
    return lost


class Journal:
    """SQLite transactions for a single owner and an exact application contract.

    A fresh observation has a globally unique source identifier within this
    journal. Replacing an address invalidates its downstream closure. This is
    a local evidence store, with no automatic external effects.
    """

    _disk = _FORMAT
    _prepared: Prepared | None = None

    def __init__(self, path: Path | str, *, owner: str, contract: str, create: bool = False):
        _identifier(owner)
        _identifier(contract)
        if type(create) is not bool:
            raise ValueError("expected explicit create flag")
        path = Path(path).resolve()
        if create:
            with path.open("xb"):
                pass
        self._db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None)
        self._owner, self._contract = owner, contract
        try:
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("PRAGMA temp_store=MEMORY")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.execute("PRAGMA foreign_keys=ON")
            if create:
                self._setup()
            self._identity = self._db.execute("SELECT owner, contract, life, format FROM identity").fetchall()
            _check(len(self._identity) == 1)
            who, profile, self._life, layout = self._identity[0]
            if who != owner or profile != contract or layout != self._disk:
                raise Conflict("owner, application contract or journal version does not match")
            self.snapshot()
        except BaseException:
            self._db.close()
            raise

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def contract(self) -> str:
        return self._contract

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._prepared = None
        self._db.close()

    @contextmanager
    def _transaction(self, write: bool):
        self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

    def _setup(self) -> None:
        mode = self._db.execute("PRAGMA journal_mode=DELETE").fetchone()
        if mode != ("delete",):
            raise RuntimeError("rollback journal unavailable")
        self._life = uuid.uuid4().hex
        with self._transaction(True):
            self._db.execute("CREATE TABLE identity(owner TEXT, contract TEXT, life TEXT, format INTEGER)")
            self._db.execute("INSERT INTO identity VALUES(?,?,?,?)",
                             (self.owner, self.contract, self._life, self._disk))
            self._create_blocks()
            self._db.execute("CREATE TABLE sources(id TEXT PRIMARY KEY, generation INTEGER NOT NULL)")
            self._db.execute("CREATE TABLE latest(singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                             "generation INTEGER NOT NULL, digest TEXT NOT NULL)")
            self._db.execute("CREATE TABLE history(generation INTEGER PRIMARY KEY, request TEXT UNIQUE NOT NULL, "
                             "digest TEXT NOT NULL, data BLOB NOT NULL)")
            self._append(0, "", "", "", {}, [], [], None)

    def _append(self, generation, request, parent, intent, names, replaced, writes, release) -> Stamp:
        raw = encode(dict(owner=self.owner, contract=self.contract, life=self._life, layout=_FORMAT,
                          generation=generation, request=request, parent=parent, intent=intent,
                          names=names, removed=sorted(replaced), writes=sorted(writes), release=release))
        stamp = Stamp(generation, _hash(raw))
        self._db.execute("INSERT INTO history VALUES(?,?,?,?)", (generation, request, stamp.digest, raw))
        self._db.execute("INSERT OR REPLACE INTO latest VALUES(1,?,?)", (generation, stamp.digest))
        return stamp

    def _create_blocks(self) -> None:
        self._db.execute("CREATE TABLE blocks(digest TEXT PRIMARY KEY, data BLOB NOT NULL)")

    def _store_value(
        self, name: str, schema: str, generation: int, digest: str, data: bytes, record: Record | None = None,
    ) -> None:
        self._store(digest, data)

    def _store_entry(self, digest: str, data: bytes) -> None:
        self._store(digest, data)

    def _frames(self):
        for row in self._db.execute("SELECT * FROM history ORDER BY generation"):
            yield self._frame(row)

    def _store(self, digest: str, data: bytes) -> None:
        self._db.execute("INSERT OR IGNORE INTO blocks VALUES(?,?)", (digest, data))
        _check(self._block(digest) == data)

    def _block(self, digest: str) -> bytes:
        row = self._db.execute("SELECT data FROM blocks WHERE digest=?", (digest,)).fetchone()
        _check(row is not None and _hash(row[0]) == digest)
        return row[0]

    def _frame(self, row) -> tuple[Stamp, dict]:
        _check(row is not None)
        generation, request, digest, blob = row
        _check(_hash(blob) == digest)
        data = decode(blob)
        _check(data["owner"] == self.owner and data["contract"] == self.contract
               and data["life"] == self._life and data["layout"] == _FORMAT
               and generation == data["generation"] and request == data["request"]
               and len(data["names"]) <= _SIZE)
        return Stamp(generation, digest), data

    def _current(self) -> tuple[Stamp, dict]:
        _check(self._db.execute("SELECT owner, contract, life, format FROM identity").fetchall() == self._identity)
        stamp, frame = self._frame(
            self._db.execute("SELECT * FROM history ORDER BY generation DESC LIMIT 1").fetchone()
        )
        latest = self._db.execute("SELECT generation,digest FROM latest WHERE singleton=1").fetchone()
        _check(latest == (stamp.generation, stamp.digest))
        if stamp.generation:
            prev = self._db.execute("SELECT digest FROM history WHERE generation=?",
                                    (stamp.generation - 1,)).fetchone()
            _check(prev == (frame["parent"],))
        return stamp, frame

    def _load(self, stamp: Stamp, frame: dict, *, full: bool = True) -> Snapshot:
        prepared = self._prepared
        records = {}
        names = frame["names"]
        for key, digest in names.items():
            raw = self._block(digest)
            item = decode(raw) if prepared is None else prepared.entry(digest, raw)
            _check(item["name"] == key and item["life"] == self._life and 0 < item["at"] <= stamp.generation)
            source = item["source"]
            if source is not None:
                found = self._db.execute("SELECT generation FROM sources WHERE id=?", (source,)).fetchone()
                _check(found == (item["at"],))
            links = item["parents"]
            _check(all(names.get(k) == v for k, v in links.items()))
            body = self._block(item["body"])
            payload = decode(body) if prepared is None else prepared.checked(item["body"], body, full)
            records[key] = Record(item["kind"], item["schema"], payload, tuple(links), source, item["branch"])
        _order({k: v.parents for k, v in records.items()})
        self._branches(records)
        return Snapshot(stamp, MappingProxyType(records), MappingProxyType(names))

    @staticmethod
    def _branches(records: Mapping[str, Record]) -> None:
        for record in records.values():
            for name in record.parents:
                parent = records[name]
                if parent.kind == "imagined" and record.branch != parent.branch:
                    raise ValueError("cannot promote or merge imagined evidence")

    def snapshot(self, *, expected: Stamp | None = None) -> Snapshot:
        """Verify the entire active graph and copy its current, schema-labelled payloads."""
        with self._transaction(False):
            stamp, frame = self._current()
            if expected is not None and expected != stamp:
                raise Conflict("state has changed")
            return self._load(stamp, frame)

    def review(self, at: Stamp) -> Inspection:
        """Inspect one previously known cut, even if its sources were later revoked.

        This validates the selected cut, its immediate links and its data.
        Use verify() for a full chain audit. Use snapshot() for a live read.
        """
        if not isinstance(at, Stamp) or at.generation >= 2**63:
            raise ValueError("expected a representable historical stamp")
        with self._transaction(False):
            tip, _ = self._current()
            if at.generation > tip.generation:
                raise Conflict("unknown future revision")

            def get(generation: int):
                return self._frame(
                    self._db.execute("SELECT * FROM history WHERE generation=?", (generation,)).fetchone()
                )

            stamp, frame = get(at.generation)
            if stamp != at:
                raise Conflict("foreign or changed history")
            previous = get(at.generation - 1)[0].digest if at.generation else ""
            _check(frame["parent"] == previous)
            if at != tip:
                _check(get(at.generation + 1)[1]["parent"] == at.digest)
            chosen = self._load(at, frame)
            evidence = {}
            for key, record in chosen.records.items():
                version = chosen.versions[key]
                item = decode(self._block(version))
                evidence[key] = Evidence(
                    version, item["at"], record.kind, record.schema,
                    MappingProxyType(dict(item["parents"])), record.source, record.branch,
                )
            released = frame["release"]
            if released is not None:
                _check(released in evidence and evidence[released].kind == "inferred")
            return Inspection(at, frame["request"], released, MappingProxyType(evidence))

    def lookup(self, request: str) -> Acknowledgement | None:
        """Resolve a possibly committed request. Never reissue an old response."""
        _identifier(request)
        with self._transaction(False):
            self._current()
            row = self._db.execute("SELECT * FROM history WHERE request=?", (request,)).fetchone()
            if row is None:
                return None
            stamp, data = self._frame(row)
            return Acknowledgement(stamp, request, tuple(data["removed"]), True, None)

    def publish(
        self,
        expected: Stamp,
        request: str,
        writes: Mapping[str, Record],
        *,
        drop: tuple[str, ...] = (),
        release: str | None = None,
    ) -> Acknowledgement:
        """Atomically change the head, cascade invalidations and optionally release an inference."""
        _identifier(request)
        if not isinstance(expected, Stamp) or not isinstance(writes, Mapping):
            raise ValueError("expected a stamp and a mapping")
        current = dict(writes)
        _names(tuple(current))
        _names(drop)
        if release is not None:
            check_name(release)
        if set(drop).intersection(current) or (not drop and not current and release is None):
            raise ValueError("contradictory or empty change")
        if not all(isinstance(v, Record) for v in current.values()):
            raise ValueError("expected records")
        blobs = {name: encode(rec.value) for name, rec in current.items()}
        descriptions = {name: _source(rec, blobs[name]) for name, rec in current.items()}
        intent = _hash(encode(dict(base=expected.digest, at=expected.generation, request=request,
                                   writes=descriptions, drop=sorted(drop), release=release)))
        with self._transaction(True):
            stamp, frame = self._current()
            prior = self._db.execute("SELECT * FROM history WHERE request=?", (request,)).fetchone()
            if prior is not None:
                was, info = self._frame(prior)
                if info["intent"] != intent:
                    raise Conflict("request already used with different contents")
                return Acknowledgement(was, request, tuple(info["removed"]), True, None)
            if stamp != expected:
                raise Conflict("wrong base revision")
            old = self._load(stamp, frame, full=False)
            if not set(drop).issubset(old.records):
                raise Conflict("cannot withdraw an inactive name")
            replaced = _affected(old.records, set(drop).union(current))
            retained = {k: v for k, v in old.records.items() if k not in replaced}
            records = {**retained, **current}
            if len(records) > _SIZE:
                raise ValueError("active address budget exceeded")
            order = _order({k: v.parents for k, v in records.items()})
            self._branches(records)
            if release is not None and (release not in records or records[release].kind != "inferred"):
                raise Conflict("only a live inference can be released")
            generation = stamp.generation + 1
            names = {k: old.versions[k] for k in retained}
            for key in order:
                if key not in current:
                    continue
                item = descriptions[key]
                source = item["source"]
                if source is not None:
                    try:
                        self._db.execute("INSERT INTO sources VALUES(?,?)", (source, generation))
                    except sqlite3.IntegrityError as exc:
                        raise Conflict("duplicate source, including a retired source") from exc
                self._store_value(key, item["schema"], generation, item["body"], blobs[key], current[key])
                links = {name: names[name] for name in item["parents"]}
                raw = encode(dict(item, name=key, at=generation, life=self._life, parents=links))
                names[key] = _hash(raw)
                self._store_entry(names[key], raw)
            removed = tuple(sorted(replaced - set(current)))
            new = self._append(generation, request, stamp.digest, intent, names, removed, current, release)
            # Verify the complete new head under the publishing transaction.
            # A silent state change needs the same barrier as a release.
            last, saved = self._current()
            _check(new == last)
            self._load(last, saved, full=False)
            response = None
            if release is not None:
                response = self._block(decode(self._block(names[release]))["body"])
            return Acknowledgement(new, request, removed, False, release, response)

    def verify(self) -> Stamp:
        """Validate all history, including withdrawn data. Never serve historical records."""
        with self._transaction(False):
            tip, _ = self._current()
            _check(self._db.execute("PRAGMA quick_check").fetchall() == [("ok",)])
            prev = ""
            active: dict[str, str] = {}
            known: dict[str, int] = {}
            for i, (stamp, meta) in enumerate(self._frames()):
                _check(stamp.generation == i and meta["parent"] == prev)
                snap = self._load(stamp, meta)
                additions, discarded = set(meta["writes"]), set(meta["removed"])
                _check(set(active) - set(snap.versions) == discarded)
                _check(set(snap.versions) == (set(active) - discarded) | additions)
                for name, key in snap.versions.items():
                    if name in additions:
                        _check(decode(self._block(key))["at"] == i)
                        source = snap.records[name].source
                        if source is not None:
                            _check(source not in known)
                            known[source] = i
                    else:
                        _check(active.get(name) == key)
                released = meta["release"]
                if released is not None:
                    _check(released in snap.records and snap.records[released].kind == "inferred")
                active = dict(snap.versions)
                prev = stamp.digest
            _check(prev == tip.digest and dict(self._db.execute("SELECT * FROM sources")) == known)
            return tip
