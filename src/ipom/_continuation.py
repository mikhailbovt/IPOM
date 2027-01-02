"""Bind an application, its active evidence and typed state to one journal graph."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from ._prepared import Prepared
from .codec import decode, encode
from .exchange import Session
from .execution import Execution
from .experience import _Practice
from .image import Provider, SystemImage
from .induction import _RULE, _selection
from .journal import Conflict, Corrupt, Record, Snapshot, _affected, _check
from .manifest import SystemManifest, _digest
from .ports import Lineage, _Cell, _identifier

_SYSTEM = "ipom-system-v1"
_FRAME = "ipom-frame-v1"
_APPROVAL = "ipom-approval-v1"
_PROOF = "ipom-evidence-v1"
_CELL = "ipom-cell-v1"
_DISPATCH = "ipom-dispatch-v1"


def _tag(key: str) -> str:
    return _digest(key.encode())


def _identity(key: str) -> str:
    return "evidence-" + _tag(key)


def _cell(c: _Cell) -> dict:
    t = c.lineage
    return {
        "value": c.value, "owner": t.owner, "entity": t.entity, "producer": t.producer,
        "origin": t.origin, "at": t.revision, "sources": sorted(t.sources),
        "mechanisms": [list(row) for row in sorted(t.mechanisms)],
        "ancestors": [list(row) for row in sorted(t.ancestors)],
    }


def _unpack(d: dict) -> _Cell:
    lineage = Lineage(
        d["owner"], d["entity"], d["producer"], d["origin"], d["at"], None,
        frozenset(d["sources"]), frozenset(tuple(row) for row in d["mechanisms"]),
        frozenset(tuple(row) for row in d["ancestors"]),
    )
    return _Cell(d["value"], lineage)


def _derived(kind: str, schema: str, value, parents) -> Record:
    return Record(kind, schema, value, tuple(sorted(set(parents))))


def _equal(x: Record, y: Record) -> bool:
    return (
        (x.kind, x.schema, x.source, x.branch, x.parents)
        == (y.kind, y.schema, y.source, y.branch, y.parents)
        and encode(x.value) == encode(y.value)
    )


def difference(base: Snapshot, desired: dict[str, Record]) -> tuple[dict, tuple]:
    """Keep exact independent versions. Rebind every transitive consumer of a change."""
    before = base.records
    drop = tuple(sorted(before.keys() - desired.keys()))
    changes = {k for k, v in desired.items() if k not in before or not _equal(before[k], v)}
    edits = changes | _affected(before, changes.union(drop))
    return {k: desired[k] for k in sorted(edits) if k in desired}, drop


def _derived_cell(c: _Cell, kind: str) -> Record:
    links = ["enabled_" + name for name, _ in c.lineage.mechanisms]
    links.extend("slot_" + key for key, _ in c.lineage.ancestors)
    return _derived(kind, _CELL, _cell(c), links)


def _verify_cell(session: Session, key: str, cell: _Cell, private: bool) -> None:
    info = cell.lineage
    _check(info.owner == session.owner and info.branch is None)
    _check(type(info.revision) is int and 0 < info.revision <= session.revision)
    _check(bool(info.sources) and info.sources <= session._live)
    if private:
        spec = session._regions[key].spec
        _check(key == info.producer == info.entity and spec.carry is not None)
        spec.carry.check(cell.value, session._batch, session._device)
    else:
        address = session.ports[key]
        _check(info.entity == address.entity)
        address.schema.check(cell.value, session._batch, session._device)
        if address.observed:
            _check(
                info.producer == "ingress" and info.origin == "observed"
                and not info.mechanisms and not info.ancestors and len(info.sources) == 1
            )
            return
        _check(info.producer in address.writers)
    _check(info.origin == "inferred" and bool(info.ancestors))
    entry = session._regions[info.producer]
    _check(entry.closure <= info.mechanisms and entry.evidence <= info.sources)
    actual = set()
    for name, version in info.mechanisms:
        part = session._regions[name]
        _check(part.spec.version == version and part.closure <= info.mechanisms)
        actual.update(part.evidence)
    for name, version in info.ancestors:
        parent = session._visible[name].lineage
        _check(type(version) is int and version == parent.revision < info.revision)
        _check(parent.mechanisms <= info.mechanisms and parent.ancestors <= info.ancestors)
        actual.update(parent.sources)
    _check(actual == info.sources)


@dataclass
class Frame:
    image: SystemImage
    view: Session
    proofs: dict[str, bytes]
    clocks: dict[str, int]
    approval: dict
    practice: _Practice = field(default_factory=_Practice)
    execution: Execution | None = None

    def require_idle(self) -> None:
        self.view._real()
        if self.execution is not None:
            raise Conflict("advance or interrupt the active program first")

    def validate(self, *, prepared: Prepared | None = None) -> None:
        s = self.view
        s._real()
        _check(s._live.isdisjoint(s._retired) and self.proofs.keys() <= s._live)
        for source in s._live | s._retired:
            _identifier(source)
        _check(self.clocks.keys() == s.versions().keys())
        _check(all(type(t) is int and t >= 0 for t in self.clocks.values()))
        _check(all(entry.evidence <= self.proofs.keys() for entry in s._regions.values()))
        _check(all(type(value) is bytes and value for value in self.proofs.values()))
        _check(type(s.revision) is int and s.revision >= 0)
        _check(self.approval["image"] == self.image.digest)
        self.practice.validate(self, prepared=prepared)
        for name, item in self.practice.personal.items():
            if item["rule"] == _RULE:
                _selection(self, name)
        if self.execution is not None:
            self.execution._bind(self)
        for key, cell in s._visible.items():
            _verify_cell(s, key, cell, False)
            if cell.lineage.origin == "observed":
                _check(cell.lineage.sources.isdisjoint(self.proofs))
        for key, cell in s._private.items():
            _verify_cell(s, key, cell, True)
            _check(self.clocks[key] > 0)

    def records(
        self, previous: Snapshot, log: list, release: str | None, *, prepared: Prepared | None = None,
    ) -> dict[str, Record]:
        self.validate(prepared=prepared)
        s = self.view
        spec = self.image.manifest
        records = {}
        for digest, blob in self.image.blocks.items():
            key = "blob_" + digest
            old = previous.records.get(key)
            source = old.source if old else "block-" + _tag(previous.stamp.digest + digest)
            records[key] = Record("base", "ipom-block-v1", decode(blob), source=source)
        ids = spec.identities()
        for name, c in spec.components.items():
            parents = ["part_" + dep for dep in c.requires] + ["blob_" + c.digest]
            records["part_" + name] = _derived("state", "ipom-part-v1", ids[name], parents)
        records["system"] = _derived(
            "state", _SYSTEM, spec.to_bytes(), ["part_" + n for n in spec.components]
        )
        records["approval"] = _derived("state", _APPROVAL, self.approval, ["system"])
        for source, payload in self.proofs.items():
            records["proof_" + _tag(source)] = Record(
                "base", _PROOF, {"name": source, "raw": payload}, source=_identity(source)
            )
        for name, lesson in self.practice.personal.items():
            parents = ["part_" + name] + ["proof_" + _tag(x) for x in lesson["support"]]
            records["training_" + name] = _derived("training", "ipom-private-v1", lesson, parents)
        for name, entry in s._regions.items():
            parents = ["part_" + name] + ["proof_" + _tag(x) for x in entry.evidence]
            if name in self.practice.personal:
                parents.append("training_" + name)
            parents.extend("enabled_" + dep for dep in entry.spec.requires)
            records["enabled_" + name] = _derived(
                "state", "ipom-active-v1", entry.spec.version, parents
            )
        for question, value in self.practice.questions.items():
            parents = ["enabled_" + value["producer"]]
            if value["label"] is not None:
                parents.append("proof_" + _tag(value["label"]))
            records["question_" + _tag(question)] = _derived(
                "intent", "ipom-question-v1", value, parents
            )
        for key, c in s._visible.items():
            if c.lineage.origin == "observed":
                source, = c.lineage.sources
                records["slot_" + key] = Record(
                    "observation", _CELL, _cell(c), source=_identity(source)
                )
            else:
                records["slot_" + key] = _derived_cell(c, "inferred")
        for name, c in s._private.items():
            records["carry_" + name] = _derived_cell(c, "state")
        if self.execution is not None:
            if release is not None:
                raise Conflict("partial results are private")
            records["execution"] = self.execution._record()
        state = {
            "image": self.image.digest, "batch": s._batch, "revision": s.revision,
            "clocks": dict(self.clocks), "live": sorted(s._live), "retired": sorted(s._retired),
            "log": log, "release": release,
            "causes": dict(self.practice.causes), "suspended": sorted(self.practice.suspended),
        }
        records["control"] = _derived("state", _FRAME, state, list(records))
        if release is not None:
            if s.explain(release).origin != "inferred":
                raise Conflict("only a real, current inference is eligible")
            payload = {
                "image": self.image.digest, "address": release, "value": s.read(release),
                "revision": s.revision, "owner": s.owner,
            }
            records["dispatch"] = _derived(
                "inferred", _DISPATCH, payload, ["control", "slot_" + release]
            )
        return records


def _restore(
    snapshot: Snapshot,
    owner: str,
    application: str,
    digest: str,
    memory: str,
    drivers: Sequence[Provider] | None,
    prepared: Prepared | None,
) -> Frame:
    records = snapshot.records
    meta = snapshot.read("control", _FRAME)
    if meta["image"] != digest:
        raise Conflict("the active image has changed")
    header = snapshot.read("system", _SYSTEM)
    spec = (SystemManifest.restore(header, expected=digest) if prepared is None
            else prepared.manifest(header, digest))
    _check(spec.name == application and spec.policy.memory == memory)
    blocks = {k[5:]: encode(rec.value) for k, rec in records.items() if k.startswith("blob_")}
    image = SystemImage(spec, blocks)
    retired = frozenset(meta["retired"])
    practice = _Practice(
        questions={r.value["request"]: r.value for k, r in records.items() if k.startswith("question_")},
        personal={k[9:]: r.value for k, r in records.items() if k.startswith("training_")},
        causes=dict(meta["causes"]), suspended=set(meta["suspended"]),
    )
    state = image._assemble(
        owner, drivers, meta["batch"], retired, personal=practice.personal,
        suspended=frozenset(practice.suspended),
    )
    state._live, state._retired = set(meta["live"]), set(retired)
    state._revision = meta["revision"]
    proofs = {}
    for name, rec in records.items():
        if name.startswith("slot_"):
            state._visible[name[5:]] = _unpack(rec.value)
        elif name.startswith("carry_"):
            state._private[name[6:]] = _unpack(rec.value)
        elif name.startswith("proof_"):
            proofs[rec.value["name"]] = rec.value["raw"]
    item = Frame(image, state, proofs, dict(meta["clocks"]), snapshot.read("approval", _APPROVAL), practice)
    if "execution" in records:
        item.execution = Execution._read(snapshot.read("execution", "ipom-execution-v1"))
    rebuilt = item.records(snapshot, meta["log"], meta["release"], prepared=prepared)
    _check(difference(snapshot, rebuilt) == ({}, ()))
    return item


def restore(
    snapshot: Snapshot,
    owner: str,
    application: str,
    digest: str,
    memory: str,
    drivers: Sequence[Provider] | None = None,
    prepared: Prepared | None = None,
) -> Frame:
    """Read only under a verified head, rebuilding the entire logical graph."""
    if not snapshot.records:
        raise Conflict("no deployed application")
    try:
        return _restore(snapshot, owner, application, digest, memory, drivers, prepared)
    except (KeyError, IndexError, AttributeError, ValueError, TypeError, OverflowError) as exc:
        raise Corrupt("inconsistent personal state or incompatible application") from exc
