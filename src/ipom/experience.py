"""Personal learning from authorized, time-ordered responses to earlier issues."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from torch import Tensor

from .codec import decode, encode
from .journal import Conflict, Journal, Stamp, _check
from .manifest import _digest, _reference
from .ports import _identifier

if TYPE_CHECKING:
    from .image import RegionContext


@dataclass(frozen=True, eq=False)
class Personal:
    """Opaque, data-only regional payloads. Callbacks must validate their own layouts."""

    associative: Any = None
    parameters: Any = None
    programs: Any = None
    optimizer: Any = None

    def to_bytes(self) -> bytes:
        data = {
            "associative": self.associative, "parameters": self.parameters,
            "programs": self.programs, "optimizer": self.optimizer,
        }
        if all(x is None for x in data.values()):
            raise ValueError("empty personal update")
        return encode(data)

    @classmethod
    def restore(cls, raw: bytes) -> "Personal":
        data = decode(raw)
        if type(data) is not dict or set(data) != {"associative", "parameters", "programs", "optimizer"}:
            raise ValueError("invalid personal record")
        value = cls(**data)
        if value.to_bytes() != raw:
            raise ValueError("noncanonical personal record")
        return value


@dataclass(frozen=True, eq=False)
class Example:
    """One received outcome. The training callback gets its own copies of all values."""

    request: str
    issued: int
    eligible: int
    received: int
    source: str
    field: str
    inputs: Mapping[str, Tensor]
    prediction: Tensor
    target: Tensor


@dataclass(frozen=True)
class Retain:
    """Close assessed outcomes without incorporating them into the active skill."""

    reason: str

    def __post_init__(self) -> None:
        _identifier(self.reason)


@dataclass(frozen=True)
class LearningDecision:
    """Provenance of a reviewed learning action. This conveys no execution rights."""

    region: str
    rule: str
    algorithm: str
    before: str
    after: str
    requests: tuple[str, ...]
    observations: tuple[str, ...]
    retention: Retain | None
    recovered_from: Stamp | None = None
    lost: tuple[str, ...] = ()
    reason: str | None = None


@dataclass(frozen=True)
class Learner:
    """Trusted local update for one region, separately identified from inference code."""

    name: str
    digest: str
    update: Callable[["RegionContext", tuple[Example, ...]], Personal | Retain] = field(
        repr=False, compare=False
    )

    def __post_init__(self) -> None:
        _identifier(self.name)
        _reference(self.digest)
        if not callable(self.update):
            raise ValueError("missing local update")

    @classmethod
    def bind(cls, name: str, material: bytes, update: Callable) -> "Learner":
        if type(material) is not bytes or not material:
            raise ValueError("supply reviewed learning code")
        return cls(name, _digest(material), update)


def _question(view, events, request: str, address: str, issued: int, delay: int) -> dict:
    if type(delay) is not int or delay < 0 or issued + delay >= 2**63:
        raise ValueError("feedback delay must be a nonnegative number of publications")
    line = view.explain(address)
    name = line.producer
    if line.origin != "inferred" or view._regions[name].spec.carry is not None:
        raise Conflict("learning requires a fresh, stateless regional prediction")
    calls = [
        call for event in events if event["op"] == "round" and event["at"] == line.revision
        for call in event["calls"] if call["name"] == name
    ]
    if len(calls) != 1:
        raise Conflict("missing prediction event")
    call, = calls
    reads = call["read"]
    if any(view.explain(k).origin != "observed" for k in reads.values()):
        raise Conflict("learning here requires direct observations")
    fields = [k for k, v in call["write"].items() if v == address]
    if len(fields) != 1:
        raise Conflict("prediction binding mismatch")
    return {
        "request": request, "owner": view.owner, "issued": issued, "eligible": issued + delay,
        "producer": name, "version": view.versions()[name], "sources": sorted(line.sources),
        "role": fields[0], "address": address, "prediction": view.read(address),
        "inputs": {k: view.read(v) for k, v in reads.items()},
        "bindings": dict(reads), "at": line.revision,
    }


def _response(raw: bytes, prepared):
    """Parse immutable metadata once. Check current applicability in the frame."""
    key = _digest(raw) if prepared is not None else None
    if prepared is not None:
        found = prepared.feedback.take(key)
        if found is not None:
            return found
    proof = decode(raw)
    question = proof["question"]
    _check(proof["kind"] == "ipom-response-v1")
    times = question["issued"], question["eligible"], proof["received"]
    _check(all(type(t) is int for t in times) and 0 <= times[0] <= times[1] < times[2])
    _reference(proof["stamp"])
    source, owner, producer = proof["source"], question["owner"], question["producer"]
    parents = question["sources"]
    _check(type(parents) is list and all(type(k) is str for k in parents))
    _check(all(type(k) is str for k in (source, owner, producer)))
    result = source, owner, tuple(parents), producer
    if prepared is not None:
        prepared.feedback.put(key, result, len(raw) + 64)
    return result


@dataclass
class _Practice:
    questions: dict[str, dict] = field(default_factory=dict)
    personal: dict[str, dict] = field(default_factory=dict)
    causes: dict[str, list[str]] = field(default_factory=dict)
    suspended: set[str] = field(default_factory=set)

    def copy(self) -> "_Practice":
        return _Practice(
            self.questions.copy(), self.personal.copy(), self.causes.copy(), self.suspended.copy()
        )

    def ask(self, frame, events, request, release, generation, delay):
        _identifier(request)
        if release is None or request in self.questions:
            raise Conflict("a new issued inference is required")
        item = _question(frame.view, events, request, release, generation, delay)
        item.update(image=frame.image.digest, label=None)
        self.questions[request] = item

    def receive(self, frame, journal: Journal, base: Stamp, stamp: Stamp, value: Tensor, source: str):
        view = frame.view
        view._real()
        if type(stamp) is not Stamp:
            raise ValueError("expected the publication stamp of a prediction")
        cut = journal.review(stamp)
        item = self.questions.get(cut.request)
        if (
            item is None or item["label"] is not None or cut.issued != "dispatch"
            or stamp.generation != item["issued"] or base.generation < item["eligible"]
            or item["owner"] != view.owner or item["issued"] > base.generation
            or view.versions().get(item["producer"]) != item["version"]
            or not view._live.issuperset(item["sources"])
        ):
            raise Conflict("foreign, premature, retired or already answered prediction")
        view.ports[item["address"]].schema.check(value, view._batch, view._device)
        view._new(source)
        packet = encode({
            "kind": "ipom-response-v1", "question": item, "stamp": stamp.digest,
            "received": base.generation + 1, "source": source, "target": value,
        })
        view.cite(source)
        frame.proofs[source] = packet
        self.causes[source] = list(item["sources"])
        self.questions[cut.request] = dict(item, label=source)
        return cut.request

    def revoke(self, frame, source: str) -> tuple[tuple[str, ...], list[str], list[str]]:
        view = frame.view
        view._real()
        if source not in view._live:
            raise KeyError(source)
        expired = {source}
        while True:
            lost = {key for key, parents in self.causes.items() if not expired.isdisjoint(parents)}
            if lost <= expired:
                break
            expired.update(lost)
        removed = set()
        for key in sorted(expired):
            removed.update(view.revoke(key))
            frame.proofs.pop(key, None)
            self.causes.pop(key, None)
        cancelled = []
        for k, q in list(self.questions.items()):
            if q["label"] in expired or not expired.isdisjoint(q["sources"]):
                cancelled.append(k)
                del self.questions[k]
        for k in list(self.personal):
            if k not in view.versions():
                self.suspended.add(k)
                del self.personal[k]
        return tuple(sorted(removed)), sorted(expired), sorted(cancelled)

    def _ordered(self, region: str) -> list[dict]:
        return sorted(
            [q for q in self.questions.values() if q["producer"] == region],
            key=lambda q: q["issued"],
        )

    def update(
        self, frame, region: str, learner: Learner, *, allow_retention: bool = False, drivers=(),
    ) -> dict:
        selected = self._ordered(region)
        if not selected or any(q["label"] is None for q in selected):
            raise Conflict("no complete set of outcomes for this region")
        examples = []
        for q in selected:
            source = q["label"]
            packet = decode(frame.proofs[source])
            examples.append(Example(
                q["request"], q["issued"], q["eligible"], packet["received"], source,
                q["role"], MappingProxyType(packet["question"]["inputs"]),
                packet["question"]["prediction"], packet["target"],
            ))
        version = frame.view.versions()[region]
        entry = self.personal.get(region)
        context = frame.image._teaching_context(region, version, entry, drivers)
        proposed = learner.update(context, tuple(examples))
        if type(proposed) is Retain:
            if not allow_retention:
                raise Conflict("retention has not been authorized")
            _identifier(proposed.reason)
            for q in selected:
                del self.questions[q["request"]]
            return {
                "region": region, "prior": version, "rule": learner.name, "algorithm": learner.digest,
                "requests": [q["request"] for q in selected],
                "observations": [q["label"] for q in selected],
                "retain": proposed.reason,
            }
        if type(proposed) is not Personal:
            raise ValueError("learner must return a data-only Personal value")
        payload = proposed.to_bytes()
        if entry is not None and entry["state"] == payload:
            raise ValueError("no personal state changed")
        prior = [] if entry is None else entry["support"]
        labels = [q["label"] for q in selected]
        requests = [q["request"] for q in selected]
        for request in requests:
            del self.questions[request]
        self.personal[region] = {
            "state": payload, "version": version, "rule": learner.name, "code": learner.digest,
            "support": sorted(prior + labels), "requests": requests,
        }
        return {
            "region": region, "prior": version, "rule": learner.name, "algorithm": learner.digest,
            "requests": requests, "observations": labels, "state": _digest(payload), "bytes": len(payload),
        }

    def validate(self, frame, *, prepared=None) -> None:
        s = frame.view
        versions = s.versions()
        _check(not self.suspended.intersection(versions))
        _check(all(k in frame.image.manifest.components for k in self.suspended))
        used = set()
        producers = {}
        for source, causes in self.causes.items():
            _check(source in frame.proofs and s._live.issuperset(causes) and source not in causes)
            origin, owner, parents, author = _response(frame.proofs[source], prepared)
            _check(origin == source and owner == s.owner)
            _check(type(causes) is list and parents == tuple(causes))
            producers[source] = author
        for name, item in self.personal.items():
            _check(name in versions and item["support"] and not used.intersection(item["support"]))
            _check(set(item["support"]) <= self.causes.keys())
            _check(all(producers[k] == name for k in item["support"]))
            Personal.restore(item["state"])
            used.update(item["support"])
        for request, claim in self.questions.items():
            _identifier(request)
            _check(claim["owner"] == s.owner and claim["request"] == request)
            _check(versions.get(claim["producer"]) == claim["version"])
            _check(s._live.issuperset(claim["sources"]) and claim["issued"] <= claim["eligible"])
            spec = s._regions[claim["producer"]].spec
            _check(spec.carry is None and claim["inputs"].keys() == spec.reads.keys())
            _check(spec.writes[claim["role"]] == s.ports[claim["address"]].schema)
            spec.writes[claim["role"]].check(claim["prediction"], s._batch, s._device)
            for role, x in claim["inputs"].items():
                port = s.ports[claim["bindings"][role]]
                _check(port.observed and claim["producer"] in port.readers and port.schema == spec.reads[role])
                port.schema.check(x, s._batch, s._device)
            label = claim["label"]
            if label is not None:
                _check(label in self.causes and label not in used)
                _check(encode(decode(frame.proofs[label])["question"]) == encode(dict(claim, label=None)))
                used.add(label)
