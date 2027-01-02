"""Validated release changes and transactional continuation of one personal life."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from torch import Tensor

from ._continuation import Frame, difference, restore
from ._migration import ResetPlan, Transition, _transition, prepare_reset
from ._prepared import Prepared
from ._renew import RebuildPlan, prepare, refit
from .codec import encode
from .delta import DeltaJournal, RowDeltaJournal, copy_journal
from .exchange import Receipt, Session
from .execution import Execution
from .experience import Learner, LearningDecision, Retain, _Practice
from .image import Provider, SystemImage
from .induction import _RULE, ProgramStudy, _selection
from .interval import IntervalJournal
from .journal import Acknowledgement, Conflict, Inspection, Journal, Snapshot, Stamp
from .manifest import _digest, _reference
from .ports import Call, Lineage, _identifier, _names
from .program import Selection
from .shared import SharedJournal, TraceJournal


class Window:
    """A read/compute view. Returned data are previews without external authority."""

    def __init__(self, frame: Frame):
        self._frame = frame
        self._view = frame.view
        self._events: list[dict] = []
        self._start = frame.view.revision

    @property
    def revision(self) -> int:
        self._view._current()
        return self._view.revision

    def clocks(self) -> dict[str, int]:
        self._view._current()
        return self._frame.clocks.copy()

    def versions(self) -> dict[str, str]:
        return self._view.versions()

    def addresses(self) -> tuple[str, ...]:
        return self._view.addresses()

    def read(self, address: str) -> Tensor:
        return self._view.read(address)

    def explain(self, address: str) -> Lineage:
        return self._view.explain(address)

    def imagine(self, name: str, **changes: Tensor) -> Session:
        return self._view.imagine(name, **changes)

    def observe(self, address: str, value: Tensor, *, source: str) -> tuple[str, ...]:
        """Correct this fact. Descendants of its former value are no longer valid."""
        self._frame.require_idle()
        stale = self._view.observe(address, value, source=source)
        self._events.append({
            "op": "observe", "address": address, "source": source, "value": self.read(address),
            "at": self.revision, "removed": list(stale),
        })
        return stale

    def revoke(self, source: str) -> tuple[str, ...]:
        """Withdraw evidence and disable its dependent regions, including on reopening."""
        self._frame.require_idle()
        stale, expired, cancelled = self._frame.practice.revoke(self._frame, source)
        self._frame.clocks = {n: self._frame.clocks[n] for n in self.versions()}
        self._events.append({
            "op": "revoke", "source": source, "at": self.revision, "removed": list(stale),
            "sources": expired, "cancelled": cancelled,
        })
        return stale

    def run(self, *calls: Call) -> Receipt:
        """Execute a synchronous round locally. Committing the draft is a separate step."""
        self._frame.require_idle()
        for c in calls:
            if isinstance(c, Call) and self._frame.practice.personal.get(c.region, {}).get("rule") == _RULE:
                raise Conflict("execute the learned program explicitly")
        result = self._view.run(*calls)
        for name in result.requested:
            self._frame.clocks[name] += 1
        self._events.append({
            "op": "round", "at": result.revision, "versions": dict(result.active),
            "calls": [
                {
                    "name": c.region, "read": dict(c.reads), "write": dict(c.writes),
                    **({"resume_from": list(c.resume_from)} if c.resume_from is not None else {}),
                }
                for c in calls
            ],
            "reads": dict(result.reads), "writes": list(result.writes),
            "removed": list(result.invalidated),
        })
        return result

    @property
    def execution(self) -> Execution | None:
        self._view._current()
        return self._frame.execution

    def program(self, region: str) -> Selection:
        """Examine the approved order, support and fitting losses."""
        return _selection(self._frame, region)

    def begin_program(
        self, region: str, initial: str, actions: Sequence[str], outputs: Sequence[str],
    ) -> Execution:
        """Lock the current inputs and check the entire binding before a single step."""
        self._frame.require_idle()
        intent = Execution(region, initial, tuple(actions), tuple(outputs), self.revision + 1)
        intent._bind(self._frame, opening=True)
        self._frame.execution = intent
        self._view._advance()
        self._events.append({"op": "begin", "at": self.revision, **intent._data()})
        return intent

    def imagine_program(
        self, branch: str, region: str, initial: str, actions: Sequence[str],
        outputs: Sequence[str], **changes: Tensor,
    ) -> Session:
        """Execute a complete, authorized alternative. The caller must cancel it after use."""
        self._frame.require_idle()
        plan = self.program(region).program
        candidate = self.imagine(branch, **changes)
        try:
            intent = Execution(region, initial, tuple(actions), tuple(outputs), candidate.revision + 1)
            cursor = plan.start(candidate, initial, intent.actions, intent.outputs)
            if not set(intent.outputs).isdisjoint(candidate.addresses()):
                raise Conflict("program destinations must be free")
            owner = candidate._regions[region]
            for call in cursor._calls:
                candidate._prepare((call,), owner.closure, owner.evidence).commit()
            return candidate
        except BaseException:
            candidate.cancel()
            raise

    def advance_program(self) -> Receipt:
        """Finish exactly one regional step or leave the prefix at its prior position."""
        intent = self.execution
        if intent is None:
            raise Conflict("no active program")
        call, result = intent._advance(self._frame)
        self._events.append({
            "op": "step", "at": result.revision, "owner": intent.owner,
            "position": intent.completed, "final": self.execution is None,
            "region": call.region, "read": dict(call.reads), "write": dict(call.writes),
            "versions": dict(result.active), "reads": dict(result.reads),
        })
        return result

    def interrupt_program(self, reason: str) -> tuple[str, ...]:
        """Retire the partial computation before handling a changed goal or fact."""
        _identifier(reason)
        intent = self.execution
        if intent is None:
            raise Conflict("no active program")
        stale = intent._interrupt(self._frame)
        self._events.append({
            "op": "interrupt", "at": self.revision, "owner": intent.owner,
            "completed": intent.completed, "reason": reason, "removed": list(stale),
        })
        return stale

    def _close(self) -> None:
        self._view._closed = True


class _Commit:
    """An immutable intent once first submitted. Retrying it cannot reissue bytes."""

    def __init__(self, journal: Journal, base: Snapshot):
        self._journal = journal
        self._base = base
        self._sealed: tuple | None = None

    @property
    def base(self) -> Stamp:
        return self._base.stamp

    def _submit(self, request: str, release: str | None) -> Acknowledgement:
        key, address, writes, drop = self._sealed
        if (key, address) != (request, release):
            raise Conflict("the submitted request is immutable")
        return self._journal.publish(
            self.base, request, writes, drop=drop,
            release="dispatch" if address is not None else None,
        )

    def _seal(self, frame, request, log, release):
        _identifier(request)
        records = frame.records(self._base, log, release, prepared=self._journal._prepared)
        writes, drop = difference(self._base, records)
        self._sealed = (request, release, writes, drop)
        frame.view._closed = True


class Draft(Window, _Commit):
    """A private execution based on a single verified journal snapshot."""

    def __init__(self, journal: Journal, base: Snapshot, frame: Frame):
        Window.__init__(self, frame)
        _Commit.__init__(self, journal, base)
        self._delay: int | None = None

    def pending(self) -> dict[str, bool]:
        """Requests awaiting resolution, with True for a received outcome."""
        self._view._current()
        return {k: v["label"] is not None for k, v in self._frame.practice.questions.items()}

    def dismiss(self, request: str) -> None:
        """Explicitly close an unused training opportunity without applying its outcome."""
        self._frame.require_idle()
        del self._frame.practice.questions[request]
        self._view._advance()
        self._events.append({"op": "dismiss", "request": request, "at": self.revision})

    def feedback(self, prediction: Stamp, target: Tensor, *, source: str) -> str:
        """Record one externally verified outcome for an eligible issue of this life."""
        self._frame.require_idle()
        key = self._frame.practice.receive(
            self._frame, self._journal, self.base, prediction, target, source
        )
        self._events.append({
            "op": "feedback", "at": self.revision, "question": key, "source": source,
            "stamp": prediction.digest, "issued": prediction.generation,
        })
        return key

    def cancel(self) -> None:
        self._view._current()
        self._close()

    def commit(
        self, request: str, *, release: str | None = None, feedback_delay: int | None = None
    ) -> Acknowledgement:
        """Optionally solicit a label after a specified number of subsequent publications."""
        if feedback_delay is not None and (type(feedback_delay) is not int or feedback_delay < 0):
            raise ValueError("invalid feedback delay")
        if self._sealed is None:
            self._view._real()
            if not self._events:
                raise ValueError("nothing to commit")
            if release is not None:
                self._frame.require_idle()
                if release not in self.addresses() or self.explain(release).revision <= self._start:
                    raise Conflict("expected an inference produced by this draft")
            if feedback_delay is not None:
                self._frame.practice.ask(
                    self._frame, self._events, request, release, self.base.generation + 1, feedback_delay
                )
            try:
                self._seal(self._frame, request, self._events, release)
            except BaseException:
                if feedback_delay is not None:
                    del self._frame.practice.questions[request]
                raise
            self._delay = feedback_delay
        if feedback_delay != self._delay:
            raise Conflict("the training intent is immutable")
        return self._submit(request, release)


class Candidate(_Commit):
    """A private migration. An exact regression suite must pass before publication."""

    def __init__(
        self, journal: Journal, base: Snapshot, frame: Frame,
        drivers: tuple[Provider, ...], change: Transition,
    ):
        super().__init__(journal, base)
        self._frame = frame
        self._drivers = drivers
        self._change = change
        self._valid = False
        self._testing = False

    @property
    def change(self) -> Transition:
        return self._change

    @property
    def retention(self) -> Retain | None:
        """Return the proposed reason for keeping the current version, if any."""
        info = self._frame.approval.get("learning", {})
        return Retain(info["retain"]) if "retain" in info else None

    def check(
        self, suite: bytes, test: Callable[[Window], Mapping[str, bool]]
    ) -> dict[str, bool]:
        """Exercise a throwaway copy. Require actual calls and every named check to pass."""
        if self._sealed is not None or self._testing:
            raise Conflict("candidate is busy or sealed")
        self._valid = False
        if type(suite) is not bytes or not suite or not callable(test):
            raise ValueError("supply reviewed suite material and its trusted validator")
        self._testing = True
        probe = None
        try:
            records = self._frame.records(self._base, [], None)
            target = self._frame.image.manifest
            shadow = restore(
                Snapshot(self.base, records, {}), self._journal.owner, target.name,
                target.digest, target.policy.memory, self._drivers,
            )
            probe = Window(shadow)
            result = test(probe)
            if not isinstance(result, Mapping) or not result:
                raise ValueError("empty assessment")
            checks = dict(result)
            for key, passed in checks.items():
                _identifier(key)
                if type(passed) is not bool:
                    raise ValueError("expected boolean results")
            exercised = {
                call["name"] for event in probe._events if event["op"] == "round"
                for call in event["calls"]
            }
            probe._frame.require_idle()
            exercised.update(item["region"] for item in probe._events if item["op"] == "step")
            exercised.update(
                item["owner"] for item in probe._events if item["op"] == "step" and item["final"]
            )
            exercised.update(item["region"] for item in probe._events if item["op"] == "choice")
            affected = self._frame.view.versions().keys() & set(self.change.changed)
            if self.retention is not None:
                affected.add(self._frame.approval["learning"]["region"])
            if not exercised or not affected.issubset(exercised):
                raise ValueError("exercise all changed handlers in the review")
            self._frame.approval.update(
                suite=_digest(suite), checks=checks.copy(), trial=_digest(encode(probe._events)),
                exercised=sorted(exercised),
            )
            self._valid = all(checks.values())
            return checks
        finally:
            self._testing = False
            if probe is not None:
                probe._close()

    def publish(self, request: str) -> Acknowledgement:
        if self._testing or not self._valid:
            raise Conflict("candidate has no successful assessment")
        if self._sealed is None:
            self._seal(self._frame, request, [{"op": "activate", **self.change._record()}], None)
        return self._submit(request, None)


def _storage(memory: str, target: type[Journal] | None) -> type[Journal]:
    if memory == "journal-v1" and (target is None or target is Journal):
        return Journal
    if memory == "delta-v1":
        if target is None or target is DeltaJournal:
            return DeltaJournal
        if target is RowDeltaJournal:
            return RowDeltaJournal
        if target is IntervalJournal:
            return IntervalJournal
        if target is SharedJournal:
            return SharedJournal
        if target is TraceJournal:
            return TraceJournal
    raise ValueError("unsupported journal policy or incompatible physical format")


class Life:
    """One private journal. Keep the accepted Stamp and image digest outside the database."""

    def __init__(
        self, path: Path | str, *, owner: str, application: str,
        memory: str = "delta-v1", create: bool = False, prepared: bool = False,
        storage: type[Journal] | None = None,
    ):
        if type(prepared) is not bool:
            raise ValueError("expected a boolean")
        _identifier(application)
        self._application = application
        self._memory = memory
        self._journal = _storage(memory, storage)(
            path, owner=owner, contract="ipom-life-v1-" + _digest(encode(application)), create=create
        )
        if prepared:
            self._journal._prepared = Prepared()

    @property
    def storage(self) -> type[Journal]:
        """The selected physical store within the deployment's memory policy."""
        return type(self._journal)

    def copy_storage(self, destination: Path | str, *, expected: Stamp, target: type[Journal]) -> Stamp:
        """Copy the entire private history for a trusted owner. Keep one writer."""
        if target is None:
            raise ValueError("an explicit destination layout is required")
        return copy_journal(
            self._journal, Path(destination), expected=expected, target=_storage(self._memory, target)
        )

    def preparation(self) -> dict[str, int]:
        """A detached cost report, empty when disabled or closed."""
        p = self._journal._prepared
        return p.report() if p else {}

    def __enter__(self) -> "Life":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self._journal.close()

    def head(self) -> Stamp:
        """Return the local head. Authenticating freshness is the host's responsibility."""
        return self._journal.snapshot().stamp

    def verify(self) -> Stamp:
        return self._journal.verify()

    def review(self, stamp: Stamp) -> Inspection:
        return self._journal.review(stamp)

    def learning_decision(self, expected: Stamp, *, image: str) -> LearningDecision | None:
        """Describe this head's last activation if it was a learning decision."""
        _reference(image)
        frame = restore(
            self._at(expected), self._journal.owner, self._application, image, self._memory
        )
        data = frame.approval.get("learning")
        if data is None:
            return None
        r = data.get("rebuild")
        return LearningDecision(
            data["region"], data["rule"], data["algorithm"], data["prior"], data["result"],
            tuple(data["requests"]), tuple(data["observations"]),
            Retain(data["retain"]) if "retain" in data else None,
            Stamp(r["generation"], r["digest"]) if r else None,
            tuple(r["lost"]) if r else (), r["reason"] if r else None,
        )

    def lookup(self, request: str) -> Acknowledgement | None:
        return self._journal.lookup(request)

    def _at(self, expected: Stamp) -> Snapshot:
        if type(expected) is not Stamp:
            raise ValueError("expected an explicit base stamp")
        return self._journal.snapshot(expected=expected)

    def stage(
        self,
        expected: Stamp,
        image: SystemImage,
        drivers: Sequence[Provider],
        *,
        replaces: str | None = None,
        batch: int | None = None,
        evidence: Mapping[str, bytes] | None = None,
        discard: tuple[str, ...] = (),
    ) -> Candidate:
        """Register and check compatibility. Existing observations must survive intact."""
        if type(image) is not SystemImage or image.manifest.name != self._application:
            raise Conflict("wrong application")
        if image.manifest.policy.memory != self._memory:
            raise Conflict("incompatible memory backend")
        base = self._at(expected)
        owner = self._journal.owner
        old = None
        if base.records:
            if replaces is None or image.digest == replaces:
                raise Conflict("expected a distinct release and the active image digest")
            old = restore(base, owner, self._application, replaces, self._memory)
            old.require_idle()
            if batch is None:
                batch = old.view._batch
            elif batch != old.view._batch:
                raise Conflict("batch migration required")
        elif replaces is not None:
            raise Conflict("nothing to replace")
        if batch is None:
            batch = 1
        registry = tuple(drivers)
        required = {
            key for part in image.manifest.components.values() if part.region
            for key in part.region.support
        }
        _names(discard)
        practice = old.practice.copy() if old else _Practice()
        if not set(discard) <= (practice.personal.keys() | practice.suspended):
            raise Conflict("unknown personal scope")
        if old:
            modified = set(old.image.manifest.affected(image.manifest))
            if not practice.suspended <= set(discard):
                raise Conflict("explicitly review suspended profiles")
            for name in practice.personal:
                if name in discard:
                    continue
                if name in modified or not set(discard).isdisjoint(image.manifest.dependencies(name)):
                    raise Conflict("unverified migration of a personal update")
        for name in discard:
            practice.personal.pop(name, None)
            practice.suspended.discard(name)
        if not required.isdisjoint(practice.causes):
            raise Conflict("personal outcomes cannot be reclassified as static evidence")
        if old and not required.isdisjoint(old.view._retired):
            raise Conflict("a package depends on revoked evidence")
        proofs = old.proofs.copy() if old else {}
        missing = required - proofs.keys()
        additional = {} if evidence is None else dict(evidence)
        if (
            missing != additional.keys()
            or any(type(b) is not bytes or not b for b in additional.values())
            or (old and not missing.isdisjoint(old.view._live))
        ):
            raise ValueError("supply the new, distinct supporting evidence exactly once")
        proofs.update(additional)
        view = image._assemble(owner, None, batch, frozenset(), personal=practice.personal)
        new = Frame(image, view, proofs, dict.fromkeys(view.versions(), 0), {}, practice)
        change = _transition(old, new)
        new.approval.update(
            **change._record(), base=expected.digest, generation=expected.generation,
            discard=sorted(discard),
        )
        new.validate()
        return Candidate(self._journal, base, new, registry, change)

    def edit(
        self, expected: Stamp, *, image: str, drivers: Sequence[Provider]
    ) -> Draft:
        """Restore authorized handlers and private state against an exact head."""
        _reference(image)
        if drivers is None:
            raise ValueError("explicit driver registry required")
        base = self._at(expected)
        frame = restore(
            base, self._journal.owner, self._application, image, self._memory, tuple(drivers),
            self._journal._prepared,
        )
        return Draft(self._journal, base, frame)

    def _reset_at(self, expected, image, regions):
        _reference(image)
        base = self._at(expected)
        old = restore(base, self._journal.owner, self._application, image, self._memory)
        plan, frame = prepare_reset(old, expected, regions)
        return base, plan, frame

    def plan_reset(
        self, expected: Stamp, *, image: str, regions: tuple[str, ...]
    ) -> ResetPlan:
        """Inspect the effects of retiring selected skills and their dependents."""
        return self._reset_at(expected, image, regions)[1]

    def reset(
        self, plan: ResetPlan, *, drivers: Sequence[Provider], reason: str
    ) -> Candidate:
        """Review the same image without these profiles. Check before publishing."""
        _identifier(reason)
        if type(plan) is not ResetPlan or plan.owner != self._journal.owner:
            raise Conflict("a local reset plan is required")
        base, actual, frame = self._reset_at(plan.base, plan.image, plan.requested)
        if actual != plan:
            raise Conflict("reset consequences differ from the reviewed scope")
        frame.approval["reason"] = reason
        return Candidate(self._journal, base, frame, tuple(drivers), actual.change)

    def plan_rebuild(
        self, expected: Stamp, *, image: str, region: str, prior: Stamp
    ) -> RebuildPlan:
        """Inspect still-valid responses immediately after a standalone withdrawal."""
        return prepare(self, expected, image, region, prior)[0]

    def rebuild(
        self, plan: RebuildPlan, *, drivers: Sequence[Provider], learner: Learner, reason: str
    ) -> Candidate:
        """Refit from the initial state using every surviving grant of this profile."""
        drivers = tuple(drivers)
        base, frame, change = refit(self, plan, learner, reason, drivers)
        return Candidate(self._journal, base, frame, tuple(drivers), change)

    def acquire(
        self, expected: Stamp, *, image: str, drivers: Sequence[Provider],
        region: str, learner: Learner | ProgramStudy, allow_retention: bool = False,
    ) -> Candidate:
        """Fit all authorized, unused outcomes of one region in original issue order."""
        _reference(image)
        study = type(learner) is ProgramStudy
        if type(allow_retention) is not bool or (study and allow_retention):
            raise ValueError("retention must be explicitly enabled for a local learning rule")
        if not study and (type(learner) is not Learner or learner.name == _RULE):
            raise ValueError("expected an authorized learner or a program study")
        base = self._at(expected)
        owner = self._journal.owner
        registry = tuple(drivers)
        old = restore(base, owner, self._application, image, self._memory, registry if study else None)
        old.require_idle()
        if region not in old.view.versions():
            raise Conflict("inactive learning region")
        practice = old.practice.copy()
        spec = old.image.manifest
        affected = {k for k in spec.components if region in spec.dependencies(k)}
        if not affected.isdisjoint(practice.personal):
            raise Conflict("migrate or discard dependent personal state first")
        if any(q["producer"] in affected for q in practice.questions.values()):
            raise Conflict("pending prediction in a dependent region")
        if study:
            learner = learner._learner(old, region)
        receipt = practice.update(old, region, learner, allow_retention=allow_retention, drivers=registry)
        view = old.image._assemble(
            owner, None, old.view._batch, frozenset(old.view._retired),
            personal=practice.personal, suspended=frozenset(practice.suspended),
        )
        new = Frame(old.image, view, old.proofs, dict.fromkeys(view.versions(), 0), {}, practice)
        change = _transition(old, new)
        if "retain" in receipt and (change.changed or change.removed or change.reset):
            raise Conflict("retention cannot alter mechanisms or invalidate state")
        new.approval.update(
            **change._record(), base=expected.digest, generation=expected.generation,
            learning=dict(receipt, result=view.versions()[region]),
        )
        new.validate()
        return Candidate(self._journal, base, new, registry, change)
