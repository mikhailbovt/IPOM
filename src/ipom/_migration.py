"""Compute local and release-wide consequences without running regional code."""

from dataclasses import dataclass

from ._continuation import Frame
from .journal import Conflict, Stamp
from .ports import _names


@dataclass(frozen=True)
class Transition:
    previous: str | None
    current: str
    changed: tuple[str, ...]
    removed: tuple[str, ...]
    reset: tuple[str, ...]
    retained: tuple[str, ...]

    def _record(self) -> dict:
        return {
            "previous": self.previous, "image": self.current, "affected": list(self.changed),
            "removed": list(self.removed), "reset": list(self.reset), "kept": list(self.retained),
        }


def _transition(old: Frame | None, new: Frame) -> Transition:
    s = new.view
    if old is None:
        return Transition(None, new.image.digest, tuple(new.image.manifest.components), (), (), ())
    current = old.view
    affected = set(old.image.manifest.affected(new.image.manifest))
    for name, cell in current._visible.items():
        if cell.lineage.origin != "observed":
            continue
        old_port = current.ports[name]
        replacement = s.ports.get(name)
        if (
            replacement is None or not replacement.observed
            or old_port.entity != replacement.entity or old_port.schema != replacement.schema
        ):
            raise Conflict("an observation needs an explicit migration or withdrawal")
    s._live.update(current._live)
    s._retired.update(current._retired)
    s._revision = current.revision + 1
    s._visible.update(current._visible)
    s._private.update(current._private)
    original = current.versions()
    permitted = s.versions()
    affected.update(k for k in original.keys() | permitted.keys() if original.get(k) != permitted.get(k))
    if any(q["producer"] in affected for q in new.practice.questions.values()):
        raise Conflict("resolve pending predictions before changing their producer")
    retired = set(original.items()) - set(permitted.items())
    removed = s._remove(mechanisms=retired)
    reset = tuple(sorted(current._private.keys() - s._private.keys()))
    unchanged = sorted(k for k, version in permitted.items() if original.get(k) == version)
    for key in unchanged:
        new.clocks[key] = old.clocks[key]
    return Transition(
        old.image.digest, new.image.digest, tuple(sorted(affected)), removed, reset, tuple(unchanged)
    )


@dataclass(frozen=True)
class ResetPlan:
    """The exact scope of one return to base behavior at a pinned head.

    Discard lists personal profiles, including suspended ones. The transition
    separately lists every changed live handler, removed W address and lost H.
    History and previously issued responses remain in the journal.
    """

    owner: str
    base: Stamp
    image: str
    requested: tuple[str, ...]
    discard: tuple[str, ...]
    change: Transition


def prepare_reset(
    old: Frame, base: Stamp, regions: tuple[str, ...]
) -> tuple[ResetPlan, Frame]:
    """Derive the scope afresh. Never accept the caller's list of consequences."""
    _names(regions)
    old.require_idle()
    spec = old.image.manifest
    practice = old.practice.copy()
    learned = practice.personal.keys() | practice.suspended
    if not regions or not learned.issuperset(regions):
        raise Conflict("select one or more learned or suspended regions")
    targets = set(regions)
    discard = sorted(
        key for key in learned if key in targets or not targets.isdisjoint(spec.dependencies(key))
    )
    for key in discard:
        practice.personal.pop(key, None)
        practice.suspended.discard(key)
    view = old.image._assemble(
        old.view.owner, None, old.view._batch, frozenset(old.view._retired),
        personal=practice.personal, suspended=frozenset(practice.suspended),
    )
    if not view.versions().keys() >= set(discard):
        raise Conflict("base behavior unavailable under current rights or dependencies")
    new = Frame(old.image, view, old.proofs, dict.fromkeys(view.versions(), 0), {}, practice)
    change = _transition(old, new)
    plan = ResetPlan(
        old.view.owner, base, old.image.digest, tuple(sorted(targets)), tuple(discard), change
    )
    new.approval.update(
        **change._record(), base=base.digest, generation=base.generation,
        discard=discard, requested=list(plan.requested),
    )
    new.validate()
    return plan, new
