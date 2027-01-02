"""Re-estimation from current evidence after a separately published suspension."""

from dataclasses import dataclass

from ._continuation import _FRAME, Frame, _tag, restore
from ._migration import _transition
from .codec import decode
from .experience import Learner
from .induction import _RULE
from .journal import Conflict, Stamp
from .manifest import _reference
from .ports import _identifier
from .workspace import check_name


@dataclass(frozen=True)
class RebuildPlan:
    """All surviving grants for one profile immediately after withdrawal."""

    owner: str
    base: Stamp
    prior: Stamp
    image: str
    region: str
    origin: str
    producer: str
    requests: tuple[str, ...]
    observations: tuple[str, ...]
    lost: tuple[str, ...]


def _survivors(base, frame, prior, region):
    """Intersect the old grant edges with proofs on the current head."""
    log = base.read("control", _FRAME)["log"]
    key = "training_" + region
    links = prior.addresses
    if (
        not log or any(event["op"] != "revoke" for event in log)
        or key not in links or "enabled_" + region not in links
        or links["system"].version != base.versions["system"]
        or links[key].kind != "training" or links[key].schema != "ipom-private-v1"
    ):
        raise Conflict("expected an adjacent withdrawal of a deployed personal profile")
    withdrawn = {k for event in log for k in event["sources"]}
    if not withdrawn.issubset(frame.view._retired):
        raise Conflict("withdrawal metadata mismatch")
    removed = {"proof_" + _tag(k): k for k in withdrawn}
    active = {"proof_" + _tag(k): k for k in frame.practice.causes}
    found, lost = [], []
    for address, version in links[key].parents.items():
        if address == "part_" + region:
            if base.versions.get(address) != version:
                raise Conflict("the original component changed")
        elif address in removed and address not in base.records:
            lost.append(removed[address])
        elif address in active and base.versions.get(address) == version:
            source = active[address]
            proof = decode(frame.proofs[source])
            q = proof["question"]
            if (
                q["producer"] != region or q["image"] != frame.image.digest
                or q["owner"] != frame.view.owner or q["label"] is not None
                or q["issued"] >= proof["received"] or proof["received"] > prior.stamp.generation
            ):
                raise Conflict("the response no longer matches the issuing application")
            found.append(dict(q, label=source))
        else:
            raise Conflict("unaccounted historical grant")
    if not found or not lost:
        raise Conflict("rebuilding requires both surviving and withdrawn outcomes")
    return sorted(found, key=lambda q: q["issued"]), tuple(sorted(lost))


def _assemble(old, practice):
    view = old.image._assemble(
        old.view.owner, None, old.view._batch, frozenset(old.view._retired),
        personal=practice.personal, suspended=frozenset(practice.suspended),
    )
    view._live.update(old.view._live)
    view._retired.update(old.view._retired)
    return Frame(old.image, view, old.proofs, dict.fromkeys(view.versions(), 0), {}, practice)


def prepare(book, expected, image, region, prior):
    _reference(image)
    check_name(region)
    if (
        type(expected) is not Stamp or type(prior) is not Stamp
        or prior.generation + 1 != expected.generation
    ):
        raise Conflict("supply the active stamp and the one immediately before it")
    base = book._at(expected)
    old = restore(base, book._journal.owner, book._application, image, book._memory)
    old.require_idle()
    practice = old.practice.copy()
    if region not in practice.suspended or region in practice.personal:
        raise Conflict("the region must be suspended")
    historical = book.review(prior)
    usable, lost = _survivors(base, old, historical, region)
    spec = old.image.manifest
    affected = {name for name in spec.components if region in spec.dependencies(name)}
    if affected.intersection(practice.personal) or any(
        q["producer"] in affected or q["producer"] == region for q in practice.questions.values()
    ):
        raise Conflict("incompatible pending or dependent state")
    practice.suspended.remove(region)
    scratch = _assemble(old, practice)
    version = scratch.view.versions().get(region)
    if version is None or any(q["version"] != version for q in usable):
        raise Conflict("surviving responses require a different producer")
    # Private, throwaway training claims. No pending requests are reopened in storage.
    for q in usable:
        request = q["request"]
        if request in practice.questions:
            raise Conflict("repeated request in surviving evidence")
        practice.questions[request] = q
    practice.validate(scratch)
    plan = RebuildPlan(
        old.view.owner, expected, prior, image, region,
        historical.addresses["training_" + region].version, version,
        tuple(q["request"] for q in usable), tuple(q["label"] for q in usable), lost,
    )
    return plan, base, old, scratch


def refit(book, plan, learner, reason, drivers=()):
    _identifier(reason)
    if type(plan) is not RebuildPlan or plan.owner != book._journal.owner:
        raise Conflict("expected a local recovery plan")
    if type(learner) is not Learner or learner.name == _RULE:
        raise ValueError("supply a reviewed personal learner")
    actual, base, old, scratch = prepare(
        book, plan.base, plan.image, plan.region, plan.prior
    )
    if actual != plan:
        raise Conflict("recovery scope differs from the current grant")
    receipt = scratch.practice.update(scratch, plan.region, learner, drivers=drivers)
    new = _assemble(old, scratch.practice)
    change = _transition(old, new)
    receipt["rebuild"] = {
        "generation": plan.prior.generation, "digest": plan.prior.digest,
        "origin": plan.origin, "lost": list(plan.lost), "reason": reason,
    }
    new.approval.update(
        **change._record(), base=plan.base.digest, generation=plan.base.generation,
        learning=dict(receipt, result=new.view.versions()[plan.region]),
    )
    new.validate()
    return base, new, change
