"""Mapped evaluation of an authorized round over a set of imagined siblings."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import torch
from torch import Tensor

from .core.scans import _mapped_checks
from .exchange import Pending, Receipt, Session
from .ports import Call, Change


def _outcomes(peers: tuple[Session, ...], call: Call) -> tuple[Change, ...]:
    """One hidden map dimension. A reduction over dimension zero stays inside a branch."""
    entry = peers[0]._regions[call.region]
    keys = tuple(call.writes)
    positions = {
        name: torch.stack([item._visible[where].value for item in peers])
        for name, where in call.reads.items()
    }
    states = [item._private.get(call.region) for item in peers]
    carry = None if states[0] is None else torch.stack([v.value for v in states if v is not None])

    def apply(inputs, prior):
        with _mapped_checks() as checks:
            outcome = entry.apply(MappingProxyType(inputs), prior)
            valid = torch.stack(checks).all() if checks else torch.ones(
                (), dtype=torch.bool, device=peers[0]._device
            )
        if not isinstance(outcome, Change) or not isinstance(outcome.writes, Mapping):
            raise ValueError("a handler must return a Change")
        if outcome.writes.keys() != call.writes.keys():
            raise ValueError("undeclared or missing output")
        if (entry.spec.carry is None) != (outcome.state is None):
            raise ValueError("carry contract violated")
        parts = tuple(outcome.writes[k] for k in keys)
        if outcome.state is not None:
            parts += (outcome.state,)
        if not all(type(v) is Tensor for v in parts):
            raise ValueError("expected tensor outputs")
        return parts, valid

    dims = (0, None if carry is None else 0)
    packed, valid = torch.vmap(apply, in_dims=dims, randomness="error")(positions, carry)
    if not bool(valid.all()):
        raise ValueError("non-finite input or result in a mapped scan")
    fields = [v.unbind(0) for v in packed]
    return tuple(
        Change(dict(zip(keys, row[:len(keys)], strict=True)), row[-1] if len(row) > len(keys) else None)
        for row in zip(*fields, strict=True)
    )


def run_alternatives(
    alternatives: Sequence[Session], *calls: Call, max_rows: int,
) -> tuple[Receipt, ...]:
    """Run one private, synchronous round with a hidden dimension for alternatives.

    The handlers must be pure and compatible with torch.vmap. The caller supplies
    a combined row budget and keeps ownership of all open branches. No automatic
    fallback, recording, external action or parent publication takes place.
    """
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("expected a positive combined row budget")
    peers = tuple(alternatives)
    if not peers or any(type(item) is not Session or item._parent is None for item in peers):
        raise ValueError("expected open alternatives")
    if len({item.branch for item in peers}) != len(peers):
        raise ValueError("alternative names must be unique")
    first = peers[0]
    parent, version = first._parent
    if len(peers) * first._batch > max_rows:
        raise ValueError("combined row budget exceeded")
    tokens = [item._token for item in peers]
    bound = []
    for item in peers:
        item._current()
        if item._parent != (parent, version) or item._regions is not first._regions:
            raise ValueError("alternatives must have the same parent and revision")
        bound.append(item._bind(calls, frozenset()))
    for call in calls:
        if len({call.region in peer._private for peer in peers}) != 1:
            raise ValueError("alternatives disagree on whether private state is present")

    writes = [{} for _ in peers]
    states = [{} for _ in peers]
    parent._working = True
    for item in peers:
        item._working = True
    try:
        for call in calls:
            results = _outcomes(peers, call)
            for row, (item, result) in enumerate(zip(peers, results, strict=True)):
                item._stage(call, result, writes[row], states[row], frozenset(), frozenset())
    finally:
        parent._working = False
        for item in peers:
            item._working = False

    # No callback runs after this point. Verify all proposals before the first write.
    names = tuple(call.region for call in calls)
    pending = []
    for i, item in enumerate(peers):
        item._current(tokens[i])
        active, reads = bound[i]
        pending.append(Pending(item, tokens[i], writes[i], states[i], names, active, reads))
    return tuple(proposal.commit() for proposal in pending)
