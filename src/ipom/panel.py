"""Scoped, auditable corrections to a finite model of several sensing channels."""

from collections.abc import Sequence
from hashlib import sha256
from math import isfinite
from typing import NamedTuple

import torch
from torch import Tensor

from .belief import SensorModel, _distribution, _indices, _matrix
from .codec import decode, encode

_Groups = tuple[tuple[int, ...], ...]


def _scope(groups: _Groups, width: int, allowed: frozenset[int]) -> None:
    if (
        type(allowed) is not frozenset
        or any(type(k) is not int or k < 0 or k >= width for k in allowed)
        or type(groups) is not tuple
        or any(type(g) is not tuple or not 1 <= len(g) <= 2 for g in groups)
    ):
        raise ValueError("expected disjoint singleton or pair scopes")
    positions = [k for g in groups for k in g]
    if any(type(k) is not int or k not in allowed for k in positions):
        raise ValueError("channel outside the permitted update scope")
    if (
        len(set(positions)) != len(positions) or tuple(sorted(groups)) != groups
        or any(tuple(sorted(g)) != g for g in groups)
    ):
        raise ValueError("overlap or noncanonical group order")


def _readings(x: Tensor, channels: int, size: int) -> None:
    if type(x) is not Tensor or x.ndim != 2 or x.shape[1] != channels or x.layout != torch.strided:
        raise ValueError("expected observations in the panel's channel order")
    _indices(x.flatten(), size)


def _code(x: Tensor, group: tuple[int, ...], symbols: int) -> Tensor:
    return x[:, group[0]] if len(group) == 1 else x[:, group[0]] * symbols + x[:, group[1]]


class SensorPanel:
    """A fixed base with optional local replacements learned from labeled observations.

    Each updated group is a singleton or a joint pair. Different groups remain
    conditionally independent. The caller validates origins and prevents duplicate
    reports from masquerading as additional channels before invoking this layer.
    """

    def __init__(self, base: SensorModel):
        if type(base) is not SensorModel:
            raise ValueError("missing base law")
        self._base = base.table
        self._pin = sha256(base.to_bytes()).hexdigest()
        self._changes: dict[tuple[int, ...], Tensor] = {}
        self._count = 0
        self._strength = 0.0

    @property
    def groups(self) -> _Groups:
        return tuple(self._changes)

    @property
    def observations(self) -> int:
        return self._count

    @property
    def degrees(self) -> int:
        """Number of free probability coordinates in the replacement tables."""
        return sum(x.numel() - len(x) for x in self._changes.values())

    @classmethod
    def fit(
        cls, base: SensorModel, labels: Tensor, readings: Tensor, *,
        groups: _Groups, allowed: frozenset[int], strength: float,
    ) -> "SensorPanel":
        """Fit only the named groups, shrinking towards the original independent model."""
        result = cls(base)
        table = result._base
        channels, states, symbols = table.shape
        _scope(groups, channels, allowed)
        _readings(readings, channels, symbols)
        _indices(labels, states)
        if (
            not groups or len(labels) != len(readings) or type(strength) is not float
            or not isfinite(strength) or strength <= 0
            or sum(states * symbols ** len(g) for g in groups) > 2**24
        ):
            raise ValueError("invalid or oversized local calibration")
        for group in groups:
            width = symbols ** len(group)
            basis = table[group[0]]
            if len(group) == 2:
                basis = (basis[:, :, None] * table[group[1]][:, None, :]).flatten(1)
            code = _code(readings, group, symbols)
            hits = torch.bincount(labels * width + code, minlength=states * width).view(states, width)
            rows = (hits + strength * basis) / (hits.sum(1, keepdim=True).double() + strength)
            _distribution(rows, 2)
            result._changes[group] = rows
        result._strength = strength
        result._count = len(labels)
        return result

    def log_likelihood(self, readings: Tensor, *, present: Tensor | None = None) -> Tensor:
        """Return [items, states] log P(available observations | state)."""
        channels, states, symbols = self._base.shape
        _readings(readings, channels, symbols)
        if present is not None and (
            type(present) is not Tensor or present.shape != readings.shape
            or present.device != readings.device or present.dtype != torch.bool or present.layout != torch.strided
        ):
            raise ValueError("expected one availability bit per channel and item")
        replaced = {slot for group in self._changes for slot in group}
        laws = dict(self._changes)
        laws.update({(i,): self._base[i] for i in range(channels) if i not in replaced})
        logp = self._base.new_zeros((len(readings), states))
        for group in sorted(laws):
            table = laws[group]
            probability = table.T[_code(readings, group, symbols)]
            if present is not None:
                left = present[:, group[0], None]
                if len(group) == 1:
                    probability = torch.where(left, probability, 1.)
                else:
                    right = present[:, group[1], None]
                    joint = table.view(states, symbols, symbols)
                    first = joint.sum(-1).T[readings[:, group[0]]]
                    second = joint.sum(1).T[readings[:, group[1]]]
                    probability = torch.where(left, torch.where(right, probability, first),
                                              torch.where(right, second, 1.))
            logp += probability.log()
        return logp

    def condition(self, prior: Tensor, readings: Tensor, *, present: Tensor | None = None) -> Tensor:
        """Apply one de-duplicated panel to a strictly positive original prior."""
        _distribution(prior, 2)
        likelihood = self.log_likelihood(readings, present=present)
        if likelihood.shape != prior.shape:
            raise ValueError("incompatible prior")
        result = (prior.log() + likelihood).softmax(-1)
        if present is not None:
            result = torch.where(present.any(-1, keepdim=True), result, prior)
        return result

    @staticmethod
    def choose(
        panels: Sequence["SensorPanel"], losses: Tensor, retention: Tensor,
        prices: Sequence[float], *, allowed: frozenset[int], evidence: Sequence[str],
        minimum: float, separation: float, max_harm: float,
    ) -> "UpdateChoice":
        """Resolve a close comparison only for an independently tested common edit.

        Supply the unchanged base in row zero and one owner-verified calibration
        digest per changed panel, in order. Already fitted tables must still be
        authorized. No new panel is synthesized. See the panel guide for the
        distinction between the gain of the selected edit and the leader gap.
        """
        if (
            type(panels) not in (tuple, list) or len(panels) < 2
            or any(type(p) is not SensorPanel for p in panels)
            or panels[0].groups or any(not p.groups for p in panels[1:])
            or type(evidence) not in (tuple, list) or len(evidence) != len(panels) - 1
            or any(type(pin) is not str or len(pin) != 64 or
                   any(c not in "0123456789abcdef" for c in pin) for pin in evidence)
        ):
            raise ValueError("expected one base, assessed edits and calibration digests")
        for p in panels:
            if p._pin != panels[0]._pin:
                raise ValueError("all proposals must use the same base law")
            _scope(p.groups, len(p._base), allowed)
        choice = choose_update(
            losses, retention, prices, minimum=minimum, separation=separation, max_harm=max_harm,
        )
        if len(panels) != len(losses):
            raise ValueError("one evaluation required per panel")
        if choice.reason != "ambiguous":
            return choice

        scores = losses.detach().mean(1) + losses.new_tensor(prices)
        live = [i for i in range(1, len(panels)) if i not in choice.blocked]
        best = min(float(scores[i]) for i in live)
        close = [i for i in live if float(scores[i]) == best or float(scores[i]) - best < separation]
        # No missing or conflicting support, regrouping or alternative
        # estimates for a shared channel are allowed within this set.
        shared = set(panels[close[0]].groups)
        lineage = set()
        assigned: dict[int, tuple[int, ...]] = {}
        tables: dict[tuple[int, ...], Tensor] = {}
        for i in close:
            p = panels[i]
            lineage.add((evidence[i - 1], p.observations, p._strength))
            shared.intersection_update(p.groups)
            for group, table in p._changes.items():
                for channel in group:
                    if assigned.setdefault(channel, group) != group:
                        return choice
                if not torch.equal(tables.setdefault(group, table), table):
                    return choice
        if len(lineage) != 1 or not shared:
            return choice
        matches = [i for i in close if set(panels[i].groups) == shared]
        if len(matches) != 1:
            return choice
        winner, = matches
        gain = float(scores[0]) - float(scores[winner])
        if not isfinite(gain) or gain <= 0 or gain < minimum:
            return choice
        return UpdateChoice(winner, "common", gain, choice.gap, choice.blocked)

    def to_bytes(self) -> bytes:
        """Encode only the local deltas as replacement tables plus a reference to the shared law."""
        return encode({
            "profile": "sensor-panel-v1", "base": self._pin, "count": self._count,
            "strength": self._strength, "updates": [[list(g), v] for g, v in self._changes.items()],
        })

    @classmethod
    def restore(
        cls, base: SensorModel, raw: bytes, *, expected: str, allowed: frozenset[int],
    ) -> "SensorPanel":
        """Reopen against a trusted local digest, original base and current permissions."""
        if type(raw) is not bytes or sha256(raw).hexdigest() != expected:
            raise ValueError("incorrect panel digest")
        item = decode(raw)
        restored = cls(base)
        channels, states, symbols = restored._base.shape
        if (
            type(item) is not dict or item.keys() != {"profile", "base", "count", "strength", "updates"}
            or type(item["profile"]) is not str or item["profile"] != "sensor-panel-v1"
            or type(item["base"]) is not str or item["base"] != restored._pin
            or type(item["updates"]) is not list or len(item["updates"]) > channels
            or type(item["count"]) is not int or type(item["strength"]) is not float
            or not isfinite(item["strength"]) or item["count"] < 0 or item["strength"] < 0
            or bool(item["updates"]) != bool(item["count"])
            or bool(item["updates"]) != bool(item["strength"])
            or any(type(u) is not list or len(u) != 2 or type(u[0]) is not list for u in item["updates"])
        ):
            raise ValueError("invalid panel record")
        groups = tuple(tuple(k) for k, _ in item["updates"])
        _scope(groups, channels, allowed)
        if sum(states * symbols ** len(g) for g in groups) > 2**24:
            raise ValueError("oversized panel")
        for k, table in item["updates"]:
            _distribution(table, 2)
            if table.shape != (states, symbols ** len(k)):
                raise ValueError("incompatible local table")
            restored._changes[tuple(k)] = table
        restored._count = item["count"]
        restored._strength = item["strength"]
        if restored.to_bytes() != raw:
            raise ValueError("noncanonical panel record")
        return restored


class UpdateChoice(NamedTuple):
    index: int
    reason: str
    gain: float
    gap: float | None
    blocked: tuple[int, ...]


def choose_update(
    losses: Tensor, retention: Tensor, prices: Sequence[float], *,
    minimum: float, separation: float, max_harm: float,
) -> UpdateChoice:
    """Select by held-out losses after vetoing any excessive old-task regression.

    Each row is a candidate. Row zero must be the existing behavior. Columns of
    retention represent protected tasks. Smaller is better on both tables.
    No state is published by this comparison.
    """
    _matrix(losses)
    _matrix(retention)
    if (
        len(losses) < 2 or len(retention) != len(losses)
        or type(prices) not in (list, tuple) or len(prices) != len(losses)
        or any(type(v) is not float or not isfinite(v) or v < 0
               for v in (*prices, minimum, separation, max_harm))
        or prices[0] != 0.
    ):
        raise ValueError("invalid scope comparison")
    scores = losses.detach().mean(1) + losses.new_tensor(prices)
    damage = retention.detach() - retention[0]
    if not bool(torch.isfinite(scores).all() and torch.isfinite(damage).all()):
        raise ValueError("non-finite risk comparison")
    blocked = tuple(torch.where(damage.amax(1) > max_harm)[0].tolist())
    order = sorted((float(scores[k]), k) for k in range(1, len(scores)) if k not in blocked)
    if not order:
        return UpdateChoice(0, "protected", 0., None, blocked)
    best, winner = order[0]
    gain = float(scores[0]) - best
    gap = order[1][0] - best if len(order) > 1 else None
    if not isfinite(gain) or (gap is not None and not isfinite(gap)):
        raise ValueError("non-finite risk difference")
    if gain <= 0 or gain < minimum:
        return UpdateChoice(0, "unchanged", gain, gap, blocked)
    if gap is not None and (gap <= 0 or gap < separation):
        return UpdateChoice(0, "ambiguous", gain, gap, blocked)
    return UpdateChoice(winner, "selected", gain, gap, blocked)
