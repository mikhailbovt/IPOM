"""Compact scope replacement, exact marginalization and mandatory abstention."""

from hashlib import sha256
from itertools import product

import pytest
import torch

from ipom import SensorModel, SensorPanel, choose_update, decode, encode

D = torch.double
ALLOWED = frozenset([0, 1, 2])


def source():
    return SensorModel(
        torch.tensor(
            [
                [[0.7, 0.3], [0.4, 0.6]],
                [[0.8, 0.2], [0.3, 0.7]],
                [[0.4, 0.6], [0.6, 0.4]],
                [[0.9, 0.1], [0.2, 0.8]],
            ],
            dtype=D,
        )
    )


def learned(groups=((0, 2), (1,)), *, allowed=ALLOWED):
    y = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    x = torch.tensor(
        [
            [0, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 1],
            [0, 0, 0, 1],
            [0, 1, 1, 1],
            [0, 0, 1, 1],
            [1, 0, 1, 0],
        ]
    )
    return SensorPanel.fit(source(), y, x, groups=groups, allowed=allowed, strength=2.0)


def reopen(m, allowed=ALLOWED, base=None):
    raw = m.to_bytes()
    return SensorPanel.restore(
        base or source(), raw, expected=sha256(raw).hexdigest(), allowed=allowed
    )


@pytest.mark.parametrize("groups", [(), ((1,),), ((0, 1),), ((0, 2), (1,)), ((1,), (2,))])
def test_cold_and_full_distribution(groups):
    model = learned(groups) if groups else SensorPanel(source())
    other = reopen(model)
    assert other.groups == model.groups == groups
    assert model.observations == (7 if groups else 0)
    assert model.degrees == sum(2 * (2 ** len(k) - 1) for k in groups)
    inputs = torch.tensor(list(product(range(2), repeat=4)))
    ll = other.log_likelihood(inputs)
    assert torch.equal(ll, model.log_likelihood(inputs))
    torch.testing.assert_close(ll.exp().sum(0), torch.ones(2, dtype=D))
    assert other.to_bytes() == model.to_bytes()


@pytest.mark.parametrize("mask", list(product(range(2), repeat=4)))
def test_every_missing_pattern_by_full_sum(mask):
    panel = learned()
    x = torch.tensor(list(product(range(2), repeat=4)))
    available = torch.tensor(mask, dtype=torch.bool)
    joint = panel.log_likelihood(x).exp()
    ref = []
    for values in x:
        same = ((values == x) | ~available).all(1)
        ref.append(joint[same].sum(0))
    found = panel.log_likelihood(x, present=available.expand_as(x)).exp()
    torch.testing.assert_close(found, torch.stack(ref))
    prior = torch.tensor([[0.2, 0.8]], dtype=D).expand_as(found)
    used = panel.condition(prior, x, present=available.expand_as(x))
    want = torch.stack(ref) * prior
    torch.testing.assert_close(used, want / want.sum(-1, keepdim=True))
    if not available.any():
        assert torch.equal(used, prior)


def test_exact_pair_and_control():
    old = source().table
    model = learned(((0, 2),))
    rows = torch.tensor([[1, 0, 0, 0], [0, 1, 1, 1]])
    group = torch.tensor([[True, False, True, False]]).expand_as(rows)
    likelihood = model.log_likelihood(rows, present=group).exp()
    torch.testing.assert_close(likelihood[0, 0], (2 + 2 * old[0, 0, 1] * old[2, 0, 0]) / 5)
    torch.testing.assert_close(likelihood[1, 1], (2 + 2 * old[0, 1, 0] * old[2, 1, 1]) / 6)
    a = model.log_likelihood(rows, present=~group)
    b = SensorPanel(source()).log_likelihood(rows, present=~group)
    assert torch.equal(a, b)


@pytest.mark.parametrize(
    "groups",
    [
        (),
        ((3,),),
        ((0, 2), (2,)),
        ((1, 1),),
        ((2, 1),),
        ((2,), (1,)),
        ((),),
        ((1, 2, 3),),
        ((False,),),
        [[0, 1]],
    ],
)
def test_invalid_scope(groups):
    with pytest.raises(ValueError):
        learned(groups)


def test_retired_permission_and_removed_basis():
    m = learned()
    with pytest.raises(ValueError):
        reopen(m, frozenset([1, 2]))
    with pytest.raises(ValueError):
        reopen(m, base=SensorModel(source().table.flip(2)))


@pytest.mark.parametrize(
    "field,value",
    [
        ("count", 0),
        ("strength", True),
        ("updates", []),
        ("profile", "old"),
        ("updates", [[[0], torch.ones(2, 1, dtype=D)]]),
        ("updates", [[[], torch.ones(2, 1, dtype=D)]]),
    ],
)
def test_corrupt_record_even_with_new_digest(field, value):
    raw = encode(dict(decode(learned().to_bytes()), **{field: value}))
    with pytest.raises(ValueError):
        SensorPanel.restore(source(), raw, expected=sha256(raw).hexdigest(), allowed=ALLOWED)


@pytest.mark.parametrize(
    "prices,outcome,reason",
    [
        ([0.0, 0.0, 0.0], 0, "ambiguous"),
        ([0.0, 0.1, 0.0], 2, "selected"),
        ([0.0, 0.3, 0.4], 0, "unchanged"),
        ([0.0, 0.0, 0.1], 1, "selected"),
    ],
)
def test_held_out_cost(prices, outcome, reason):
    losses = torch.tensor([[0.4, 0.5], [0.2, 0.3], [0.3, 0.2]], dtype=D)
    x = choose_update(losses, losses, prices, minimum=0.1, max_harm=0.001, separation=0.04)
    assert x.reason == reason and x.index == outcome


def test_a_single_retention_loss_can_veto_a_good_average():
    losses = torch.tensor([[4.0], [1.0], [2.0]], dtype=D)
    old = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 1.1], [1.0, 1.0, 1.0]], dtype=D)

    def select():
        return choose_update(
            losses, old, [0.0, 0.0, 0.0], minimum=0.01, max_harm=0.05, separation=0.01
        )

    assert select().index == 2 and select().blocked == (1,)
    old[2, 0] = 2.0
    assert select().reason == "protected" and select().index == 0


@pytest.mark.parametrize(
    "prices", [[], [0.0], [1.0, 1.0], [0.0, -1.0], [0.0, float("nan")], [0.0, True]]
)
def test_bad_costs(prices):
    x = torch.ones(2, 3, dtype=D)
    with pytest.raises(ValueError):
        choose_update(x, x, prices, minimum=0.1, max_harm=0.1, separation=0.01)


def select_panels(panels, scores, **changes):
    losses = torch.tensor(scores, dtype=D)[:, None]
    options = dict(
        allowed=ALLOWED,
        minimum=0.02,
        separation=0.01,
        max_harm=0.0,
        evidence=["a" * 64] * (len(panels) - 1),
    )
    options.update(changes)
    retention = options.pop("retention", torch.zeros_like(losses))
    return SensorPanel.choose(panels, losses, retention, [0.0] * len(scores), **options)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("gap", [0.0, 0.005, -0.005])
@pytest.mark.parametrize("cold", [True, False])
def test_nested_panels_select_the_already_reviewed_edit(reverse, gap, cold):
    small = learned(((0,),))
    large = learned(((0,), (1,), (2,)))
    changes = [(small, 0.5 + gap), (large, 0.5)]
    if reverse:
        changes.reverse()
    panels = [SensorPanel(source()), *(p for p, _ in changes)]
    if cold:
        panels = list(map(reopen, panels))
    result = select_panels(panels, [0.9, *(x for _, x in changes)])
    assert result.index == (2 if reverse else 1) and result.reason == "common"
    assert result.gain == pytest.approx(0.4 - gap) and result.gap == pytest.approx(abs(gap))


def test_consider_every_close_eligible_panel():
    base = SensorPanel(source())
    single = learned(((0,),))
    extra = learned(((0,), (1,)))
    outsider = learned(((2,),))
    rows = [base, single, extra, outsider]
    assert select_panels(rows, [0.8, 0.4, 0.402, 0.406]).reason == "ambiguous"
    assert select_panels(rows, [0.8, 0.4, 0.402, 0.416]).reason == "common"
    harm = torch.tensor([[0.0], [0.0], [0.0], [0.1]], dtype=D)
    decision = select_panels(rows, [0.8, 0.4, 0.402, 0.406], retention=harm)
    assert decision.reason == "common" and decision.blocked == (3,)
    assert select_panels(rows, [0.8, 0.4, 0.42, 0.5]).reason == "selected"
    assert select_panels(rows, [0.41, 0.4, 0.402, 0.406]).reason == "unchanged"


@pytest.mark.parametrize(
    "reason",
    [
        "untested",
        "duplicate",
        "regroup",
        "gain",
        "lineage",
        "strength",
        "count",
        "value",
        "blocked",
    ],
)
def test_no_implicit_combination_or_permission(reason):
    panels = [SensorPanel(source()), learned(((0,),)), learned(((0,), (1,)))]
    scores = [0.8, 0.4, 0.398]
    kw = {}
    if reason == "untested":
        panels[1] = learned(((0,), (2,)))
    elif reason == "duplicate":
        panels[2] = panels[1]
    elif reason == "regroup":
        panels.append(learned(((0,), (1, 2))))
        scores.append(0.401)
    elif reason == "gain":
        scores[0] = 0.419
    elif reason == "lineage":
        kw["evidence"] = ["a" * 64, "b" * 64]
    elif reason == "blocked":
        panels.append(learned(((0,), (2,))))
        scores.append(0.401)
        kw["retention"] = torch.tensor([[0.0], [0.1], [0.0], [0.0]], dtype=D)
    else:
        data = decode(panels[-1].to_bytes())
        if reason == "value":
            data["updates"][0][1] = data["updates"][0][1].flip(1)
        else:
            data[reason] += 1
        raw = encode(data)
        panels[-1] = SensorPanel.restore(
            source(), raw, expected=sha256(raw).hexdigest(), allowed=ALLOWED
        )
    assert select_panels(panels, scores, **kw).reason == "ambiguous"


@pytest.mark.parametrize("bad", [None, [], ["a"], ["f" * 64, "Z" * 64], [1, 2]])
def test_reject_missing_or_invalid_lineage(bad):
    panels = [SensorPanel(source()), learned(((0,),)), learned(((0,), (1,)))]
    with pytest.raises(ValueError):
        select_panels(panels, [0.8, 0.3, 0.31], evidence=bad)


def test_recheck_current_grant_and_family():
    base, first, second = SensorPanel(source()), learned(((0,),)), learned(((0,), (1,)))
    with pytest.raises(ValueError):
        select_panels([base, first, second], [0.9, 0.6, 0.3], allowed=frozenset({0}))
    with pytest.raises(ValueError):
        select_panels([base, first, second], [0.9, 0.6])
    other = SensorPanel(SensorModel(source().table.flip(-1)))
    for wrong in ([first, second], [other, second], [base, base], [base, object()]):
        with pytest.raises(ValueError):
            select_panels(wrong, [0.9, 0.6])
    result = select_panels([base, first, second], [0.9, 0.3, 0.3], separation=0.0)
    assert result.reason == "common"
