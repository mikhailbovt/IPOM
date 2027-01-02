from hashlib import sha256
from itertools import product

import pytest
import torch

from ipom import OnlineRidge, allocate_practice


def test_optimum_requires_a_non_myopic_choice():
    curves = {"a": torch.tensor([[10.0, 9.0, 1.0]]), "b": torch.tensor([[5.0, 2.0]])}
    pick = allocate_practice(curves, budget=2)
    assert pick.counts == (("a", 2), ("b", 0))
    assert pick.spent == 2 and pick.before == 15.0 and pick.after == 6.0


@pytest.mark.parametrize("seed", [2, 3, 13])
def test_cross_check_with_exhaustive_search(seed):
    rng = torch.Generator().manual_seed(seed)
    prices = {"d": 7, "b": 2, "a": 1, "c": 3}
    tables = {k: torch.randint(0, 5, (3, v + 1), generator=rng).float() for k, v in prices.items()}
    table = {k: v.sum(0).tolist() for k, v in tables.items()}
    keys = sorted(table)
    candidates = []
    for q in product(*(range(len(table[k])) for k in keys)):
        spent = sum(prices[k] * j for k, j in zip(keys, q, strict=True))
        value = sum(table[k][j] for k, j in zip(keys, q, strict=True))
        candidates.append((value, spent, q))
    for budget in range(22):
        allocation = allocate_practice(tables, budget=budget, costs=prices)
        opt = min(a for a in candidates if a[1] <= budget)
        assert (allocation.after, allocation.spent, tuple(dict(allocation.counts).values())) == opt


def test_price_ties_and_null_region():
    data = {name: torch.tensor([[10.0, 7.0]]) for name in ("b", "a")}
    data["z"] = torch.zeros(1, 4)
    assert allocate_practice(data, budget=1).counts == (("a", 0), ("b", 1), ("z", 0))
    assert allocate_practice(data, budget=3).spent == 2
    assert allocate_practice({"x": torch.zeros(1, 1)}, budget=10**10).spent == 0


@pytest.mark.parametrize(
    "t",
    [
        torch.ones(1, 2).bool(),
        torch.tensor([[torch.nan]]),
        torch.tensor([[torch.inf]]),
        torch.tensor([[-1.0]]),
        torch.zeros(2),
        torch.zeros(1, 0),
        torch.ones(1, 2).to_sparse(),
        torch.ones((1, 2), device="meta"),
        [[0.0]],
    ],
)
def test_bad_curve(t):
    with pytest.raises(ValueError):
        allocate_practice({"a": t}, budget=2)


@pytest.mark.parametrize("invalid", [True, 2.5, "x", -1])
def test_bad_budget_or_price(invalid):
    data = {"a": torch.ones(1, 2)}
    with pytest.raises(ValueError):
        allocate_practice(data, budget=invalid)
    with pytest.raises(ValueError):
        allocate_practice(data, budget=1, costs={"a": invalid})


def test_other_errors():
    for data in ({}, {"a": torch.ones(2, 1), "b": torch.ones(1, 2)}, {"": torch.ones(2, 2)}):
        with pytest.raises(ValueError):
            allocate_practice(data, budget=0)
    for price in ({"a": 0}, {}, {"b": 1}):
        with pytest.raises(ValueError):
            allocate_practice({"a": torch.ones(2, 2)}, budget=0, costs=price)
    with pytest.raises(FloatingPointError):
        allocate_practice({"a": torch.full((2, 1), 1.0e308, dtype=torch.float64)}, budget=0)


def test_mode_switch_is_lane_local_and_replayable():
    state = OnlineRidge.empty(2, 1, batch=2, penalty=1.0)
    store = state.to_bytes()
    other = OnlineRidge.restore(store, expected=sha256(store).hexdigest())
    x = torch.tensor([[[5.0, 0.0], [0.0, 7.0]], [[5.0, 0.0], [0.0, 6.0]]], dtype=torch.float64)
    ask = torch.tensor([[[1.0, 0.0]]], dtype=x.dtype).expand(2, 1, -1)
    for version in (state, other):
        plan = version.plan_probes(x, ask, count=2, cover_above=36.0)
        assert plan.indices.tolist() == [[1, 0], [0, 1]]
        assert plan.gains[0, 0] == 0 and plan.gains[1, 0] > 0
        torch.testing.assert_close(plan.risks.diff(1, 1), -plan.gains)
        assert version.to_bytes() == store


@pytest.mark.parametrize("bad", [-1.0, 1, float("nan"), float("inf"), True])
def test_bad_threshold(bad):
    state = OnlineRidge.empty(2, 1, penalty=1.0)
    x = torch.ones(1, 1, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        state.plan_probes(x, x, count=1, cover_above=bad)
