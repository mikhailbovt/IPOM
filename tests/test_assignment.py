"""Injective catalog allocations and terminal evidence."""

import math
from itertools import permutations

import pytest
import torch

from ipom import Assignment, KernelStack, Matcher, Shortlist


@pytest.mark.parametrize("seed", [0, 1, 11, 23, 27, 71])
@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_match_is_global(seed, q):
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(7, 6, generator=rng, dtype=torch.float64)
    b = torch.randn(q, 6, generator=rng, dtype=torch.float64)
    labels = tuple(f"r{i}" for i in range(len(a)))
    matcher = Matcher(dict(zip(labels, a, strict=True)))
    scores = torch.nn.functional.normalize(b) @ torch.nn.functional.normalize(a).T
    optimal = max(
        math.fsum(scores[i, k].item() for i, k in enumerate(p))
        for p in permutations(range(len(a)), q)
    )
    allocation = matcher.assign(b, per_query=min(2, q), budget=q**q)
    assert allocation.attempts == q**q
    assert abs(sum(allocation.best.scores) - optimal) < 1e-14
    assert len(set(allocation.best.names)) == q
    assert len({frozenset(row.names) for row in allocation.options}) == len(allocation.options)


def test_candidate_collision():
    catalog = dict(
        a=torch.tensor([1.0, 0.0]), b=torch.tensor([1.0, 0.1]), c=torch.tensor([0.7, 1.0])
    )
    matcher = Matcher(catalog)
    assert matcher.select(torch.eye(2), 2).names == ("a", "b")
    best = matcher.assign(torch.eye(2), per_query=2, budget=4).best
    assert best.names == ("a", "c")


def test_tie_is_stable():
    matcher = Matcher(dict.fromkeys(("y", "x", "a", "b"), torch.ones(2)))
    allocation = matcher.assign(torch.eye(2), per_query=2, budget=4)
    assert allocation.options == (allocation.best,)
    assert allocation.best.names == ("y", "x")
    choice = allocation.screen(lambda rows: torch.ones(len(rows), 1, 1), torch.ones(1, 1), budget=4)
    assert choice.order == ("y", "x") and choice.gap is None


def two_sets():
    return Assignment((Shortlist(("a", "b"), (1.0, 1.0)), Shortlist(("a", "c"), (1.0, 0.9))), 4)


def test_consequences():
    def predict(rows):
        assert rows == (("a", "b"), ("b", "a"), ("a", "c"), ("c", "a"))
        return torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(-1, 1, 1)

    result = two_sets().screen(predict, torch.tensor([[4.0]]), budget=8)
    assert result.chosen.names == ("a", "c") and result.order == ("c", "a")
    assert result.losses == (9.0, 4.0, 1.0, 0.0)
    assert result.gap == 4.0


@pytest.mark.parametrize("bad", [True, 0, 3, -1, 4.0])
def test_reject_before_scoring(bad):
    matcher = Matcher(dict(a=torch.ones(2), b=torch.ones(2)))
    with pytest.raises(ValueError):
        matcher.assign(torch.eye(2), per_query=2, budget=bad)
    with pytest.raises(ValueError):
        two_sets().screen(lambda _: pytest.fail("unbudgeted"), torch.zeros(1, 1), budget=bad)


@pytest.mark.parametrize(
    "bad", [torch.zeros(4), torch.ones(4, 1, 1).double(), torch.full((4, 1, 1), float("nan"))]
)
def test_malformed_screen(bad):
    with pytest.raises(ValueError):
        two_sets().screen(lambda _: bad, torch.zeros(1, 1), budget=8)


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1, True, float("nan"), float("inf")])
def test_reject_bad_scale(bad):
    with pytest.raises(ValueError):
        KernelStack(2, 1, initial_scale=bad)


def test_scale_affects_only_initialization():
    a = KernelStack(8, 2)
    b = KernelStack(8, 2, initial_scale=0.25)
    assert all(
        torch.equal(x * 0.25, y) for x, y in zip(a.parameters(), b.parameters(), strict=True)
    )
    b.load_state_dict(a.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
