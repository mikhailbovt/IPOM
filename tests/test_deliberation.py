import pytest
import torch

from ipom import Deliberation, run_bounded


def ask(rows, x, t):
    return torch.stack((-x[:, 0], torch.ones_like(x[:, 0])), dim=1)


def advance(rows, x, t):
    return x + 1


def fail(*args):
    pytest.fail("unexpected access")


def test_exhaustion_never_issues_a_last_read():
    x = torch.ones(3, 2, requires_grad=True)
    out = run_bounded(x, ask, fail, limit=0)
    assert isinstance(out, Deliberation)
    assert out.answer.tolist() == [-1, -1, -1]
    assert not out.complete.any() and not out.advances.any()
    assert out.actions.tolist() == [[1], [1], [1]]
    assert not out.state.requires_grad and out.state.data_ptr() != x.data_ptr()


def test_exact_budget_and_active_rows():
    seen = []

    def score(rows, x, t):
        assert not torch.is_grad_enabled()
        seen.append(("decision", t, rows.tolist()))
        return torch.stack((x[:, 0], 2 - x[:, 0]), 1)

    def read(rows, x, t):
        seen.append(("read", t, rows.tolist()))
        return x + 1

    initial = torch.tensor([[2.0], [0.0], [0.0], [-2.0]])
    out = run_bounded(initial, score, read, limit=torch.tensor([1, 1, 0, 2]))
    assert seen == [
        ("decision", 0, [0, 1, 2, 3]),
        ("read", 0, [1, 3]),
        ("decision", 1, [1, 3]),
        ("read", 1, [3]),
        ("decision", 2, [3]),
    ]
    assert out.advances.tolist() == [0, 1, 0, 2]
    assert out.answer.tolist() == [0, 0, -1, -1]
    assert out.actions.tolist() == [[0, -1, -1], [1, 0, -1], [1, -1, -1], [1, 1, 1]]
    assert out.state[:, 0].tolist() == [2, 1, 0, 0]


def test_isolate_inputs_and_rows():
    x = torch.ones(4, 2)
    limits = torch.tensor([0, 1, 2, 2])

    def damage(rows, state, t):
        rows.fill_(0)
        state.zero_()
        return ask(rows, state, t)

    def update(rows, state, t):
        rows.fill_(0)
        state.add_(1)
        return state

    out = run_bounded(x, damage, update, limit=limits)
    assert torch.equal(out.state[:, 0], limits + 1)
    assert torch.equal(x, torch.ones_like(x))
    assert torch.equal(out.advances, limits)


@pytest.mark.parametrize(
    "x",
    [
        None,
        0,
        torch.ones(3),
        torch.ones(0, 2),
        torch.ones(2, 0),
        torch.ones(2, 3, 2),
        torch.ones(3, 2, dtype=torch.long),
        torch.ones(2, 1) * float("nan"),
        torch.ones(2, 1) * float("inf"),
        torch.ones(2, 2, device="meta"),
        torch.eye(3).to_sparse(),
    ],
)
def test_malformed_inputs(x):
    with pytest.raises(ValueError):
        run_bounded(x, fail, fail, limit=1)


@pytest.mark.parametrize(
    "limit",
    [
        None,
        0.0,
        -1,
        True,
        2**63,
        torch.ones(2),
        torch.tensor([1]),
        torch.tensor([-1, 0]),
        torch.tensor([[1], [1]]),
        torch.tensor([0, 1], dtype=torch.int32),
    ],
)
def test_budget_limit(limit):
    with pytest.raises(ValueError):
        run_bounded(torch.ones(2, 2), fail, fail, limit=limit)


@pytest.mark.parametrize(
    "malformed",
    [
        None,
        torch.eye(3),
        torch.ones(2),
        torch.ones(2, 1),
        torch.ones(2, 2) * float("nan"),
        torch.ones(2, 2, dtype=torch.bool),
        torch.ones(2, 2, device="meta"),
    ],
)
def test_bad_return(malformed):
    x = torch.ones(2, 2)
    with pytest.raises(ValueError):
        run_bounded(x, lambda *args: malformed, fail, limit=1)
    with pytest.raises(ValueError):
        run_bounded(x, ask, lambda *args: malformed, limit=1)
    assert x.sum() == 4


def test_change_in_vocabulary_or_precision():
    with pytest.raises(ValueError):
        run_bounded(
            torch.ones(3, 2),
            lambda i, s, t: ask(i, s, t) if not t else torch.eye(3),
            advance,
            limit=2,
        )
    with pytest.raises(ValueError):
        run_bounded(torch.ones(3, 2), ask, lambda i, s, t: s.double(), limit=1)
