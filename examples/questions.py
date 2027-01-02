"""Fit a discrete question and answer protocol from final binary labels."""

from itertools import product

import torch

from ipom import Endpoint, Kernel


def task():
    g = torch.Generator().manual_seed(52271)
    x = torch.tensor(list(product((-1.0, 1.0), repeat=8)), dtype=torch.double)
    j = torch.eye(8, dtype=x.dtype).repeat_interleave(2, dim=0)
    private = torch.tensor([[-1.0], [1.0]], dtype=x.dtype).repeat(8, 1)
    # Only the task generator knows the coordinate order and polarities.
    order = torch.randperm(8, generator=g)
    polarity = torch.randint(2, (8,), generator=g) * 2 - 1
    target = (x[:, order] * polarity).repeat_interleave(2, dim=1) * private.T > 0
    return x, j, private, target


def loss(model, x, j, private, target):
    k = model.core
    sender = model.common.begin(k, x)
    receiver = model.reason.begin(k, j, private)
    questions = receiver.logits.softmax(-1)
    answers = model.common.alternatives(k, sender.state, limit=8 * len(x)).logits.softmax(-1)
    decisions = model.reason.alternatives(k, receiver.state, limit=2 * len(j)).logits.softmax(-1)
    # Sum over complete question / reply paths before taking the logarithm.
    values = torch.where(target[:, :, None], decisions[None, :, :, 1], decisions[None, :, :, 0])
    p = (questions[None, :, :, None] * answers[:, None]).sum(2)
    nll = -(p * values).sum(-1).clamp_min(1e-100).log().mean()
    # Avoid using the same question for every request or sending constant answers.
    q = questions[::2]
    eye = torch.eye(8, dtype=x.dtype)
    spread = -torch.linalg.slogdet(q @ q.T + 1e-5 * eye).logabsdet / 8
    marginal = answers.mean(0)
    balance = (marginal * (2 * marginal).clamp_min(1e-100).log()).sum(-1).mean()
    return nll + 0.04 * spread + 0.2 * balance


@torch.no_grad()
def evaluate(model, x, j, private, *, silent=False):
    count = len(j)
    core = model.core
    left = model.common.begin(core, x.repeat_interleave(count, dim=0))
    right = model.reason.begin(core, j.repeat(len(x), 1), private.repeat(len(x), 1))
    question = right.select()
    if silent:
        question = torch.zeros_like(question)
    answer = model.common.receive(core, left.state, question).select()
    decision = model.reason.receive(core, right.state, answer).select()
    return decision.reshape(len(x), count)


def main():
    torch.set_num_threads(1)
    x, j, private, y = task()
    train = x.prod(dim=1) > 0
    model = torch.nn.ModuleDict(
        dict(
            core=Kernel(32, seed=41930, dtype=x.dtype),
            common=Endpoint(32, 8, 8, 2, seed=41931, dtype=x.dtype),
            reason=Endpoint(32, 8, 2, 2, private=1, opening=8, seed=41932, dtype=x.dtype),
        )
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, foreach=False)
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        loss(model, x[train], j, private, y[train]).backward()
        optimizer.step()
    for silent in (False, True):
        result = evaluate(model, x[~train], j, private, silent=silent)
        accuracy = (result == y[~train]).double().mean()
        print("Fixed question" if silent else "Learned question", f"{accuracy:.2%}")


if __name__ == "__main__":
    main()
