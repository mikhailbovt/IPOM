"""Learn from one final distance after two hard moves. Run with python examples/outcome.py."""

import torch

from ipom import draw, terminal_credit


def main() -> None:
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(309)
    options = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.double)
    scores = torch.zeros(3, 3, dtype=options.dtype, requires_grad=True)
    target = torch.tensor([-2.0, 0.0, 2.0], dtype=scores.dtype)
    for _ in range(120):
        # 16 independent attempts, three tasks, two moves, three actions.
        policy = scores[None, :, None, :].expand(16, 3, 2, 3)
        tape = torch.rand(policy.shape[:-1], dtype=policy.dtype, generator=g)
        action = draw(policy, tape)
        position = options[action].sum(-1)
        cost = (position - target).square()
        loss = terminal_credit(policy, action, cost)
        (update,) = torch.autograd.grad(loss, scores)
        with torch.no_grad():
            scores.add_(update, alpha=-0.7)
    actual = 2 * options[scores.argmax(-1)]
    print("Greedy final positions", actual.tolist())
    torch.testing.assert_close(actual, target, atol=0, rtol=0)


if __name__ == "__main__":
    main()
