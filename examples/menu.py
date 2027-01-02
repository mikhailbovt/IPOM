"""Choose one correction from a shuffled menu using a single shared observation."""

from itertools import chain

import torch

from ipom import CommonReason, Kernel, expected_cost


def main() -> None:
    torch.set_num_threads(1)
    dtype = torch.float64
    g = torch.Generator().manual_seed(801)
    kernel = Kernel(12, dtype=dtype, seed=17)
    bridge = CommonReason(12, 2, 2, 1, dtype=dtype, seed=50)
    opt = torch.optim.Adam(chain(kernel.parameters(), bridge.parameters()), lr=0.006)
    choices = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=dtype)
    # The practice rig can measure the cost of every alternative.
    context = choices.clone()
    menu = choices.expand(len(context), -1, -1)
    cost = (context[:, None] + menu).square().sum(-1)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        scores = bridge.alternatives(kernel, context, menu).value.squeeze(-1)
        loss = expected_cost(scores, cost, entropy=0.04)
        loss.backward()
        opt.step()

    # At use time the controller sees only a reading and available corrections.
    with torch.no_grad():
        order = torch.rand(len(context), len(choices), generator=g).argsort(-1)
        offered = choices[order]
        views = bridge.alternatives(kernel, context, offered)
        selected = views.value.squeeze(-1).argmax(-1)
        rows = torch.arange(len(context))
        carry = views.state[rows, selected]
        corrected = context + offered[rows, selected]
        assert torch.equal(corrected, torch.zeros_like(context))
        print(f"Restored {len(rows)} positions. Kept {carry.numel()} state values.")


if __name__ == "__main__":
    main()
