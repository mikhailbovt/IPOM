"""Use one stack in two bridges and round-trip its parameter layout."""

import torch

import ipom


def main():
    dtype = torch.double
    shared = ipom.KernelStack(12, 3, seed=19, dtype=dtype, initial_scale=0.7).regional()
    sense = ipom.CommonReason(12, 4, 1, 2, seed=80, dtype=dtype)
    ask = ipom.Endpoint(12, 4, 2, 2, seed=81, dtype=dtype)
    x = torch.eye(4, dtype=dtype)
    request = torch.ones(4, 1, dtype=dtype)
    first = sense(shared, x, request)
    question = ask.begin(shared, x)
    later = sense(shared, x, -request, first.state)
    answer = ask.receive(shared, question.state, torch.tensor([0, 1, 1, 0]))
    loss = later.value.square().mean() + answer.logits.square().mean()
    loss.backward()
    for i, layer in enumerate(shared.stack.layers):
        total = sum(p.grad.square().sum() for p in layer.parameters())
        print("Layer", i, "gradient norm", total.sqrt().item())
    part = ipom.Package.kernel(shared, "release-1")
    restored = ipom.RegionalStack.from_tensors(ipom.decode(part.block))
    check = sense(restored, x, -request, first.state.detach())
    torch.testing.assert_close(check.value, later.value, atol=0, rtol=0)
    print("Private state per lane", shared.carry_width)
    print("Encoded kernel bytes", len(part.block))


if __name__ == "__main__":
    main()
