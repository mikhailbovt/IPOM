"""Measure one shared observation against equally batched independent transitions."""

from statistics import median
from time import perf_counter_ns

import torch

from ipom import CommonReason, Kernel


def with_counts(kernel, evaluate):
    """Count all rows entering K without leaving hooks in the timed runs."""
    calls = []

    def record(module, inputs):
        (events,) = inputs
        calls.append(events.numel() // module.width)

    handle = kernel.register_forward_pre_hook(record)
    try:
        result = evaluate()
    finally:
        handle.remove()
    return result, calls


def elapsed(left, right):
    """Median microseconds per call over ten blocks, balancing which runs first."""
    for _ in range(3):
        left()
        right()
    methods = (left, right)
    times = ([], [])
    for block in range(10):
        for index in (block % 2, 1 - block % 2):
            evaluate = methods[index]
            start = perf_counter_ns()
            for _ in range(5):
                evaluate()
            times[index].append((perf_counter_ns() - start) / 5000)
    return median(times[0]), median(times[1])


@torch.no_grad()
def measure(count):
    batch, width = 8, 64
    generator = torch.Generator().manual_seed(911)
    dtype = torch.float64
    kernel = Kernel(width, seed=21, dtype=dtype).eval()
    ports = CommonReason(width, 16, 8, 4, seed=22, dtype=dtype).eval()
    observation = torch.randn(batch, 16, generator=generator, dtype=dtype)
    carry = torch.randn(batch, kernel.carry_width, generator=generator, dtype=dtype)
    requests = torch.randn(batch, count, 8, generator=generator, dtype=dtype)
    # Give the baseline pre-expanded inputs so neither path pays for input preparation.
    repeated = observation[:, None].expand(-1, count, -1).contiguous()
    prior = carry[:, None].expand(-1, count, -1).contiguous()

    def independent():
        return ports(kernel, repeated, requests, prior)

    def shared():
        return ports.alternatives(kernel, observation, requests, carry)

    left, separate_rows = with_counts(kernel, independent)
    right, shared_rows = with_counts(kernel, shared)
    if separate_rows != [batch * count] * 2 or shared_rows != [batch, batch * count]:
        raise RuntimeError(f"Unexpected transition counts {separate_rows}, {shared_rows}")
    for a, b in zip(left, right, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-11, atol=1e-12)

    # Edit only the first request. All siblings must retain their results and carries.
    changed = requests.clone()
    changed[:, 0, 0] += 1
    alternative = ports.alternatives(kernel, observation, changed, carry)
    if torch.equal(alternative.value[:, 0], right.value[:, 0]):
        raise RuntimeError("The edited request had no effect")
    for a, b in zip(right, alternative, strict=True):
        torch.testing.assert_close(a[:, 1:], b[:, 1:], rtol=0, atol=0)

    separate_us, shared_us = elapsed(independent, shared)
    return sum(separate_rows), sum(shared_rows), separate_us, shared_us


def main():
    torch.set_num_threads(1)
    print(f"PyTorch {torch.__version__} | CPU float64 | 1 thread | 8 observations | width 64")
    print("requests   separate rows   shared rows   separate us   shared us")
    for count in (1, 4, 16, 64):
        separate, shared, a, b = measure(count)
        print(f"{count:8}   {separate:13}   {shared:11}   {a:11.1f}   {b:9.1f}")


if __name__ == "__main__":
    main()
