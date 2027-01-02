"""An independent, one-pass, noisy MQAR generator for the pinned evaluation."""

import numpy as np
import torch


def stream(n, length, pairs, seed, vocab=8192, noise=True):
    if (
        not all(type(i) is int for i in (n, length, pairs, seed, vocab))
        or type(noise) is not bool
        or min(n, pairs) < 1
        or length % 2
        or 4 * pairs > length
        or vocab <= length
        or not 0 <= seed < 2**32
    ):
        raise ValueError("out-of-profile data")
    gen = np.random.RandomState(seed)
    split = vocab // 2

    def choose(pool, p=None):
        return np.stack([gen.choice(pool, size=pairs, replace=False, p=p) for _ in range(n)])

    keys = choose(np.arange(1, split, dtype=np.int64))
    values = choose(np.arange(split, vocab, dtype=np.int64))
    slots = length // 2 - pairs
    freq = np.power(np.arange(1, slots + 1), -0.99) * 0.01
    columns = 2 * (pairs + choose(slots, freq / freq.sum()))
    tokens = np.zeros((n, length), dtype=np.int64)
    tokens[:, 0 : pairs * 2 : 2] = keys
    tokens[:, 1 : pairs * 2 : 2] = values
    row = np.arange(n)[:, None]
    tokens[row, columns] = keys
    labels = np.full_like(tokens, -100)
    labels[row, columns] = values
    x = torch.from_numpy(tokens)
    if noise:
        rng = torch.Generator().manual_seed(seed + 1)
        x = torch.where(x == 0, torch.randint(vocab, x.shape, generator=rng), x)
    return x, torch.from_numpy(labels)
