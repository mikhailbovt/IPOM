"""Curriculum driven only by the public vocabulary, not by any lifetime record."""

import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np


def lexicon():
    rng = np.random.default_rng(46111303)
    return [rng.permutation(n).reshape(-1, 2) for n in (16, 16, 16, 8)]


def encode(z, form):
    return np.stack([w[z[..., j], form[..., j]] for j, w in enumerate(lexicon())], -1).astype(
        np.uint8
    )


def prepare():
    seeds = json.loads(Path("seeds.json").read_bytes())
    grid = np.indices((8, 8, 8, 4)).reshape(4, -1).T
    hidden = (grid[:, 0] + 3 * grid[:, 1] + 5 * grid[:, 2]) % 4 == 0
    mix = np.indices((2, 2, 2, 2)).reshape(4, -1).T
    vocab = np.repeat(grid[hidden], len(mix), axis=0)
    cues = encode(vocab, np.tile(mix, (hidden.sum(), 1)))
    assert len(cues) == 8192
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 10000000)
        lessons = grid[~hidden][rng.integers((~hidden).sum(), size=(900, 128))]
        words = encode(lessons, rng.integers(2, size=lessons.shape))
        motors = rng.uniform(-1, 1, (900, 128, 4))
        responses = np.concatenate((motors, motors[:, :, :2] * motors[:, :, 2:]), -1)
        fresh = rng.uniform(-1, 1, (4096, 4))
        for role, s in (("init", slice(1)), ("start", slice(451)), ("finish", slice(450, None))):
            np.savez(
                Path(role) / f"{i}.npz",
                words=words[s],
                labels=lessons[s],
                motor=motors[s],
                y=responses[s],
            )
        np.savez(Path("practice") / f"{i}.npz", words=cues, motor=fresh)


if __name__ == "__main__":
    prepare()
