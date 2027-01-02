"""Two reserved families of paired installations. Only the supplier sees their parameters."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from factory import common, np, run, strips


def installation(item):
    rng = np.random.default_rng([53129, item["pair"]])
    frame = common(rng)
    domain = item["domain"]
    law = np.zeros((3, 6, 2))
    for k, m in enumerate(law):
        i = int(k == 1)
        j = 1 - i
        polarity = rng.choice([-1, 1], size=5)
        a, b = rng.uniform(0.019, 0.049, 2) * polarity[:2]
        p, q = rng.uniform(0.11, 0.165, 2) * polarity[2:4]
        turn = polarity[4]
        if domain == 0:
            # Reciprocal coupling, with unequal stiffness along the two axes.
            m[0] = [a, b]
            m[1] = [b, 0.72 * a]
            m[4, i] = 0.075 * turn
            m[4, j] = 0.012 * polarity[2]
            m[5, j] = 0.8 * p
            m[5, i] = 0.3 * q
        else:
            # Skew component of the drift and cross-axis feedback.
            m[0] = [a, -b]
            m[1] = [b, a]
            m[4, i] = 0.046 * turn
            m[4, j] = 0.039 * polarity[2]
            m[5, i] = q
            m[5, j] = -0.57 * p
        m[2, i] = rng.choice([-1, 1]) * rng.uniform(0.24, 0.31)
        m[2, j] = 0.12 * p
        m[3, i] = -0.5 * q
        m[3, j] = p
    after = law.copy()
    moved = rng.integers(2)
    after[moved, 2] *= -1
    order = rng.permutation(2)
    frame.update(before=law, after=after, order=order, moved=np.asarray(moved))
    origin = frame["mark"] - np.array([0.58, 0.54])
    paired = np.array([(a, 0.0, b, 0.0) for a, b in itertools.product((-0.63, 0.63), repeat=2)])
    frame.update(
        sceneAPoint=origin,
        sceneAMenu=rng.permutation(paired),
        sceneALines=strips(origin + frame["bias"]),
    )
    return frame


if __name__ == "__main__":
    run(installation, *sys.argv[2:])
