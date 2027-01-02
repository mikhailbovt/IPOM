"""Environment and hidden targets for the lifetime exercises. Not imported by the decision code."""

import numpy as np


def dynamics(seed, domain):
    rng = np.random.default_rng([59731, seed])
    u = rng.uniform(-1, 1, (6, 3, 3))

    def gain(q):
        return 0.16 * np.where(q < 0, -1.0, 1.0) + 0.09 * q

    a, b, c = u.transpose(2, 0, 1)
    if domain == 0:
        flat = np.stack([gain(a), 0.19 * b, 0.19 * b, gain(c)], axis=-1)
        scale = [1.0, 0.85, 0.65]
    else:
        flat = np.stack([0.17 * a, -gain(b), gain(b), 0.17 * a], axis=-1)
        scale = [1.0, 0.8, 1.2]
    coef = (np.asarray(scale)[None, :, None] * flat).reshape(6, 6, 2)
    coef[4] = -coef[2]
    coef[5] = 0.70 * coef[2] + 0.45 * coef[5]
    return coef


def schedule(day):
    if day == 0:
        return (0, 1, 2)
    if day == 1825:
        return (2, 3)
    if day == 1:
        return (1,)
    if day in (365, 1095):
        return (1, 2)
    return (2,)


def regime(day, key):
    return key if key != 2 or day < 180 else (4 if day < 730 else 5)


def sense(x, law):
    z = np.concatenate((x, x[..., :2] * x[..., 2:]), axis=-1)
    return z @ law


def lessons(root, item, day):
    law = dynamics(item["seed"], item["domain"])
    batches = []
    answers = []
    for k in schedule(day):
        rng = np.random.default_rng([761903, item["seed"], day, k])
        x = rng.uniform(-1.0, 1.0, size=(32, 4))
        batches.append(x)
        answers.append(sense(x, law[regime(day, k)]))
    np.savez(root / f"lesson{day}.npz", jobs=schedule(day), x=np.stack(batches))
    for j, y in enumerate(answers):
        np.save(root / f"response{day}_{j}.npy", y, allow_pickle=False)
    tests = np.random.default_rng([313153, item["seed"]]).uniform(-1.0, 1.0, size=(4, 32, 4))
    novel = np.random.default_rng([841611, item["seed"], day]).uniform(-1.0, 1.0, size=(4, 32, 4))
    np.savez(root / f"tests{day}.npz", fixed=tests, fresh=novel)
