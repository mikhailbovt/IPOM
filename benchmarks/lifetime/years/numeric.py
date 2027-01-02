"""NumPy reader for the two successive K transitions. No imports from the runtime."""

import numpy as np


def latent(weights, bridge, x, u):
    def linear(scope, key, z):
        prefix = scope + ".weights." + key
        return np.einsum("ij,jk->ik", z, weights[prefix], optimize=True) + weights[prefix + "_b"]

    def link(name, z):
        return linear(bridge, name, z)

    def kernel(z, h):
        def layer(name, w):
            return linear("core", name, w)

        def unit(w):
            return w / np.sqrt(np.mean(w * w, axis=-1, keepdims=True) + 0.00001)

        gate, val = np.hsplit(layer("expand", unit(z)), 2)
        v = z + layer("project", gate * val / (1 + np.exp(-gate)))
        left, right = np.hsplit(layer("flow", v), 2)
        e = h / (1 + np.exp(-layer("decay", left))) + layer("write", right)
        return unit(v + e), e

    common, h = kernel(link("observe", x), 0.0)
    response, h = kernel(link("common", common) + link("request", u), h)
    reason = np.tanh(link("reason", np.column_stack((response, common))))
    result = link("features", reason)
    return dict(value=result, common=common, response=response, reason=reason, state=h)


def names(weights, words, off=""):
    i, j, k, t = words.T
    x = np.hstack([np.eye(16)[v] for v in [i, j]])
    u = np.hstack((np.eye(16)[k], np.eye(8)[t]))
    features = latent(weights, "reader", x * int(off != "observation"), u * int(off != "request"))
    labels = np.column_stack([v.argmax(1) for v in np.hsplit(features["value"], [8, 16, 24])])
    return labels, features


def motion(weights, xy, off=""):
    return latent(
        weights, "drive", xy[:, :2] * int(off != "observation"), xy[:, 2:] * int(off != "request")
    )
