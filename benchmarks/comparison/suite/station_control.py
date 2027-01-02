"""Per-station states from the original lifetime controls with two additional interventions."""

import torch
import torch.nn.functional as F


def basis(t):
    return torch.cat((t, torch.ones_like(t[..., 2:]), t[..., 2:] * t[..., :2]), dim=-1)


def layer(net, index, z, previous=None):
    b, t, w = z.shape
    tag = "l" + str(index)
    h = net.linear(tag + "q", net.norm(tag + "n", z))
    if net.kind == "ssm":
        decay, fill, content, gate = h.chunk(4, -1)
        decay = decay.sigmoid()
        drive = (1 - decay) * fill.sigmoid() * content.tanh()
        carry = z.new_zeros(b, w) if previous is None else previous
        rows = []
        for keep, write in zip(decay.unbind(1), drive.unbind(1), strict=True):
            carry = keep * carry + write
            rows.append(carry)
        value = torch.stack(rows, dim=1) * gate.sigmoid()
    else:
        q, k, v = (a.reshape(b, t, 3, w // 3).transpose(1, 2) for a in h.chunk(3, -1))
        if previous is not None:
            assert t == 1
            k = torch.cat([previous[:, 0], k], 2)
            v = torch.cat([previous[:, 1], v], 2)
        carry = torch.stack((k, v), dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=previous is None)
        value = attn.transpose(1, 2).reshape(b, t, w)
    z = z + net.linear(tag + "o", value)
    rest = net.norm(tag + "f", z)
    z = z + (net.mixture(tag, rest) if net.expert else net.nonlinear(tag, rest))
    return z, carry


def features(obj, t, method):
    if method in ("nocommon", "noreason", "foreign"):
        p = obj.split.weights

        def affine(z, key):
            return F.linear(z, p[key].T, p[key + "_b"])

        a = t.reshape(-1, 3)
        h = torch.cat((a[:, :2], torch.ones_like(a[:, 2:])), 1)
        state, carry = obj.k(affine(h, "observe")[:, None, :], scan="unbound")
        visible = state[:, 0]
        if method == "nocommon":
            visible, carry = torch.zeros_like(visible), torch.zeros_like(carry)
        if method == "foreign":
            # A diagnostic substitution of the peer lane's entire message.
            horizon = t.shape[1]
            visible, carry = visible.roll(horizon, 0), carry.roll(horizon, 0)
        signal = affine(a[:, 2:], "request") + affine(visible, "common")
        output, _ = obj.k(signal[:, None, :], state=carry, scan="unbound")
        final = output[:, 0] if method != "noreason" else torch.zeros_like(visible)
        fused = affine(torch.cat([final, visible], 1), "reason").tanh()
        raw = affine(fused, "features").reshape(*t.shape[:-1], 6)
    else:
        raw = obj.native(t, method)
    return F.normalize(raw, dim=-1, eps=1.0e-8)


class State:
    def __init__(self, predictor, kind, mode, conf):
        self.net = predictor
        self.kind = kind
        self.mode = mode
        self.c = conf

    def usage(self):
        return [] if self.net is None else self.net.histogram()

    def reset(self):
        if self.net is not None:
            self.net.routes.clear()
            self.net.skew.clear()

    def learn(self, x, y):
        n = self.net
        if self.kind == "formula":
            f = basis(x)
            return torch.linalg.solve(
                f.mT @ f + self.c["l2"] * torch.eye(6, dtype=x.dtype), f.mT @ y
            )
        if self.kind == "near":
            return torch.cat((x, y), 2)
        if self.kind == "mean":
            return y.mean(1)
        if self.kind == "empty":
            return y.new_empty(len(y), 0)
        if self.mode == "common":
            return n.estimate(x, y)
        if self.kind == "ipom":
            targets = y.roll(1, 1) if self.mode == "wrong" else y
            a = n.update(features(n, x, self.mode), targets)
            return a.zero_() if self.mode == "nowrite" else a
        z = n.linear("embedding", n.tokens(x, y))
        if self.kind == "mono":
            return n.stack(z, scan="unbound").state.transpose(0, 1).contiguous()
        memory = []
        for j in range(2):
            z, retained = layer(n, j, z)
            memory.append(retained)
        return torch.stack(memory, dim=1)

    def query(self, stored, t):
        n = self.net
        size = len(stored)
        assert len(t) % size == 0
        c = len(t) // size
        z = t.reshape(size, c, 3)
        if self.kind == "empty":
            return t.new_zeros(len(t), 2)
        if self.kind == "formula":
            return (basis(z) @ stored).reshape(len(t), 2)
        if self.kind == "mean":
            return stored.repeat_interleave(c, dim=0)
        if self.kind == "near":
            ix = (stored[:, None, :, :3] - z[:, :, None]).square().sum(-1).argmin(2)
            return stored[torch.arange(size)[:, None], ix, 3:].reshape(len(t), 2)
        if self.mode == "common":
            return (n.features(z) @ stored).reshape(len(t), 2)
        if self.kind == "ipom":
            y = (features(n, z, self.mode) @ stored.mT) * (1.0 + n.params["gain"].tanh())
            return y.reshape(len(t), 2)
        if self.kind == "mono":
            head = n.linear("direct", stored.flatten(1)).reshape(size, 4, 2)
            return (torch.cat([z, torch.ones_like(z[:, :, :1])], 2) @ head).reshape(len(t), 2)
        v = n.linear("embedding", n.tokens(t[:, None]))
        for j in range(2):
            v, _ = layer(n, j, v, stored[:, j].repeat_interleave(c, dim=0))
        return n.linear("direct", v[:, 0])
