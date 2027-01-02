"""Six small predictors. This module receives only lawful episodes, never the generator."""

import math

import torch
import torch.nn.functional as F

D = torch.float64


class Predictor:
    def __init__(self, ipom, kind, seed, c):
        self.ipom, self.kind, self.c = ipom, kind, c
        self.w = w = c["widths"][c["methods"].index(kind)]
        self.params = p = {}
        self.routes = []
        self.skew = []
        self.expert = 10 if kind == "moe_total" else 18 if kind == "moe_active" else 0
        rng = torch.Generator().manual_seed(seed + 103)

        def assign(key, t):
            p[key] = torch.nn.Parameter(t)

        def layer(key, d, f, scale=1.0):
            assign(
                key, torch.randn(d, f, dtype=D, generator=rng) * (scale * math.sqrt(2.0 / (d + f)))
            )
            assign(key + "b", torch.zeros(f, dtype=D))

        def norm(key):
            assign(key, torch.ones(w, dtype=D))
            assign(key + "b", torch.zeros(w, dtype=D))

        if kind == "ipom":
            self.k = ipom.Kernel(w, seed=seed, dtype=D)
            self.split = ipom.CommonReason(w, 3, 1, 6, seed=seed + 71, dtype=D)
            with torch.no_grad():
                for a in self.k.parameters():
                    a.mul_(0.40)
                for a in self.split.parameters():
                    a.mul_(0.65)
            p.update({"k." + name: a for name, a in self.k.named_parameters()})
            p.update({"link." + name: a for name, a in self.split.named_parameters()})
            assign("gain", torch.zeros(2, dtype=D))
        else:
            layer("embedding", 7, w)
            if kind == "mono":
                self.stack = ipom.KernelStack(w, 2, seed=seed, dtype=D, initial_scale=0.4)
                p.update({"m." + name: a for name, a in self.stack.named_parameters()})
            else:
                for j in range(2):
                    tag = "l" + str(j)
                    norm(tag + "n")
                    layer(tag + "q", w, 4 * w if kind == "ssm" else 3 * w)
                    layer(tag + "o", w, w, 0.6)
                    norm(tag + "f")
                    if self.expert:
                        layer(tag + "g", w, 4, 0.4)
                        for k in range(4):
                            layer(tag + "e" + str(k) + "a", w, self.expert)
                            layer(tag + "e" + str(k) + "z", self.expert, w, 0.6)
                    else:
                        layer(tag + "a", w, 2 * w)
                        layer(tag + "z", 2 * w, w, 0.6)
            layer("direct", w, 2, 0.23)
            layer("features", w, 6, 0.5)
            if kind == "mono":
                layer("direct", 2 * w, 8, 0.4)

    def linear(self, key, x):
        return x @ self.params[key] + self.params[key + "b"]

    def norm(self, key, x):
        return F.layer_norm(x, (self.w,), self.params[key], self.params[key + "b"], 1.0e-5)

    def nonlinear(self, key, x):
        return self.linear(key + "z", F.gelu(self.linear(key + "a", x)))

    def mixture(self, tag, v):
        inputs = v.reshape(-1, self.w)
        logits = self.linear(tag + "g", inputs)
        ranks = logits.argsort(dim=-1, descending=True, stable=True)[:, :2]
        probability = logits.gather(1, ranks).softmax(-1)
        self.routes.append(ranks.detach())
        if torch.is_grad_enabled():
            occupancy = torch.bincount(ranks.flatten(), minlength=4).to(logits) / float(
                ranks.numel()
            )
            self.skew.append(4.0 * (logits.softmax(-1).mean(0) * occupancy.to(logits)).sum() - 1.0)
        y = inputs.new_zeros(inputs.shape)
        for expert in range(4):
            row, slot = (ranks == expert).nonzero(as_tuple=True)
            features = inputs.index_select(0, row)
            result = self.nonlinear(tag + "e" + str(expert), features)
            y = y.index_add(0, row, result * probability[row, slot, None])
        return y.reshape(v.shape)

    def block(self, tag, x):
        parts = self.linear(tag + "q", self.norm(tag + "n", x))
        if self.kind == "ssm":
            f, i, value, read = parts.chunk(4, -1)
            keep = f.sigmoid()
            update = (1 - keep) * i.sigmoid() * value.tanh()
            state = torch.zeros_like(x[:, 0])
            values = []
            for a, b in zip(keep.unbind(1), update.unbind(1), strict=True):
                state = state * a + b
                values.append(state)
            effect = torch.stack(values, dim=1) * read.sigmoid()
        else:
            b, length, w = x.shape
            q, k, v = (t.reshape(b, length, 3, w // 3).transpose(1, 2) for t in parts.chunk(3, -1))
            msg = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            effect = msg.transpose(1, 2).reshape(b, length, w)
        x = x + self.linear(tag + "o", effect)
        inputs = self.norm(tag + "f", x)
        return x + (self.mixture(tag, inputs) if self.expert else self.nonlinear(tag, inputs))

    def encode(self, z):
        hidden = self.linear("embedding", z)
        if self.kind == "mono":
            return self.stack(hidden, scan="unbound").values
        for tag in ("l0", "l1"):
            hidden = self.block(tag, hidden)
        return hidden

    def native(self, x, block=""):
        obs = torch.cat((x[..., :2], torch.ones_like(x[..., 2:])), dim=-1)
        u = x[..., 2:]
        if block == "state":
            obs = obs.clone()
            obs[..., :2].zero_()
        if block == "command":
            u = torch.zeros_like(u)
        return self.split(self.k, obs, u, scan="unbound").value

    @staticmethod
    def tokens(x, known=None):
        if known is None:
            y = x.new_zeros(*x.shape[:-1], 2)
            seen = x.new_zeros(*x.shape[:-1], 1)
        else:
            y = known
            seen = x.new_ones(*x.shape[:-1], 1)
        return torch.cat((x, y, seen, torch.ones_like(seen)), -1)

    def features(self, x):
        if self.kind == "ipom":
            return self.native(x)
        return self.linear("features", self.encode(self.tokens(x).reshape(-1, 1, 7))).reshape(
            *x.shape[:-1], 6
        )

    def update(self, k, y):
        # The memory convention caps a physical lane batch at sixteen.
        if len(y) > 16:
            return torch.cat(
                [self.update(a, v) for a, v in zip(k.split(16), y.split(16), strict=True)]
            )
        a = y.new_zeros(len(k), 2, 6)
        for key, value in zip(k.unbind(1), y.unbind(1), strict=True):
            a = self.ipom.delta_update(a, key, value, alpha=0.0, eta=self.c["eta"])
        return a

    def own(self, x, y, q, block=""):
        if self.kind == "ipom":
            v = self.native(torch.cat((x, q), 1), block)
            keys = F.normalize(v, dim=-1, eps=1.0e-8)
            memory = self.update(keys[:, : x.size(1)], y)
            if block == "memory":
                memory = torch.zeros_like(memory)
            return (keys[:, x.size(1) :] @ memory.mT) * (1.0 + self.params["gain"].tanh())
        known = self.tokens(x, y)
        if self.kind == "mono":
            carry = self.stack(self.linear("embedding", known), scan="unbound").state
            measures = carry.transpose(0, 1).reshape(len(x), 2 * self.w)
            head = self.linear("direct", measures).reshape(len(x), 4, 2)
            return torch.cat((q, torch.ones_like(q[..., :1])), -1) @ head
        questions = self.tokens(q)
        # Each forecast has its own causal prefix. It never sees another question.
        history = known[:, None].expand(-1, q.size(1), -1, -1)
        full = torch.cat([history, questions.unsqueeze(2)], 2)
        last = self.encode(full.flatten(0, 1))[:, -1]
        return self.linear("direct", last).reshape(len(q), q.size(1), 2)

    def estimate(self, x, y):
        f = self.features(x)
        return torch.linalg.solve(f.mT @ f + torch.eye(6, dtype=D) * self.c["l2"], f.mT @ y)

    def common(self, x, y, q):
        return self.features(q) @ self.estimate(x, y)

    def predict(self, x, y, q):
        self.routes = []
        self.skew = []
        a = self.own(x, y, q)
        n = len(self.routes)
        b = self.common(x, y, q)
        self.n = n
        return a, b

    def histogram(self):
        return [torch.bincount(t.flatten(), minlength=4).tolist() for t in self.routes]

    def state(self):
        return {k: v.detach().clone() for k, v in self.params.items()}

    def restore(self, state):
        assert state.keys() == self.params.keys()
        with torch.no_grad():
            for name, p in self.params.items():
                t = state[name]
                assert t.dtype == p.dtype and t.shape == p.shape and torch.isfinite(t).all()
                p.copy_(t)
