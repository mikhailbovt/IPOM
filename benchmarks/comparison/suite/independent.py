"""Independent dense evaluator. No IPOM, installed network code or model outputs.

Independent matrix formulas for each of the compared networks.
Explicitly expand all experts, triangular attention and regularized least squares.
"""

import math

import torch
import torch.nn.functional as F

D = torch.double


def need(condition, reason):
    if not condition:
        raise AssertionError(reason)


def step(w, x, h):
    def apply(name, z):
        return torch.addmm(w[name + "_b"], z, w[name])

    def scale(z):
        return z * torch.rsqrt(1.0e-5 + torch.sum(z**2, dim=1, keepdim=True) / z.shape[1])

    a, b = apply("expand", scale(x)).chunk(2, 1)
    mixed = x + apply("project", a * a.sigmoid() * b)
    left, right = apply("flow", mixed).chunk(2, 1)
    updated = h * apply("decay", left).sigmoid() + apply("write", right)
    return scale(updated + mixed), updated


def init(c, method, seed):
    w = c["widths"][c["methods"].index(method)]
    weights = {}

    def draw(spec, prefix, offset, scale):
        g = torch.Generator().manual_seed(seed + offset)
        for name, a, b in spec:
            weights[prefix + name] = (
                torch.randn(a, b, generator=g, dtype=D) * math.sqrt(2 / (a + b)) * scale
            )
            weights[prefix + name + "_b"] = torch.zeros(b, dtype=D)

    kernel = [
        ("expand", w, 2 * w),
        ("project", w, w),
        ("flow", w, 2 * w),
        ("decay", w, w),
        ("write", w, w),
    ]
    if method == "ipom":
        draw(kernel, "k.weights.", 0, 0.4)
        draw(
            [
                ("observe", 3, w),
                ("request", 1, w),
                ("common", w, w),
                ("reason", 2 * w, w),
                ("features", w, 6),
            ],
            "link.weights.",
            71,
            0.65,
        )
        weights["gain"] = torch.zeros(2, dtype=D)
        return weights
    g = torch.Generator().manual_seed(seed + 103)

    def pair(name, a, b, scale=1.0):
        weights[name] = torch.randn(a, b, generator=g, dtype=D) * (scale * math.sqrt(2 / (a + b)))
        weights[name + "b"] = torch.zeros(b, dtype=D)

    def ln(label):
        weights[label] = torch.ones(w, dtype=D)
        weights[label + "b"] = torch.zeros(w, dtype=D)

    pair("embedding", 7, w)
    for level in range(2):
        if method == "mono":
            draw(kernel, f"m.layers.{level}.weights.", level, 0.4)
            continue
        key = f"l{level}"
        ln(key + "n")
        pair(key + "q", w, (3 + (method == "ssm")) * w)
        pair(key + "o", w, w, 0.6)
        ln(key + "f")
        mixture = method.startswith("moe_")
        if mixture:
            pair(key + "g", w, 4, 0.4)
        for col in range(4 if mixture else 1):
            prefix = key + (f"e{col}" if mixture else "")
            width = {"moe_active": 18, "moe_total": 10}.get(method, 2 * w)
            pair(prefix + "a", w, width)
            pair(prefix + "z", width, w, 0.6)
    pair("direct", w, 2, 0.23)
    pair("features", w, 6, 0.5)
    if method == "mono":
        pair("direct", 2 * w, 8, 0.4)
    return weights


def group(p, key):
    return {r[len(key) :]: v for r, v in p.items() if r.startswith(key)}


def native(p, raw, block=""):
    k = group(p, "k.weights.")
    b = group(p, "link.weights.")

    def project(x, key):
        return torch.addmm(b[key + "_b"], x, b[key])

    inp = raw.reshape(-1, 3)
    obs = inp[:, :2] if block != "state" else torch.zeros_like(inp[:, :2])
    action = inp[:, 2:] if block != "command" else torch.zeros_like(inp[:, 2:])
    v = project(torch.column_stack((obs, torch.ones_like(action))), "observe")
    h, c = step(k, v, torch.zeros_like(v))
    if block == "nocommon":
        h, c = torch.zeros_like(h), torch.zeros_like(c)
    query = project(action, "request") + project(h, "common")
    answer, _ = step(k, query, c)
    if block == "noreason":
        answer = torch.zeros_like(answer)
    y = project(project(torch.cat((answer, h), -1), "reason").tanh(), "features")
    return y.reshape(*raw.shape[:-1], 6)


def packed(x, values=None):
    b, n, _ = x.shape
    if values is None:
        return torch.cat((x, x.new_zeros(b, n, 3), x.new_ones(b, n, 1)), dim=2)
    return torch.cat((x, values, x.new_ones(b, n, 2)), dim=2)


def apply(p, mode, tokens, counts, balance):
    def project(z, name):
        return F.linear(z, p[name].T, p[name + "b"])

    def norm(z, name):
        mu = z.mean(-1, keepdim=True)
        before = z - mu
        return (
            before / (before.square().mean(-1, keepdim=True) + 1.0e-5).sqrt() * p[name]
            + p[name + "b"]
        )

    value = project(tokens, "embedding")
    b, t, w = value.shape
    for j in range(2):
        if mode == "mono":
            frames = []
            carry = torch.zeros_like(value[:, 0])
            layer = group(p, f"m.layers.{j}.weights.")
            for sample in value.transpose(0, 1):
                out, carry = step(layer, sample, carry)
                frames.append(out)
            value = torch.stack(frames, dim=1)
            continue
        k = f"l{j}"
        raw = project(norm(value, k + "n"), k + "q")
        if mode == "ssm":
            decay, gate, feature, visibility = raw.split(w, -1)
            decay = decay.sigmoid()
            drive = feature.tanh() * gate.sigmoid() * (1.0 - decay)
            carry = torch.zeros_like(value[:, 0])
            seq = []
            for index in range(t):
                carry = drive[:, index] + decay[:, index] * carry
                seq.append(visibility[:, index].sigmoid() * carry)
            contribution = torch.stack(seq, 1)
        else:
            query, key, other = raw.reshape(b, t, 3, 3, w // 3).permute(2, 0, 3, 1, 4)
            scores = (query @ key.transpose(-1, -2)) / math.sqrt(w // 3)
            mask = torch.ones(t, t, dtype=torch.bool).triu(diagonal=1)
            attended = scores.masked_fill(mask, -torch.inf).softmax(-1) @ other
            contribution = attended.permute(0, 2, 1, 3).reshape(b, t, w)
        value = value + project(contribution, k + "o")
        ff = norm(value, k + "f")

        def mlp(key, ff=ff):
            return project(F.gelu(project(ff, key + "a")), key + "z")

        if mode.startswith("moe_"):
            router = project(ff, k + "g")
            rank = router.argsort(dim=2, descending=True, stable=True)[:, :, :2]
            mask = torch.zeros_like(router, dtype=torch.bool).scatter_(-1, rank, True)
            counts.append(mask.sum((0, 1)).tolist())
            load = mask.to(D).mean((0, 1)) * 0.5
            importance = router.softmax(-1).mean((0, 1))
            balance.append(4 * torch.dot(load, importance) - 1.0)
            weights = router.masked_fill(~mask, -torch.inf).softmax(-1)
            # Deliberately use the dense equivalent to check the sparse executor.
            all_paths = torch.stack([mlp(k + "e" + str(r)) for r in range(4)], dim=2)
            value = value + torch.einsum("bte,bted->btd", weights, all_paths)
        else:
            value = value + mlp(k)
    return value


def predict(c, mode, p, x, y, q, block=""):
    route = []
    balance = []
    n = x.size(1)
    if mode == "ipom":
        features = native(p, torch.cat((x, q), 1), block)
        key = features / features.norm(dim=2, keepdim=True).clamp_min(1.0e-8)
        stored = x.new_zeros(len(x), 6, 2)
        for i in range(n):
            direction = key[:, i]
            error = y[:, i] - torch.einsum("br,brd->bd", direction, stored)
            stored = stored + c["eta"] * direction[:, :, None] * error[:, None, :]
        own = (key[:, n:] @ stored) * (1 + p["gain"].tanh())
        if block == "memory":
            own = own * 0
    else:
        need(q.size(1) == 1, "one question per lane")
        if mode == "mono":
            rows = packed(x, y) @ p["embedding"] + p["embeddingb"]
            last = []
            for i in range(2):
                weights = group(p, f"m.layers.{i}.weights.")
                temp = torch.zeros_like(rows[:, 0])
                series = []
                for frame in rows.transpose(0, 1):
                    value, temp = step(weights, frame, temp)
                    series.append(value)
                rows = torch.stack(series, 1)
                last.append(temp)
            z = F.linear(torch.cat(last, dim=1), p["direct"].T, p["directb"]).view(len(x), 4, 2)
            own = (q[:, :, :, None] * z[:, None, :3, :]).sum(2) + z[:, None, 3, :]
        else:
            full = apply(p, mode, torch.cat([packed(x, y), packed(q)], 1), route, balance)
            own = full[:, -1:] @ p["direct"] + p["directb"]

        def encode(raw):
            t = packed(raw)
            h = apply(p, mode, t.reshape(-1, 1, 7), route, balance)
            return (h @ p["features"] + p["featuresb"]).reshape(len(t), -1, 6)

        # The query and the archive use the same isolated feature map.
        ask = encode(q)
        observed = encode(x)
        features = torch.cat((observed, ask), 1)
    observed, question = features[:, :n], features[:, n:]
    full = torch.cat(
        (observed, torch.eye(6, dtype=D)[None].expand(len(x), -1, -1) * math.sqrt(c["l2"])), 1
    )
    Q, R = torch.linalg.qr(full, mode="reduced")
    weights = torch.linalg.solve_triangular(R, Q[:, :n].mT @ y, upper=True)
    reg = torch.stack(balance).mean() if balance else own.new_zeros(())
    return own, question @ weights, route, reg
