"""From-scratch oracle for all histories. Expanded causal prefixes, no predictor caches.

Replay each prefix from the serialized initial state.
"""

import math
import struct
from io import BytesIO

import independent as net
import torch
import torch.nn.functional as F

D = torch.double
need = net.need
group = net.group


def pack(node):
    def u(k):
        return struct.pack(">I", k)

    def item(v):
        if type(v) is str:
            b = v.encode()
            return b"s" + u(len(b)) + b
        if type(v) is dict:
            return b"d" + u(len(v)) + b"".join(item(k) + item(v[k]) for k in sorted(v))
        need(v.dtype == D and torch.isfinite(v).all(), "only real double data")
        return (
            b"t"
            + bytes([9, v.ndim])
            + b"".join(u(k) for k in v.shape)
            + v.contiguous().numpy().tobytes()
        )

    return b"IPOM\x01" + item(node)


def unpack(raw):
    stream = BytesIO(raw)

    def sub(n):
        b = stream.read(n)
        need(len(b) == n, "truncated state")
        return b

    def num():
        return int.from_bytes(sub(4), "big")

    def read(depth):
        need(depth < 8, "state structure")
        tag = sub(1)
        if tag == b"s":
            return sub(num()).decode()
        if tag == b"d":
            n = num()
            need(n <= 10, "small station record")
            result = {}
            for _ in range(n):
                k = read(depth + 1)
                need(isinstance(k, str) and k not in result, "state key")
                result[k] = read(depth + 1)
            return result
        need(tag == b"t" and sub(1) == b"\x09", "tensor tag")
        shape = [num() for _ in range(sub(1)[0])]
        need(len(shape) < 8 and all(k <= 512 for k in shape), "bounded cached shapes")
        count = math.prod(shape)
        if not count:
            return torch.empty(shape, dtype=D)
        array = bytearray(sub(count * 8))
        return torch.frombuffer(array, dtype=D).reshape(shape)

    need(sub(5) == b"IPOM\x01", "state revision")
    result = read(0)
    need(not stream.read() and raw == pack(result), "canonical layout")
    return result


def native(p, raw, block=""):
    k = group(p, "k.weights.")
    b = group(p, "link.weights.")

    def project(x, key):
        return torch.addmm(b[key + "_b"], x, b[key])

    inp = raw.reshape(-1, 3)
    obs = inp[:, :2] if block != "state" else torch.zeros_like(inp[:, :2])
    action = inp[:, 2:] if block != "command" else torch.zeros_like(inp[:, 2:])
    v = project(torch.column_stack((obs, torch.ones_like(action))), "observe")
    h, c = net.step(k, v, torch.zeros_like(v))
    if block == "nocommon":
        h = torch.zeros_like(h)
        c = torch.zeros_like(c)
    if block == "foreign":
        h, c = (v.reshape(len(raw), -1, v.shape[-1]).roll(1, 0).flatten(0, 1) for v in (h, c))
    query = project(action, "request") + project(h, "common")
    answer, _ = net.step(k, query, c)
    if block == "noreason":
        answer = torch.zeros_like(answer)
    y = project(project(torch.cat((answer, h), -1), "reason").tanh(), "features")
    return y.reshape(*raw.shape[:-1], 6)


def retain(p, mode, tokens):
    storage = []
    counts = []
    balance = []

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
                out, carry = net.step(layer, sample, carry)
                frames.append(out)
            storage.append(carry)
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
            storage.append(carry)
            contribution = torch.stack(seq, 1)
        else:
            query, key, other = raw.reshape(b, t, 3, 3, w // 3).permute(2, 0, 3, 1, 4)
            storage.append(torch.stack([key, other], 1))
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
    return torch.stack(storage, 1), counts


def key(p, t, mode):
    f = native(p, t, mode)
    return f / f.square().sum(-1, keepdim=True).sqrt().clamp_min(1.0e-8)


def formula(x):
    return torch.cat([x, x.new_ones(*x.shape[:2], 1), x[..., :2] * x[..., 2:3]], 2)


def factor(p, kind, raw):
    if kind == "ipom":
        return native(p, raw), []
    if kind == "formula":
        return formula(raw), []
    counts = []
    h = net.apply(p, kind, net.packed(raw).reshape(-1, 1, 7), counts, [])
    return F.linear(h, p["features"].T, p["featuresb"]).view(*raw.shape[:2], 6), counts


def memory(c, p, kind, mode, observed):
    x, y = observed["x"], observed["y"]
    if kind == "empty":
        return x.new_empty(len(y), 0), []
    if kind == "mean":
        return y.mean(1), []
    if kind == "near":
        return torch.concat([x, y], 2), []
    if kind == "formula" or mode == "common":
        f, counts = factor(p, kind, x)
        reg = torch.eye(6, dtype=D).unsqueeze(0).repeat(len(x), 1, 1) * math.sqrt(c["l2"])
        d = torch.cat([f, reg], 1)
        b = torch.cat([y, torch.zeros(len(x), 6, 2, dtype=D)], 1)
        return torch.linalg.lstsq(d, b, driver="gels").solution, counts
    if kind == "ipom":
        k = key(p, x, mode)
        z = y.new_zeros(len(x), 6, 2)
        for i in range(x.size(1)):
            v = k[:, i]
            residual = y[:, (i - 1 if mode == "wrong" else i)] - torch.einsum("br,brd->bd", v, z)
            z = z + c["eta"] * torch.einsum("br,bd->brd", v, residual)
        return (z.mT * 0 if mode == "nowrite" else z.mT), []
    return retain(p, kind, net.packed(x, y))


def predict(c, p, kind, mode, obs, reference, raw):
    # No persisted downstream state enters this calculation.
    q = raw.flatten(1, -2)
    if kind == "empty":
        return torch.zeros_like(raw[..., :2]), []
    if kind == "mean":
        return reference[:, None, None, :].expand_as(raw[..., :2]), []
    if kind == "near":
        index = (q[:, :, None, :] - obs["x"][:, None]).square().sum(3).argmin(2)
        estimate = obs["y"].gather(1, index[:, :, None].expand(-1, -1, 2))
        return estimate.view_as(raw[..., :2]), []
    if mode == "common" or kind == "formula":
        f, r = factor(p, kind, q)
        return torch.bmm(f, reference).view_as(raw[..., :2]), r
    if kind == "ipom":
        z = key(p, q, mode)
        guess = (z @ reference.mT) * (1.0 + p["gain"].tanh())
        return guess.view_as(raw[..., :2]), []
    if kind == "mono":
        coefs = F.linear(reference.flatten(1), p["direct"].T, p["directb"]).reshape(len(q), 4, 2)
        guess = (q @ coefs[:, :3]) + coefs[:, None, 3]
        return guess.view_as(raw[..., :2]), []
    records = []
    histories = net.packed(obs["x"], obs["y"])
    # Recompute the complete causal attention or recurrent history once per question.
    n = q.size(1)
    tokens = torch.cat(
        [histories.repeat_interleave(n, 0), net.packed(q.flatten(0, 1)[:, None, :])], 1
    )
    h = net.apply(p, kind, tokens, records, [])
    guess = F.linear(h[:, -1], p["direct"].T, p["directb"])
    if records:
        _, prefix = retain(p, kind, histories)
        records = [
            [value - n * prior for value, prior in zip(layer, base, strict=True)]
            for layer, base in zip(records, prefix, strict=True)
        ]
    return guess.view_as(raw[..., :2]), records
