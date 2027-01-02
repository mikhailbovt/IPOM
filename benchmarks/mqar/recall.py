"""Task-specific, non-learned controls. No access to labels, query masks or K."""

import torch

VOCAB = 8192
PROFILES = [
    ("first", 64),
    ("first", 256),
    ("first", 1024),
    ("first", 4096),
    ("first", 8192),
    ("last", 8192),
    ("off", 0),
]


def check_grid(x):
    if x.ndim != 2 or x.dtype != torch.long or not x.numel() or x.device.type != "cpu":
        raise ValueError("nonempty CPU int64 sequences")
    if int(x.min()) < 0 or int(x.max()) >= VOCAB:
        raise ValueError("vocabulary")


@torch.no_grad()
def step_through(api, x, kind, size):
    """Write one adjacent association after a prediction. Unset addresses emit 0."""
    check_grid(x)
    if (kind, size) not in PROFILES:
        raise ValueError("unregistered policy")
    if kind == "off":
        return torch.zeros_like(x), 0
    output = torch.empty_like(x)
    updates = 0
    code = torch.eye(64, dtype=torch.float32)
    for offset in range(0, len(x), 16):
        part = x[offset : offset + 16]
        cell = torch.zeros(len(part), size // 64, 1, 64, dtype=torch.float32)
        lane = torch.arange(len(part))
        previous = None
        for pos in range(part.size(1)):
            token = part[:, pos]
            addr = token % size
            page, index = addr // 64, addr % 64
            value = cell[lane, page, 0, index]
            output[offset : offset + len(part), pos] = ((value * VOCAB).long() - 1).clamp_min(0)
            if previous is not None:
                upper, lower = previous // 64, previous % 64
                slab = cell[lane, upper]
                keys = code[lower]
                if kind == "first":
                    # Zero key implements an exact no-op on an occupied cell.
                    keys = keys * (slab[lane, 0, lower] == 0).unsqueeze(-1)
                payload = ((token.float() + 1.0) / VOCAB).unsqueeze(-1)
                cell[lane, upper] = api.delta_update(slab, keys, payload, alpha=0.0, eta=1.0)
                updates += 1
            previous = addr
    return output, updates
