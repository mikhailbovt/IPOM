"""Native optical bench. Drivers have no access to a simulator or a hidden order."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path

import response
import torch

import ipom

D = torch.float64
DRIVES = ("red", "blue")
ROLES = ("u", "v", "w")
SEGMENTS = ("first", "second")
CHOICES = 6
EDGE = 23
PIXELS = EDGE * EDGE
SCALE = 5.0
POS = ipom.Schema("location", 2, "relative", "bench")
SIGNAL = ipom.Schema("effort", 1, "relative", "drive")
TAG = ipom.Schema("sensor", 1, "identifier", "camera")
BIAS = ipom.Schema("bias", 2, "relative", "camera")
FRAME = ipom.Schema("light", PIXELS, "mass", "camera")
TRIPLE = ipom.Schema("effort", 3, "relative", "drive")
BUS = ipom.Schema("registers", 3, "volts", "bus")
SCREEN = ipom.Schema("frame", PIXELS * 2, "mass", "camera")
PAYLOAD = ipom.Schema("dispatch", 5 + PIXELS * 2, "mixed", "observation")


def material():
    here = Path(__file__)
    return ipom.encode({p.name: p.read_bytes() for p in (here, here.with_name("response.py"))})


def order_study():
    return ipom.ProgramStudy(
        "value",
        ROLES,
        ("probeX", "probeY", "probeZ"),
        tuple(product(DRIVES, repeat=3)),
        max_loss=0.0002,
        min_margin=0.000001,
        budget=48,
    )


def xy(pixels):
    """Read a visible beam by its centre of mass. No hidden geometry is needed."""
    if bool((pixels < 0).any()) or not bool(((pixels.sum(1) - 1).abs() < 1.0e-9).all()):
        raise ValueError("expected one visible unit of light per sensor")
    grid = torch.arange(EDGE, dtype=D) - (EDGE - 1) / 2
    image = pixels.reshape(-1, EDGE, EDGE)
    return torch.stack((image.sum(1) @ grid, image.sum(2) @ grid), 1) / SCALE


def render(position):
    """Bilinear deposition on the focal plane. Never clamp an out-of-view centroid."""
    p = position * SCALE + (EDGE - 1) / 2
    if not bool(((p >= 0) & (p <= EDGE - 1)).all()):
        raise ValueError("beam outside sensor")
    axis = torch.arange(EDGE, dtype=D)
    stencil = (1 - (p[:, :, None] - axis).abs()).clamp_min(0)
    return (stencil[:, 1, :, None] * stencil[:, 0, None, :]).flatten(1)


def _codes(x):
    if not torch.equal(x, x.round()):
        raise ValueError("sensor identifier must be integral")
    return x[:, 0].long()


def _link(ctx):
    block = ipom.CommonReason(response.WIDTH, 3, 1, response.FEATURES, dtype=D)
    block.install(ctx.assets["encoding"])
    return block.eval().requires_grad_(False)


def _observe(ctx, trace):
    head = _link(ctx)
    # Retain only the executable model and this instrument's readout.
    kernel = ctx.kernel
    local = ctx.personal.parameters if ctx.personal else None
    name = ctx.specification.name

    def apply(x, state):
        start = x["value"]
        finish = start
        if local is not None:
            points = torch.cat((start, x["action"]), -1)
            basis = response.response(kernel, head, points)
            finish = start + (basis[:, None] @ local)[:, 0]
        if trace is not None:
            trace(name, start, x["action"], finish)
        return ipom.Change({"value": finish})

    return apply


def _compiler(ctx):
    bridge = None
    if ctx.personal:
        raw = ctx.personal.parameters
        bridge = ipom.PairedBridge.restore(raw, expected=sha256(raw).hexdigest())

    def emit(inputs, state):
        actions = torch.cat([inputs[k] for k in ROLES], 1)
        word = actions.new_zeros(actions.shape)
        if bridge:
            word = bridge(actions, source=TRIPLE, destination=BUS)
        return ipom.Change({"wire": word})

    return emit


def _bias(ctx):
    bank = ipom.KeyMemory(**ctx.personal.associative) if ctx.personal else None

    def find(x, state):
        value = x["key"].new_zeros((len(x["key"]), 2))
        if bank:
            value = bank.read(_codes(x["key"]))
        return ipom.Change({"bias": value})

    return find


def _track(x, state):
    goal = x["step"] if state is None else state + x["step"]
    return ipom.Change({"goal": goal}, goal)


def _picture(x, state):
    beam = render(x["value"] + x["bias"])
    return ipom.Change({"image": torch.cat((beam, x["sky"]), 1)})


def _dispatch(x, state):
    data = torch.cat((x["wire"], x["value"], x["image"]), dim=1)
    return ipom.Change({"packet": data})


def build(ctx, trace):
    name = ctx.specification.name
    if name in DRIVES or name == "green":
        return _observe(ctx, trace)
    if name == "sensor":
        return _bias(ctx)
    if name == "code":
        return _compiler(ctx)
    if name == "science":
        return lambda x, h: ipom.Change({"forecast": x["value"]})
    if name == "locator":
        return lambda x, h: ipom.Change({"value": xy(x["spot"]) - x["bias"]})
    return {"tracking": _track, "visual": _picture, "dispatch": _dispatch}[name]


def drivers(trace=None):
    provider = ipom.Driver.bind("optics", material(), lambda ctx: build(ctx, trace))
    return (provider, ipom.Planner.driver())


def learn(ctx, examples):
    """Calibrate only from already issued and answered requests of this owner."""
    if ctx.personal:
        raise ipom.Conflict("an instrument change requires explicit retirement of the old profile")
    name = ctx.specification.name
    if name in DRIVES or name == "green":
        if len(examples) != 8:
            raise ValueError("expected eight acquisitions")
        points = torch.stack(
            [torch.cat((e.inputs["value"], e.inputs["action"]), 1) for e in examples], 1
        )
        outcomes = torch.stack([e.target for e in examples], dim=1)
        features = response.response(ctx.kernel, _link(ctx), points)
        state = response.prior(features).update(features, outcomes - points[..., :2])
        return ipom.Personal(parameters=state.weights(), optimizer=state.to_bytes())
    (example,) = examples
    if name == "sensor":
        keys = _codes(example.inputs["key"]).tolist()
        if sorted(keys) != list(range(len(keys))):
            raise ValueError("one calibration per distinct sensor is required")
        bank = ipom.KeyMemory.empty(len(keys), 2, writes=len(keys))
        for key, bias in zip(keys, example.target, strict=True):
            bank = bank.update(key, bias)
        return ipom.Personal(
            associative={
                "matrix": bank.matrix,
                "present": bank.present,
                "remaining": bank.remaining,
            }
        )
    if name == "code":
        x = torch.cat([example.inputs[k] for k in ROLES], 1)
        y = example.target
        n = len(x) // 2
        bridge = ipom.PairedBridge.fit(
            TRIPLE,
            BUS,
            x[:n],
            y[:n],
            anchors=(x[n:], y[n:]),
            evidence=example.source,
            tolerance=1.0e-9,
            max_condition=1000.0,
        )
        return ipom.Personal(parameters=bridge.to_bytes())
    raise ValueError("no such calibration")


def learner(name):
    if name == "science":
        return order_study()
    return ipom.Learner.bind("calibrate", material(), learn)


def stages(tag):
    if tag not in SEGMENTS:
        raise ValueError("unknown stage")
    rows = tuple(tuple(f"{tag}option{i}{r}" for r in ROLES) for i in range(CHOICES))
    selected = tuple(f"{tag}choice{r}" for r in ROLES)
    path = tuple(f"{tag}state{i}" for i in range(3))
    return rows, selected, path


def application(kernel, shared, *, guided, extended=False):
    """A fixed query policy gives way to the planner once a program exists."""
    parent = drivers()[0]
    components = [
        ipom.Package.kernel(kernel, "1"),
        ipom.Package.create("encoding", "bridge", "1", "relative-v1", shared, requires=("kernel",)),
    ]
    ports = {}

    def region(name, reads, writes, **kwargs):
        role = ipom.Region(name, "1", reads, writes, **kwargs)
        components.append(parent.package(role, None))

    def observe(name, schema, *readers):
        ports[name] = ipom.Access(name, schema, readers=readers, observed=True)

    def result(name, schema, writers, *readers):
        ports[name] = ipom.Access(name, schema, readers=readers, writers=writers)

    available = (*DRIVES, "green") if extended else DRIVES
    for name in available:
        drive = ipom.Region(name, "1", {"value": POS, "action": SIGNAL}, {"value": POS})
        components.append(parent.package(drive, None, assets=("encoding",)))
    actions = dict.fromkeys(ROLES, SIGNAL)
    region("science", dict(value=POS, **actions), {"forecast": POS}, requires=DRIVES)
    region("sensor", {"key": TAG}, {"bias": BIAS})
    region("locator", {"spot": FRAME, "bias": BIAS}, {"value": POS})
    region("code", actions, {"wire": BUS})
    region("visual", {"value": POS, "bias": BIAS, "sky": FRAME}, {"image": SCREEN})
    region("dispatch", {"value": POS, "wire": BUS, "image": SCREEN}, {"packet": PAYLOAD})
    region("tracking", {"step": POS}, {"goal": POS}, carry=POS)
    policy = ipom.Planner("science", CHOICES, 3)
    components.append(policy.package("planner", "1", POS, SIGNAL, baseline=not guided))

    observe("bench", POS, *available, "science", "planner")
    for r in ROLES:
        observe(r, SIGNAL, *available, "science", "code")
    result("measurement", POS, available)
    result("guess", POS, ("science",))
    for label in ("probeX", "probeY", "probeZ"):
        result(label, POS, DRIVES, *DRIVES, "planner")
    observe("key", TAG, "sensor")
    result("offset", BIAS, ("sensor",), "locator", "visual")
    observe("spot", FRAME, "locator")
    observe("sky", FRAME, "visual")
    result("origin", POS, ("locator",), *DRIVES, "planner")
    observe("mark", POS, "tracking")
    observe("nudge", POS, "tracking")
    result("target", POS, ("tracking",), "planner")
    for tag in SEGMENTS:
        rows, selected, path = stages(tag)
        for row in rows:
            for label in row:
                observe(label, SIGNAL, *DRIVES, "planner")
        for point in selected:
            result(point, SIGNAL, ("planner",), *DRIVES, "code")
        for position in path:
            result(position, POS, DRIVES, *DRIVES, "planner", "visual", "dispatch")
        result(tag + "wire", BUS, ("code",), "dispatch")
        result(tag + "screen", SCREEN, ("visual",), "dispatch")
        result(tag + "packet", PAYLOAD, ("dispatch",))
    return ipom.SystemImage.create(
        "optics",
        f"1-{int(guided)}-{int(extended)}",
        components,
        ports,
        policy=ipom.RuntimePolicy(capacity=4, batch_limit=64),
    )
