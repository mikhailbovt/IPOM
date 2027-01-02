"""An extension of editions. Only observed inputs and issued outcomes cross the ports."""

from hashlib import sha256
from pathlib import Path

import actuate
import desk
import torch

import ipom

D = torch.float64
DRIVES = ("axis", "rotor")
SPARE = "pulse"
ALL = (*DRIVES, SPARE)
ROLES = ("left", "right")
PROBES = ("scratch0", "scratch1")
OPTIONS = tuple((f"offer{i}a", f"offer{i}b") for i in range(4))
SELECT = ("first", "last")
PATH = ("step", "end")
N = 17
SCALE = 4.0
POS = ipom.Schema("point", 2, "relative", "cell")
MOTOR = ipom.Schema("command", 2, "relative", "cell")
OPTIC = ipom.Schema("pixelOffset", 2, "relative", "sensor")
LENS = ipom.Schema("camera", 1, "index", "sensor")
STRIPS = ipom.Schema("lines", 2 * N, "mass", "sensor")
BACK = ipom.Schema("ground", N * N, "amplitude", "sensor")
FRAME = ipom.Schema("layers", 2 * N * N, "values", "sensor")
LOG = ipom.Schema("schedule", 5, "mixed", "editions")
DIGITS = ipom.Schema("settings", 4, "relative", "cell")
BYTECODE = ipom.Schema("assembly", 14, "words", "interface")
PAYLOAD = ipom.Schema("prediction", 14 + 2 + 2 * N * N, "mixed", "cell")
CHOOSE = ipom.Planner("science", 4, 2)
READ = ipom.Call("camera", {"key": "lens"}, {"bias": "drift"})
PLACE = ipom.Call("locator", {"lines": "lines", "bias": "drift"}, {"state": "initial"})
CODE = ipom.Call("code", dict(zip(ROLES, ROLES, strict=True)), {"listing": "listing"})
GUESS = ipom.Call(
    "science", {"value": "position", **dict(zip(ROLES, ROLES, strict=True))}, {"result": "guess"}
)
PREF = ipom.Call("preference", {"record": "precedent"}, {"shift": "trim"})
AIM = ipom.Call("focus", {"input": "mark"}, {"output": "goal"})
APPLY = ipom.Call("focus", {"input": "trim"}, {"output": "goal"}, resume_from=("mark",))
SEND = ipom.Call(
    "dispatch", {"listing": "listing", "point": "end", "view": "scene"}, {"post": "packet"}
)
MAKE = ipom.Call("code", dict(zip(ROLES, SELECT, strict=True)), {"listing": "listing"})
SEE = ipom.Call(
    "visual", {"spot": "end", "bias": "drift", "neutral": "background"}, {"view": "scene"}
)


def material():
    return Path(__file__).read_bytes()


def illuminate(spot):
    z = spot * SCALE + (N - 1) / 2
    if not bool(((z >= 0) & (z <= N - 1)).all()):
        raise ValueError("target outside sensor")
    w = (1 - (z[:, :, None] - torch.arange(N, dtype=D)).abs()).clamp_min(0)
    return (w[:, 1, :, None] * w[:, 0, None, :]).flatten(1)


def locator(x, _):
    parts = x["lines"].reshape(-1, 2, N)
    if bool((parts < 0).any()) or not bool((abs(parts.sum(-1) - 1) < 1e-10).all()):
        raise ValueError("need two complete projections")
    xy = (parts @ (torch.arange(N, dtype=D) - (N - 1) / 2)) / SCALE
    return ipom.Change({"state": xy - x["bias"]})


def visual(x, _):
    img = illuminate(x["spot"] + x["bias"])
    return ipom.Change({"view": torch.cat([img, x["neutral"]], 1)})


def preference(x, _):
    key, _, side, choice, _ = x["record"].unbind(1)
    if not bool(((key > 0) & (side >= 1) & (side <= 8) & (choice >= 1) & (choice <= 8)).all()):
        raise PermissionError("an authorized precedent is required")
    delta = torch.stack([0.2 * (2 * side.remainder(2) - 1), 0.055 * (choice - 4.5)], 1)
    return ipom.Change({"shift": delta})


def focus(x, h):
    goal = x["input"] if h is None else h + x["input"]
    return ipom.Change({"output": goal}, goal)


def projection(ctx):
    net = ipom.CommonReason(64, 2, 2, 6, dtype=D)
    net.install(ctx.assets["encoding"])
    return net.eval().requires_grad_(False)


def control(area):
    return ipom.Call(area, {"value": "position", "action": "left"}, {"value": "reading"})


def motion(ctx):
    net, core = projection(ctx), ctx.kernel
    coeff = ctx.personal.parameters if ctx.personal else None

    def apply(x, _):
        point = x["value"]
        if coeff is not None:
            z = net(core, point, x["action"]).value
            point = point + z @ coeff
        return ipom.Change({"value": point})

    return apply


def assemble(words):
    # LOAD, destination, operand, four times. FIRE, number of registers.
    result = words.new_zeros(len(words), 14)
    result[:, :12:3] = 13
    result[:, 1:12:3] = torch.arange(4, dtype=D)
    result[:, 2:12:3] = words
    result[:, 12:] = torch.tensor([27.0, 4.0], dtype=D)
    return result


def compiler(ctx):
    link = None
    if ctx.personal:
        raw = ctx.personal.parameters
        link = ipom.PairedBridge.restore(raw, expected=sha256(raw).hexdigest())

    def generate(x, _):
        commands = torch.cat([x[r] for r in ROLES], 1)
        words = (
            torch.zeros_like(commands)
            if link is None
            else link(commands, source=DIGITS, destination=BUS)
        )
        return ipom.Change({"listing": assemble(words)})

    return generate


BUS = ipom.Schema("registers", 4, "volts", "interface")


def host(ctx):
    name = ctx.specification.name
    if name in ALL:
        return motion(ctx)
    if name == "camera":
        bank = ipom.KeyMemory(**ctx.personal.associative) if ctx.personal else None

        def measure(x, _):
            if not bool(x["key"].eq(0).all()):
                raise ValueError("unknown camera")
            bias = (
                bank.read(x["key"][:, 0].long()) if bank else x["key"].new_zeros(len(x["key"]), 2)
            )
            return ipom.Change({"bias": bias})

        return measure
    if name == "code":
        return compiler(ctx)
    if name == "science":
        return lambda x, h: ipom.Change({"result": x["value"]})
    if name == "dispatch":

        def send(x, _):
            return ipom.Change({"post": torch.cat([x["listing"], x["point"], x["view"]], 1)})

        return send
    return {"locator": locator, "visual": visual, "focus": focus, "preference": preference}[name]


def acquire(ctx, examples):
    if ctx.personal:
        raise ipom.Conflict("explicit retirement required")
    name = ctx.specification.name
    if name == "camera":
        (one,) = examples
        assert one.inputs["key"].item() == 0
        bank = ipom.KeyMemory.empty(1, 2, writes=1).update(0, one.target[0])
        return ipom.Personal(
            associative=dict(matrix=bank.matrix, present=bank.present, remaining=bank.remaining)
        )
    if name == "code":
        assert len(examples) == 12
        x = torch.cat([torch.cat([q.inputs[k] for k in ROLES], 1) for q in examples])
        t = torch.cat([q.target for q in examples])
        y = t[:, 2:12:3]
        if not torch.equal(assemble(y), t):
            raise ValueError("unrecognized instructions")
        fit = ipom.PairedBridge.fit(
            DIGITS,
            BUS,
            x[:6],
            y[:6],
            anchors=(x[6:], y[6:]),
            evidence=examples[0].source,
            tolerance=1.0e-9,
            max_condition=1000.0,
        )
        return ipom.Personal(parameters=fit.to_bytes())
    if name not in ALL or len(examples) != 17:
        raise ValueError("wrong calibration length")
    x = torch.cat([q.inputs["value"] for q in examples])
    u = torch.cat([q.inputs["action"] for q in examples])
    y = torch.cat([q.target for q in examples])
    assert torch.equal(x, torch.cat([q.prediction for q in examples]))
    z = projection(ctx)(ctx.kernel, x, u).value
    fit = ipom.OnlineRidge.empty(6, 2, penalty=0.001)
    fit = fit.update(z[None], (y - x)[None])
    return ipom.Personal(parameters=fit.weights()[0], optimizer=fit.to_bytes())


def rule(name):
    if name == "science":
        return ipom.ProgramStudy(
            "value",
            ROLES,
            PROBES,
            (DRIVES, DRIVES[::-1]),
            max_loss=0.0016,
            min_margin=0.0005,
            budget=8,
        )
    return ipom.Learner.bind("measure", material(), acquire)


def setup(model, mode):
    previous, drivers, _ = desk.cabinet(model, [actuate.instrument(model)])
    if mode == "heritage":
        return previous, drivers
    assert mode in ("bench", "plan")
    provider = ipom.Driver.bind("cell", material(), host)
    drivers.extend([provider, ipom.Planner.driver()])
    ports = dict(previous.manifest.ports)
    blocks = list(previous.packages())
    params = {k: v.detach().clone() for k, v in model.drive.weights.items()}
    blocks.append(
        ipom.Package.create("encoding", "bridge", "1", "drive", params, requires=("kernel",))
    )

    def region(key, reads, outputs, *, assets=(), **args):
        part = ipom.Region(key, "1", reads, outputs, **args)
        blocks.append(provider.package(part, None, assets=assets))

    def input_slot(k, schema, *who):
        assert k not in ports
        ports[k] = ipom.Access(k, schema, readers=who, observed=True)

    def output(k, schema, senders, *readers):
        assert k not in ports
        ports[k] = ipom.Access(k, schema, readers=readers, writers=senders)

    pair = dict.fromkeys(ROLES, MOTOR)
    for area in ALL:
        region(area, {"value": POS, "action": MOTOR}, {"value": POS}, assets=("encoding",))
    region("science", {"value": POS, **pair}, {"result": POS}, requires=DRIVES)
    region("camera", {"key": LENS}, {"bias": OPTIC})
    region("locator", {"lines": STRIPS, "bias": OPTIC}, {"state": POS})
    region("preference", {"record": LOG}, {"shift": POS}, support=("permit",))
    region("focus", {"input": POS}, {"output": POS}, carry=POS)
    region("visual", {"spot": POS, "bias": OPTIC, "neutral": BACK}, {"view": FRAME})
    region("code", pair, {"listing": BYTECODE})
    region("dispatch", {"listing": BYTECODE, "point": POS, "view": FRAME}, {"post": PAYLOAD})
    blocks.append(CHOOSE.package("planner", "1", POS, MOTOR, baseline=mode == "bench"))

    input_slot("position", POS, *ALL, "science", "planner")
    for k in ROLES:
        input_slot(k, MOTOR, *ALL, "science", "code")
    output("reading", POS, ALL)
    output("guess", POS, ("science",))
    for k in PROBES:
        output(k, POS, DRIVES, *DRIVES, "planner")
    input_slot("lens", LENS, "camera")
    output("drift", OPTIC, ("camera",), "locator", "visual")
    input_slot("lines", STRIPS, "locator")
    output("initial", POS, ("locator",), *DRIVES, "planner")
    input_slot("precedent", LOG, "preference")
    input_slot("mark", POS, "focus")
    output("trim", POS, ("preference",), "focus")
    output("goal", POS, ("focus",), "planner")
    for row in OPTIONS:
        for k in row:
            input_slot(k, MOTOR, *DRIVES, "planner")
    for k in SELECT:
        output(k, MOTOR, ("planner",), *DRIVES, "code")
    for k in PATH:
        output(k, POS, DRIVES, *DRIVES, "visual", "dispatch")
    input_slot("background", BACK, "visual")
    output("scene", FRAME, ("visual",), "dispatch")
    output("listing", BYTECODE, ("code",), "dispatch")
    output("packet", PAYLOAD, ("dispatch",))
    image = ipom.SystemImage.create(
        "editions", "cell" + mode, blocks, ports, policy=previous.manifest.policy
    )
    return image, drivers
