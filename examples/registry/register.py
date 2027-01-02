"""A fixed-vocabulary directory with two independent reports for each organization."""

from pathlib import Path

import torch
import training as t

import ipom


def schema(name, width):
    return ipom.Schema(name, width, "categorical", "directory")


WORDS = schema("words", 18)
REQUEST = schema("request", 5)
CLAIM = schema("statement", 4)
TABLE = schema("towns", 5)
PLACE = schema("place", 5)
RESULT = schema("reply", 5)
PAIRS = (("first", "second"), ("peer", "witness"), ("unlisted", "other"))


def _build(ctx):
    role = ctx.specification.name
    if role == "lookup":

        def lookup(x, state):
            table = x["map"]
            keys = x["town"].argmax(1)
            code = table.gather(1, keys[:, None]).long()
            return ipom.Change({"area": t.vector(code[:, 0])})

        return lookup
    left, right = t.ROLES[role]
    link = ipom.CommonReason(t.WIDTH, left, right, 5, dtype=t.DTYPE)
    link.install(ctx.parameters)

    def apply(x, state):
        if role == "select":
            first, second = x["words"].chunk(2, dim=1)
        else:
            second = t.vector(x["message"][:, 3:].argmax(1), 2)
            first = torch.cat((x["a"], x["b"]), 1)
        out = link(ctx.kernel, first, second, scan="unbound").value
        if role == "resolve":
            out = t.vector(out.argmax(1))
        return ipom.Change({"out": out})

    return apply


def drivers():
    source = ipom.encode([Path(__file__).read_bytes(), Path(t.__file__).read_bytes()])
    return (ipom.Driver.bind("directory", source, _build),)


def image(trained):
    (driver,) = drivers()
    packages = [ipom.Package.kernel(trained.kernel, "1")]
    for role, reads, writes in (
        ("select", {"words": WORDS}, {"out": REQUEST}),
        ("resolve", {"message": REQUEST, "a": CLAIM, "b": CLAIM}, {"out": PLACE}),
        ("lookup", {"town": PLACE, "map": TABLE}, {"area": PLACE}),
        ("answer", {"message": REQUEST, "a": PLACE, "b": PLACE}, {"out": RESULT}),
    ):
        spec = ipom.Region(role, "1", reads, writes)
        params = None if role == "lookup" else dict(trained.links[role].weights.items())
        packages.append(driver.package(spec, params, assets=("kernel",) if params else ()))

    ports = {
        "chart": ipom.Access("districts", TABLE, readers=("lookup",), observed=True),
        "blank": ipom.Access("noLookup", TABLE, readers=("lookup",), observed=True),
        "message": ipom.Access(
            "request", REQUEST, readers=("resolve", "answer"), writers=("select",)
        ),
        "town": ipom.Access("location", PLACE, readers=("lookup", "answer"), writers=("resolve",)),
        "area": ipom.Access("district", PLACE, readers=("answer",), writers=("lookup",)),
        "result": ipom.Access("response", RESULT, writers=("answer",)),
    }
    for addresses in PAIRS:
        for key in addresses:
            ports[key] = ipom.Access(key, CLAIM, readers=("resolve",), observed=True)
    for j in range(36):
        key = "query" + str(j)
        ports[key] = ipom.Access(key, WORDS, readers=("select",), observed=True)
    return ipom.SystemImage.create(
        "directory", "1", packages, ports, policy=ipom.RuntimePolicy(capacity=1, batch_limit=256)
    )


def lookup(view, question):
    """All lanes must ask the same question. The learned selector decides which ports to open."""
    view.run(ipom.Call("select", {"words": question}, {"out": "message"}))
    z = view.read("message")
    owner, field = z[:, :3].argmax(1), z[:, 3:].argmax(1)
    if not (owner == owner[0]).all() or not (field == field[0]).all():
        raise ipom.Conflict("group the batch by the selected request")
    a, b = PAIRS[int(owner[0])]
    view.run(ipom.Call("resolve", {"message": "message", "a": a, "b": b}, {"out": "town"}))
    chart = "chart" if int(field[0]) else "blank"
    view.run(ipom.Call("lookup", {"town": "town", "map": chart}, {"area": "area"}))
    view.run(
        ipom.Call("answer", {"a": "town", "b": "area", "message": "message"}, {"out": "result"})
    )
    return view.read("result")


def table(districts):
    """The public chart maps four towns to districts. Row zero carries missingness."""
    if districts.ndim != 2 or districts.shape[1] != 4 or districts.dtype != torch.long:
        raise ValueError("supply four integer district codes per lane")
    if bool(((districts < 1) | (districts > 4)).any()):
        raise ValueError("district codes must be between one and four")
    return torch.nn.functional.pad(districts, (1, 0)).to(t.DTYPE)


def questions(view, texts, batch, prefix):
    for index, text in texts.items():
        key = "query" + str(index)
        view.observe(key, t.question(text)[None].expand(batch, -1), source=prefix + key)


def initialize(view, reports, districts, texts):
    chart = table(districts)
    view.observe("chart", chart, source="map")
    view.observe("blank", torch.zeros_like(chart), source="empty-map")
    for key in (s for pair in PAIRS for s in pair):
        view.observe(key, t.report(reports[key]), source="original-" + key)
    questions(view, texts, len(chart), "start-")


def install(book, trained, batch):
    bundle = image(trained)
    change = book.stage(book.head(), bundle, drivers(), batch=batch)

    def review(view):
        empty = torch.zeros(batch, dtype=torch.long)
        reports = {a: empty for pair in PAIRS for a in pair}
        chart = torch.arange(1, 5)[None].expand(batch, -1)
        initialize(view, reports, chart, {0: "Orchid town"})
        return {"empty": bool((lookup(view, "query0").argmax(1) == 0).all())}

    suite = ipom.encode([Path(__file__).read_bytes(), Path(t.__file__).read_bytes()])
    if not all(change.check(suite, review).values()):
        raise ipom.Conflict("expected a refusal when both reports are missing")
    stamp = change.publish("install").stamp
    return bundle.digest, stamp


def correct(view, key, codes, *, source):
    """Replace one statement. The previous version cannot return after withdrawal."""
    return view.observe(key, t.report(codes), source=source)


def withdraw(view, key, *, source, absence, batch):
    """A withdrawal is accompanied by a separate, explicit notice of unavailability."""
    if key not in {a for pair in PAIRS for a in pair} or view.explain(key).sources != {source}:
        raise ipom.Conflict("the supplied source is not the current statement")
    view.revoke(source)
    correct(view, key, torch.zeros(batch, dtype=torch.long), source=absence)
