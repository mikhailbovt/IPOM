"""Static package identity, callable admission, portability and life isolation."""

from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from ipom import (
    Access,
    Call,
    Change,
    Driver,
    Kernel,
    Package,
    Region,
    RuntimePolicy,
    Schema,
    SystemImage,
    SystemManifest,
    decode,
    encode,
)

W = Schema("signal", 5, "ratio", "sensor")
F = Schema("feature", 5, "ratio", "camera")
A = Schema("answer", 5, "ratio", "display")
X = torch.arange(5, dtype=torch.double)[None]


def drivers(trace):
    def reader(ctx):
        trace.append(ctx)
        assert ctx.kernel is not None
        assert set(ctx.assets) == {"bridge"}

        def invoke(inputs, state):
            out, _ = ctx.kernel(inputs["x"][:, None, :])
            return Change({"p": out[:, 0] * ctx.parameters + ctx.assets["bridge"]})

        return invoke

    def combine(ctx):
        trace.append(ctx)
        assert ctx.kernel is None and not ctx.assets
        return lambda data, state: Change({"y": data["a"] + data["b"]})

    return [
        Driver.bind("reader", b"constant fixture 1", reader),
        Driver.bind("join", b"constant fixture 2", combine),
    ]


DEFAULT_POLICY = RuntimePolicy()


def make(
    gain=1.0, bridge=0.5, seed=7, flip=False, revision="1", space="suite", policy=DEFAULT_POLICY
):
    reader, join = drivers([])
    clauses = [
        Package.kernel(Kernel(5, seed=seed, dtype=torch.double), "core1"),
        Package.create("bridge", "bridge", "b1", "offset", bridge, requires=("kernel",)),
        reader.package(Region("one", "v1", {"x": W}, {"p": F}), gain, assets=("bridge",)),
        reader.package(Region("two", "v1", {"x": W}, {"p": F}), 1.0, assets=("bridge",)),
        join.package(Region("merge", "v1", {"a": F, "b": F}, {"y": A}, requires=("one", "two")), 3),
    ]
    rights = {
        "input": Access("sensor", W, ("one", "two"), observed=True),
        "left": Access("left", F, ("merge",), ("one",)),
        "right": Access("right", F, ("merge",), ("two",)),
        "sum": Access("reading", A, writers=("merge",)),
    }
    if flip:
        clauses.reverse()
        rights = dict(reversed(list(rights.items())))
    return SystemImage.create(space, revision, clauses, rights, policy=policy)


def apply(job):
    job.observe("input", X, source="first")
    job.run(
        Call("one", {"x": "input"}, {"p": "left"}),
        Call("two", {"x": "input"}, {"p": "right"}),
    )
    job.run(Call("merge", {"a": "left", "b": "right"}, {"y": "sum"}))
    return {k: job.read(k) for k in job.addresses()}


def test_reproduce_and_share(tmp_path):
    trace = []
    original = make()
    assert len(original.blocks) == 4
    assert len(original.packages()) == 5
    assert original.digest == make(flip=True).digest
    assert original.manifest.dependencies("merge") == ("bridge", "kernel", "one", "two")
    root = tmp_path / "image"
    h = original.write(root)
    assert h == original.digest
    assert original.size == sum(p.stat().st_size for p in root.iterdir())
    other = SystemImage.load(root, expected=h)
    assert other.manifest == original.manifest
    assert other.blocks == original.blocks
    live = other.session("person", drivers(trace))
    cold = original.session("person", drivers(trace))
    assert trace[0].kernel is trace[1].kernel
    assert trace[0].kernel is not trace[3].kernel
    answers = apply(live)
    twin = apply(cold)
    for k, tensor in twin.items():
        assert torch.equal(answers[k], tensor)
    assert live.explain("sum").mechanisms == frozenset(live.versions().items())
    assert live.versions()["merge"] == other.manifest.identities()["merge"]
    torch.testing.assert_close(answers["sum"], 2 * answers["left"])
    with pytest.raises(FileExistsError):
        other.write(root)


@pytest.mark.parametrize("gain", [0.0, -0.7, 2.0])
def test_local_change(gain):
    a = make()
    b = make(gain=gain, revision="2")
    assert a.manifest.affected(b.manifest) == ("merge", "one")
    old, new = [apply(t.session("id", drivers([]))) for t in (a, b)]
    for k in old:
        assert torch.equal(old[k], new[k]) == (k in {"input", "right"})


@pytest.mark.parametrize(
    ("arg", "changed"),
    [
        ({"revision": "2"}, ()),
        ({"bridge": 3.0}, ("bridge", "merge", "one", "two")),
        ({"seed": 431}, ("bridge", "kernel", "merge", "one", "two")),
        ({"policy": RuntimePolicy(capacity=7)}, ("merge", "one", "two")),
        ({"policy": RuntimePolicy(memory="journal-v1")}, ("merge", "one", "two")),
    ],
)
def test_scope(arg, changed):
    a, b = make(), make(**arg)
    assert a.digest != b.digest
    assert a.manifest.affected(b.manifest) == changed


def test_fresh_payload_and_tables():
    s = make()
    k = s.value("kernel")
    k["project"].zero_()
    assert s.value("kernel")["project"].count_nonzero()
    for table in [s.blocks, s.manifest.ports, s.manifest.components]:
        with pytest.raises(TypeError):
            table["foreign"] = None
    with pytest.raises(ValueError):
        s.manifest.affected(make(space="outside").manifest)


@pytest.mark.parametrize(
    "failure", ["wrong", "missing", "body", "header", "extra", "folder", "shrink"]
)
def test_reject_on_disk(tmp_path, failure):
    image = make()
    path = tmp_path / "stage"
    expected = image.write(path)
    file = path / image.manifest.components["bridge"].digest
    if failure == "wrong":
        expected = "0" * 64
    elif failure == "missing":
        file.unlink()
    elif failure == "body":
        file.write_bytes(bytes(file.stat().st_size))
    elif failure == "shrink":
        file.write_bytes(b"short")
    elif failure == "header":
        (path / "manifest.ipom").write_bytes(b"absent")
    elif failure == "extra":
        (path / "extra.tmp").write_bytes(b"unused")
    else:
        (path / "folder").mkdir()
    with pytest.raises(ValueError):
        SystemImage.load(path, expected=expected)


@pytest.mark.parametrize("bad", ["missing", "changed", "repeat", "foreign", "impl"])
def test_refuse_before_factory(bad):
    trace = []
    a, b = drivers(trace)
    options = {
        "missing": [a],
        "changed": [a, Driver.bind("join", b"changed", b.build)],
        "repeat": [a, b, b],
        "foreign": [a, None],
        "impl": [b, Driver.bind("renamed", b"constant fixture 1", a.build)],
    }
    with pytest.raises(ValueError):
        make().session("id", options[bad])
    assert not trace


@pytest.mark.parametrize("bad", [0, 257, -5, True, 1.2])
def test_bound_batch(bad):
    with pytest.raises(ValueError):
        make().session("x", drivers([]), batch=bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"capacity": 0},
        {"capacity": 1.5},
        {"capacity": True},
        {"batch_limit": -1},
        {"clock": "untracked"},
        {"router": "best"},
        {"memory": "none"},
    ],
)
def test_bad_policy(bad):
    with pytest.raises(ValueError):
        RuntimePolicy(**bad)


def test_unaffordable_call_and_wrong_version():
    with pytest.raises(ValueError):
        make(policy=RuntimePolicy(capacity=2))
    img = make()
    with pytest.raises(ValueError):
        replace(img.manifest.components["one"], version="v2")
    with pytest.raises(ValueError):
        replace(img.manifest.components["bridge"], region=img.manifest.components["one"].region)
    with pytest.raises(ValueError):
        replace(img.packages()[0], block=b"no")


def broken(data, key):
    parts = data["components"]
    ports = data["ports"]
    if key == "format":
        data["format"] = "other"
    elif key == "extra":
        data["extra"] = True
    elif key == "unknown":
        parts["bridge"]["extra"] = 1
    elif key == "policy":
        data["policy"]["memory"] = "maybe"
    elif key == "environment":
        data["environment"]["python"] = "unknown"
    elif key == "ports":
        del ports["input"]
    elif key == "kernel":
        del parts["kernel"]
    elif key == "width":
        ports["left"]["schema"][1] = 99
    elif key == "schema":
        parts["one"]["ports"]["reads"]["x"] = []
    elif key == "address":
        ports["left"]["writers"] = ["lost"]
    elif key == "writer":
        ports["sum"]["writers"] = ["two"]
    elif key == "implementation":
        parts["kernel"]["implementation"] = "old"
    elif key == "remove":
        parts["merge"]["requires"].pop()
    elif key == "cycle":
        parts["one"]["requires"].append("merge")
    elif key == "hidden":
        parts["bridge"]["requires"] = ["one"]
    elif key == "detached":
        parts["bridge"]["requires"] = []
    elif key == "revision":
        data["revision"] = ""
    elif key == "type":
        parts["bridge"]["kind"] = "module"
    elif key == "digest":
        parts["bridge"]["digest"] = "../outside"
    elif key == "library":
        parts["bridge"]["requires"] = ["absent"]
    elif key == "repeat":
        parts["bridge"]["requires"].append("kernel")
    elif key == "permission":
        ports["right"]["readers"] = ["one"]
    else:
        raise AssertionError(key)
    return data


@pytest.mark.parametrize(
    "key",
    [
        "format",
        "extra",
        "unknown",
        "policy",
        "environment",
        "ports",
        "kernel",
        "width",
        "schema",
        "address",
        "writer",
        "implementation",
        "remove",
        "cycle",
        "hidden",
        "detached",
        "revision",
        "type",
        "digest",
        "library",
        "repeat",
        "permission",
    ],
)
def test_invalid_even_with_matching_digest(key):
    raw = encode(broken(decode(make().manifest.to_bytes()), key))
    with pytest.raises(ValueError):
        SystemManifest.restore(raw, expected=sha256(raw).hexdigest())


def test_invalid_native_tensors():
    a = make()
    weights = a.value("kernel")
    weights["flow"] = torch.ones(5, 4, dtype=torch.double)
    package = Package.create("kernel", "kernel", "v2", Kernel.profile, weights)
    parts = [p for p in a.packages() if p.component.kind != "kernel"]
    with pytest.raises(ValueError):
        SystemImage.create("x", "v2", [*parts, package], a.manifest.ports)
    with pytest.raises(ValueError):
        SystemImage.create("x", "v2", [*parts, *parts], a.manifest.ports)


@pytest.mark.parametrize("key", ["flow", "project", "expand_b", "decay", "decay_b"])
def test_layout_checked_before_initializing(key, monkeypatch):
    tensors = make().value("kernel")
    tensors[key] = tensors[key][1:]

    def forbidden(*args, **kwargs):
        pytest.fail("allocated the kernel before checking all input sizes")

    monkeypatch.setattr(Kernel, "__init__", forbidden)
    with pytest.raises(ValueError):
        Kernel.from_tensors(tensors)


def test_access_revision_propagates():
    a = make()
    ports = dict(a.manifest.ports)
    ports["left"] = replace(ports["left"], entity="alternative")
    b = SystemImage.create("suite", "2", a.packages(), ports)
    assert a.manifest.affected(b.manifest) == ("merge", "one")


def test_independent_extension():
    a = make()
    r = Region("other", "v1", {"x": W}, {"p": F})
    addition = drivers([])[0].package(r, 2.0, assets=("bridge",))
    ports = dict(a.manifest.ports)
    ports.update(
        new_read=Access("more", W, ("other",), observed=True),
        new_write=Access("out", F, writers=("other",)),
    )
    b = SystemImage.create("suite", "2", [*a.packages(), addition], ports)
    assert a.manifest.affected(b.manifest) == ("other",)
    assert a.manifest.components["kernel"] == b.manifest.components["kernel"]
