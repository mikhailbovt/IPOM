"""External storage must never change the numerical or personal contract."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pytest
import torch

import ipom


def net(dtype=torch.double, width=5, depth=3):
    return ipom.KernelStack(width, depth, seed=3, dtype=dtype).regional()


@pytest.fixture
def bank(tmp_path):
    return ipom.LayerStore(tmp_path, 1 << 20)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("width,depth", [(1, 1), (5, 4), (23, 2)])
def test_exact_bytes_gradient_and_carry(bank, dtype, width, depth):
    model = net(dtype, width, depth)
    data = bank.save(model)
    saved = bank.load(data)
    assert bank.save(saved) == data
    assert len(list(bank.root.iterdir())) == depth
    assert bank.verify(data) == sum(x.stat().st_size for x in bank.root.iterdir())
    for a, b in zip(model.parameters(), saved.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    x = torch.arange(6 * width, dtype=dtype).view(2, 3, width) / 7
    out, h = model(x)
    out2, h2 = saved(x)
    assert torch.equal(out, out2) and torch.equal(h, h2)
    (out.mean() + h.sum()).backward()
    (out2.mean() + h2.sum()).backward()
    for a, b in zip(model.parameters(), saved.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad)


def test_same_bytes_do_not_tie_parameters(bank):
    model = net()
    for layer in model.stack.layers[1:]:
        layer.load_state_dict(model.stack.layers[0].state_dict())
    data = bank.save(model)
    assert len(list(bank.root.iterdir())) == 1
    length = bank.verify(data)
    assert length == data["blocks"][0][1]
    with pytest.raises(ipom.LayerUnavailable):
        ipom.LayerStore(bank.root, length * 3 - 1).load(data)
    copy = ipom.LayerStore(bank.root, length * 3).load(data)
    a, b = [next(m.parameters()) for m in copy.stack.layers[:2]]
    with torch.no_grad():
        a.add_(1)
    assert not torch.equal(a, b) and torch.equal(b, next(model.parameters()))


@pytest.mark.parametrize("limit", [True, 0, -1, 1.0, None])
def test_bad_budget(tmp_path, limit):
    with pytest.raises(ValueError):
        ipom.LayerStore(tmp_path, limit)


def test_absolute_directory(tmp_path):
    for p in (Path("."), tmp_path / "unknown", Path(__file__).resolve()):
        with pytest.raises(ValueError):
            ipom.LayerStore(p, 5)


def test_deny_before_writing(bank):
    with pytest.raises(ipom.LayerUnavailable):
        ipom.LayerStore(bank.root, 5).save(net())
    assert not list(bank.root.iterdir())


@pytest.mark.parametrize(
    "change",
    [
        {"depth": 1},
        {"depth": True},
        {"depth": 0},
        {"width": 2**40},
        {"width": 8},
        {"blocks": ()},
        {"blocks": [None] * 3},
        {"blocks": []},
        {"path": "/ignored"},
        {"dtype": "other"},
        {"dtype": "float32"},
        {"dtype": []},
    ],
)
def test_descriptor(bank, change):
    with pytest.raises(ValueError):
        bank.load(dict(bank.save(net()), **change))


@pytest.mark.parametrize("bad", ["x", "a" * 63, "A" * 64, "../" + "0" * 61, False, None])
def test_invalid_digest(bank, bad):
    data = bank.save(net())
    data["blocks"][0][0] = bad
    with pytest.raises(ValueError):
        bank.verify(data)


@pytest.mark.parametrize("bad", [True, 0, -1, 2**32])
def test_invalid_length(bank, bad):
    data = bank.save(net())
    data["blocks"][0][1] = bad
    with pytest.raises(ValueError):
        bank.verify(data)


@pytest.mark.parametrize("damage", ["missing", "short", "long", "wrong", "directory", "linked"])
def test_decline_even_after_success(bank, damage, monkeypatch):
    data = bank.save(net())
    bank.verify(data)
    path = bank.root / data["blocks"][-1][0]
    raw = path.read_bytes()
    if damage in ("missing", "directory"):
        path.unlink()
        if damage == "directory":
            path.mkdir()
    elif damage == "linked":
        # Exercise this branch even on hosts without link creation privileges.
        original = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda p: p == path or original(p))
    else:
        path.write_bytes({"short": raw[:-1], "long": raw + b"0", "wrong": raw[::-1]}[damage])
    with pytest.raises(ipom.LayerUnavailable):
        bank.load(data)
    if damage not in ("missing", "directory"):
        with pytest.raises(ipom.LayerUnavailable):
            bank.save(net())


def test_wrong_codec_with_consistent_digest(bank):
    data = bank.save(net())
    raw = bytes(data["blocks"][0][1])
    digest = sha256(raw).hexdigest()
    (bank.root / digest).write_bytes(raw)
    data["blocks"][0][0] = digest
    with pytest.raises(ipom.LayerUnavailable):
        bank.verify(data)


def test_racing_creators_are_idempotent(bank):
    models = [net() for _ in range(4)]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(bank.save, models))
    assert rows == [rows[0]] * 4
    assert len(list(bank.root.iterdir())) == 3
    bank.verify(rows[0])


def test_disallow_arbitrary_objects(bank):
    for bad in (object(), net().stack, ipom.Kernel(3)):
        with pytest.raises(ValueError):
            ipom.Package.kernel(bad, "1", store=bank)
    with pytest.raises(ValueError):
        ipom.Package.kernel(net(), "1", store=object())


def deployment(store, seen):
    def factory(context):
        seen.append(context.kernel)

        def advance(row, carry):
            out = context.kernel(row["x"][:, None])
            return ipom.Change({"y": out.values[:, 0]})

        return advance

    driver = ipom.Driver.bind("pair", b"source", factory)
    tag = ipom.Schema("input", 5, "units", "lab")
    packages = [ipom.Package.kernel(net(), "1", store=store)]
    ports = {"source": ipom.Access("source", tag, ("a", "b"), observed=True)}
    for name in ("a", "b"):
        role = ipom.Region(name, "1", {"x": tag}, {"y": tag})
        packages.append(driver.package(role, None, assets=("kernel",)))
        ports[name] = ipom.Access(name, tag, writers=(name,))
    return ipom.SystemImage.create("sample", "1", packages, ports), driver


def test_metadata_is_not_execution(bank, tmp_path):
    seen = []
    image, driver = deployment(bank, seen)
    assert image.external_size == bank.verify(image.value("kernel"))
    path = tmp_path / "image"
    restored = ipom.SystemImage.load(path, expected=image.write(path))
    assert restored.digest == image.digest
    assert sum(f.stat().st_size for f in path.iterdir()) == image.size
    for bad in ([driver], [driver, bank, bank], [driver, ipom.LayerStore(path, 100000)]):
        with pytest.raises(ipom.LayerUnavailable):
            restored.session("alice", bad)
    assert seen == []
    for who in ("alice", "bob"):
        restored.session(who, [bank, driver])
    assert seen[0] is seen[1] and seen[2] is seen[3] and seen[0] is not seen[2]
    assert all(not p.requires_grad for model in seen for p in model.parameters())


def test_explicit_profile(bank):
    image, driver = deployment(None, [])
    assert image.external_size == 0
    with pytest.raises(ValueError):
        image.session("alice", [driver, bank])
    assert image.digest != deployment(bank, [])[0].digest
