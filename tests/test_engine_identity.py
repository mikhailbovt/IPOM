"""Content-based engine identity in unpacked and archive-backed resources."""

from hashlib import sha256
from importlib.resources import files
from zipfile import Path as ZipPath
from zipfile import ZipFile

import pytest

from ipom import encode
from ipom.manifest import _sources, engine_digest

ITEMS = {
    "__init__.py": b"",
    "core/__init__.py": b"nested",
    "core/one.py": b"inner",
    "manifest.py": b"index",
    "affine.cpp": b"code",
}


def material(fileset):
    return {k: sha256(v).hexdigest() for k, v in fileset.items()}


def dump(dest, items):
    for key, raw in items.items():
        p = dest / key
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(raw)


def test_match_across_loaders(tmp_path):
    tree = tmp_path / "tree"
    dump(tree, ITEMS)
    archive = tmp_path / "packed.zip"
    with ZipFile(archive, "x") as out:
        for k, v in reversed(list(ITEMS.items())):
            out.writestr("pkg/" + k, v)
    with ZipFile(archive) as src:
        assert _sources(ZipPath(src) / "pkg") == _sources(tree) == material(ITEMS)


def test_installed_identity():
    result = _sources(files("ipom"))
    assert len(result) >= len(ITEMS)
    assert engine_digest() == sha256(encode(result)).hexdigest()
    assert "core/native.py" in result


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_one_byte_change(tmp_path, name):
    dump(tmp_path, ITEMS)
    assert _sources(tmp_path) == material(ITEMS)
    (tmp_path / name).write_bytes(ITEMS[name] + b"X")
    assert _sources(tmp_path) != material(ITEMS)


@pytest.mark.parametrize("name", ["__init__.py", "core/__init__.py", "affine.cpp", "manifest.py"])
def test_incomplete_engine(tmp_path, name):
    dump(tmp_path, {k: v for k, v in ITEMS.items() if k != name})
    with pytest.raises(ValueError, match="incomplete"):
        _sources(tmp_path)


def test_absent_engine(tmp_path):
    with pytest.raises(ValueError, match="incomplete"):
        _sources(tmp_path)


def test_marker_and_cache(tmp_path):
    dump(tmp_path, ITEMS)
    dump(tmp_path, {"py.typed": b"typing", "__pycache__/module.cpython-313.pyc": b"cache"})
    assert _sources(tmp_path) == material(ITEMS)


def test_duplicate_member(tmp_path):
    archive = tmp_path / "duplicate.zip"
    with ZipFile(archive, "x") as out:
        for key, value in ITEMS.items():
            out.writestr(key, value)
        with pytest.warns(UserWarning, match="Duplicate"):
            out.writestr("affine.cpp", b"other")
    with ZipFile(archive) as src, pytest.raises(ValueError, match="duplicate"):
        _sources(ZipPath(src))
