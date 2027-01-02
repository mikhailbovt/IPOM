"""Pair a built wheel with its exact source tree and an offline verifier."""

import argparse
import json
import tomllib
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from verify_release import members, record, require, verify

ROOT = Path(__file__).resolve().parents[1]
TOP = (
    ".github/CONTRIBUTING.md",
    "CHANGELOG.md",
    "CITATION.cff",
    "LICENSE",
    "MANIFEST.in",
    "NOTICE",
    "README.md",
    "pyproject.toml",
)
TYPES = {
    "src/ipom": {".py", ".typed", ".cpp"},
    "scripts": {".py"},
    "docs": {".md", ".svg"},
    "examples": {".md", ".py"},
    "tests": {".py"},
    "benchmarks": {".py", ".md"},
    "benchmarks/results": {".csv", ".svg"},
}


def sources():
    paths = [ROOT / name for name in TOP]
    paths.extend(
        ROOT / "benchmarks" / suite / "CONTENTS.json" for suite in ("lifetime", "comparison")
    )
    for name, allowed in TYPES.items():
        for path in (ROOT / name).rglob("*"):
            rel = path.relative_to(ROOT)
            if "__pycache__" in rel.parts or any(part.startswith(".") for part in rel.parts):
                continue
            if path.is_file() and path.suffix in allowed:
                paths.append(path)
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        require(path.resolve() == path and path.is_file(), f"invalid file {path}")
        yield path.relative_to(ROOT).as_posix(), path.read_bytes()


def source_zip(path, version):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as output:
        for name, raw in sources():
            member = ZipInfo(f"ipom-{version}/{name}", (2020, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            output.writestr(member, raw, compress_type=ZIP_DEFLATED, compresslevel=9)


def package(wheel, directory):
    spec = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = spec["project"]["version"]
    require(wheel.name == f"ipom-{version}-py3-none-any.whl", "wrong wheel")
    require(not directory.resolve().is_relative_to(ROOT), "choose a destination outside the tree")
    directory.mkdir(exist_ok=False)
    source = directory / f"ipom-{version}-source.zip"
    source_zip(source, version)
    (directory / wheel.name).write_bytes(wheel.read_bytes())
    verifier = ROOT / "scripts/verify_release.py"
    (directory / verifier.name).write_bytes(verifier.read_bytes())
    (directory / "START_HERE.md").write_bytes((ROOT / "docs/start.md").read_bytes())
    index = {
        "format": "ipom-distribution-1",
        "version": version,
        "source": source.name,
        "wheel": wheel.name,
        "files": {p.name: record(p.read_bytes()) for p in directory.iterdir()},
        "installed_archive": members(wheel),
        "source_archive": members(source),
    }
    raw = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (directory / "CONTENTS.json").write_bytes(raw)
    pin = sha256(raw).hexdigest()
    verify(directory, pin)
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(package(args.wheel, args.destination))


if __name__ == "__main__":
    main()
