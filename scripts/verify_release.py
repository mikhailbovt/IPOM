"""Verify a local IPOM release using a separately trusted index digest."""

import argparse
import json
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def require(value, reason):
    if not value:
        raise ValueError(reason)


def record(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def members(path):
    with ZipFile(path) as archive:
        rows = {}
        for item in archive.infolist():
            name = item.filename
            p = PurePosixPath(name)
            require(
                name
                and not p.is_absolute()
                and name == p.as_posix()
                and ".." not in p.parts
                and "\\" not in name
                and ":" not in name
                and not item.is_dir()
                and name not in rows,
                f"unexpected member {name!r}",
            )
            rows[name] = record(archive.read(item))
        return rows


def verify(directory, trusted):
    root = Path(directory)
    path = root / "CONTENTS.json"
    require(path.is_file() and not path.is_symlink(), "missing index")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == trusted, "untrusted index")
    index = json.loads(raw)
    require(index["format"] == "ipom-distribution-1", "unknown release format")
    expected = index["files"]
    require({f.name for f in root.iterdir()} == set(expected) | {path.name}, "inventory")
    for name, entry in expected.items():
        item = root / name
        require(item.is_file() and not item.is_symlink(), f"expected regular file {name}")
        require(record(item.read_bytes()) == entry, f"changed file {name}")
    wheel = members(root / index["wheel"])
    source = members(root / index["source"])
    require(wheel == index["installed_archive"], "wheel content mismatch")
    require(source == index["source_archive"], "source content mismatch")
    prefix = f"ipom-{index['version']}/src/"
    expected_code = {k[len(prefix) :]: v for k, v in source.items() if k.startswith(prefix)}
    actual_code = {k: v for k, v in wheel.items() if k.startswith("ipom/")}
    require(actual_code == expected_code and "ipom/__init__.py" in actual_code, "different library")
    return index


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("digest", help="trusted SHA-256 of CONTENTS.json")
    cli.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = cli.parse_args()
    result = verify(args.directory, args.digest.lower())
    print(f"Verified IPOM {result['version']} | {len(result['source_archive'])} source files")


if __name__ == "__main__":
    main()
