"""Run the Python blocks in a trusted copy of this source distribution."""

import re
import sys
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import ipom

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
LINK = re.compile(r'\]\(([^)\s]+)\)|(?:src|href)="([^"]+)"')


def check(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def headings(page):
    seen = set()
    for title in re.findall(r"^#{1,6} (.+)$", page.read_text(encoding="utf-8"), re.M):
        anchor = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        seen.add(anchor)
    return seen


def local_links(source, text):
    count = 0
    for raw in LINK.finditer(text):
        value = raw[1] or raw[2]
        if value.startswith("https://"):
            continue
        name, _, anchor = value.partition("#")
        target = (source.parent / name).resolve() if name else source
        check(target.is_relative_to(ROOT) and target.exists(), f"{source} -> {value}")
        if anchor:
            check(anchor in headings(target), f"Unknown heading {source} -> {value}")
        count += 1
    return count


def check_exports():
    index = (ROOT / "docs/reference.md").read_text(encoding="utf-8")
    entries = []
    for line in index.splitlines():
        if line.startswith("| ["):
            entries.extend(re.findall(r"`(\w+)`", line.split("|")[2]))
    check(len(ipom.__all__) == len(set(ipom.__all__)), "duplicate public name")
    check(sorted(entries) == sorted(ipom.__all__), "public index and installed library differ")
    check(all(hasattr(ipom, k) for k in entries), "imported symbol missing")
    return len(entries)


def main():
    check(not sys.flags.optimize, "run with assertions enabled")
    import tomllib
    from importlib.metadata import version

    spec = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = spec["project"]["version"]
    check(version("ipom") == declared, f"install IPOM {declared} first")
    torch.set_num_threads(1)
    pages = [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / ".github/CONTRIBUTING.md"]
    # These snippets read the outputs of multi-hour training runs.
    needs_results = {"benchmarks/comparison/README.md", "benchmarks/lifetime/README.md"}
    for folder in ("docs", "examples", "benchmarks"):
        pages.extend(sorted((ROOT / folder).rglob("*.md")))
    executed = fragments = links = 0
    for page in pages:
        relative = page.relative_to(ROOT).as_posix()
        text = page.read_text(encoding="utf-8")
        links += local_links(page, text)
        blocks = FENCE.findall(text)
        check(len(blocks) == text.count("```python"), f"unclosed Python block in {relative}")
        if not blocks:
            continue
        torch.manual_seed(11)
        bindings = {"__name__": "__guide__"}
        with TemporaryDirectory() as temp, chdir(temp):
            for i, block in enumerate(blocks, 1):
                code = compile(block, f"{relative} block {i}", "exec")
                if relative in needs_results or block.startswith("# Application fragment."):
                    fragments += 1
                else:
                    exec(code, bindings)
                    executed += 1
        bindings.clear()
    names = check_exports()
    print(f"IPOM {declared} | {names} public names | {links} local links | {len(pages)} guides")
    print(f"{executed} Python blocks ran | {fragments} fragments passed syntax checks")


if __name__ == "__main__":
    main()
