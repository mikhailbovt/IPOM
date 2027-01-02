"""Data-only images and local, explicitly supplied regional implementations."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .codec import decode, encode
from .exchange import Session
from .experience import Personal
from .induction import _RULE
from .journal import Conflict
from .manifest import Component, RuntimePolicy, SystemManifest, _digest, _reference
from .ports import Access, Handler, Region, _identifier
from .stack import RegionalStack
from .store import LayerStore, LayerUnavailable, _index
from .stream import Kernel

_DEFAULT_POLICY = RuntimePolicy()


@dataclass(frozen=True)
class Package:
    """An immutable block paired with its intended role and direct dependencies."""

    component: Component
    block: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if (
            type(self.component) is not Component
            or type(self.block) is not bytes
            or len(self.block) != self.component.size
            or _digest(self.block) != self.component.digest
        ):
            raise ValueError("incorrect package data")

    @classmethod
    def create(
        cls,
        name: str,
        kind: str,
        version: str,
        implementation: str,
        data: Any,
        *,
        requires: tuple[str, ...] = (),
        region: Region | None = None,
    ) -> "Package":
        raw = encode(data)
        descriptor = Component(
            name, kind, version, implementation, _digest(raw), len(raw), requires, region
        )
        return cls(descriptor, raw)

    @classmethod
    def kernel(
        cls, model: Kernel | RegionalStack, version: str, *, store: LayerStore | None = None,
    ) -> "Package":
        if store is not None:
            _identifier(version)
            if type(store) is not LayerStore or type(model) is not RegionalStack:
                raise ValueError("external storage requires a regional stack and a layer store")
            return cls.create("kernel", "kernel", version, LayerStore.profile, store.save(model))
        if type(model) is RegionalStack:
            return cls.create("kernel", "kernel", version, RegionalStack.profile, model._payload())
        if type(model) is not Kernel:
            raise ValueError("expected a native streaming kernel")
        return cls.create(
            "kernel", "kernel", version, Kernel.profile, dict(model.weights.items())
        )


@dataclass(frozen=True)
class RegionContext:
    """Inputs to a trusted factory. One shared kernel, fresh private parameter copies."""

    specification: Region
    identity: str
    kernel: Kernel | RegionalStack | None
    parameters: Any
    assets: Mapping[str, Any]
    personal: Personal | None = None


@dataclass(frozen=True)
class Driver:
    """Application code whose identifier and reviewed material are pinned by the caller."""

    name: str
    digest: str
    build: Callable[[RegionContext], Handler] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.name)
        _reference(self.digest)
        _identifier(self.key)
        if not callable(self.build):
            raise ValueError("expected a local implementation factory")

    @property
    def key(self) -> str:
        return self.name + "@" + self.digest

    @classmethod
    def bind(cls, name: str, source: bytes, build: Callable[[RegionContext], Handler]) -> "Driver":
        if type(source) is not bytes or not source:
            raise ValueError("expected reviewed implementation bytes")
        return cls(name, _digest(source), build)

    def package(
        self, region: Region, parameters: Any, *, assets: tuple[str, ...] = ()
    ) -> Package:
        if type(region) is not Region:
            raise ValueError("expected a region")
        return Package.create(
            region.name, "region", region.version, self.key, parameters,
            requires=region.requires + assets, region=region,
        )


Provider = Driver | LayerStore


def _read(path: Path, expected_size: int | None = None) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError("expected a regular package file")
    n = path.stat().st_size
    if n > 2**28 or (expected_size is not None and n != expected_size):
        raise ValueError("unexpected package size")
    with path.open("rb") as reader:
        data = reader.read(n + 1)
    if len(data) != n:
        raise ValueError("incomplete package")
    return data


@dataclass(frozen=True)
class SystemImage:
    """An offline deployment. No journal, private carry or executable source is loaded."""

    manifest: SystemManifest
    blocks: Mapping[str, bytes] = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.manifest) is not SystemManifest or not isinstance(self.blocks, Mapping):
            raise ValueError("expected a manifest and its data blocks")
        parts = self.manifest.components
        blocks = dict(self.blocks)
        if set(blocks) != {part.digest for part in parts.values()}:
            raise ValueError("missing or extra block")
        for digest, value in blocks.items():
            if type(value) is not bytes or _digest(value) != digest:
                raise ValueError("corrupt component")
            decode(value)
        if any(len(blocks[part.digest]) != part.size for part in parts.values()):
            raise ValueError("incorrect component length")
        object.__setattr__(self, "blocks", MappingProxyType(blocks))
        # Reject partial or mixed tensors before opening a session.
        if self.manifest.components["kernel"].implementation == LayerStore.profile:
            _index(self.value("kernel"))
        else:
            self._kernel()

    @property
    def external_size(self) -> int:
        """Unique additional layer file bytes required by this image."""
        if self.manifest.components["kernel"].implementation != LayerStore.profile:
            return 0
        return sum(length for _, length in set(_index(self.value("kernel"))))

    def _kernel(self, drivers: Sequence[Provider] = ()) -> Kernel | RegionalStack:
        stores = [item for item in drivers if type(item) is LayerStore]
        profile = self.manifest.components["kernel"].implementation
        if profile == LayerStore.profile:
            if len(stores) != 1:
                raise LayerUnavailable("provide exactly one verified local layer store")
            return stores[0].load(self.value("kernel"))
        if stores:
            raise ValueError("this image has no external kernel")
        if profile == RegionalStack.profile:
            return RegionalStack.from_tensors(self.value("kernel"))
        return Kernel.from_tensors(self.value("kernel"))

    @classmethod
    def create(
        cls,
        name: str,
        revision: str,
        packages: Sequence[Package],
        ports: Mapping[str, Access],
        *,
        policy: RuntimePolicy = _DEFAULT_POLICY,
    ) -> "SystemImage":
        parts = {}
        blobs = {}
        for package in packages:
            if type(package) is not Package or package.component.name in parts:
                raise ValueError("duplicate or invalid package")
            part = package.component
            parts[part.name] = part
            blobs[part.digest] = package.block
        spec = SystemManifest(name, revision, parts, ports, policy)
        # New deployments and restored deployments get identical role order.
        manifest = SystemManifest.restore(spec.to_bytes(), expected=spec.digest)
        return cls(manifest, blobs)

    @property
    def digest(self) -> str:
        return self.manifest.digest

    @property
    def size(self) -> int:
        return len(self.manifest.to_bytes()) + sum(map(len, self.blocks.values()))

    def value(self, name: str) -> Any:
        """Deserialize a copy of a specified data block for a trusted owner."""
        part = self.manifest.components[name]
        return decode(self.blocks[part.digest])

    def packages(self) -> tuple[Package, ...]:
        return tuple(Package(p, self.blocks[p.digest]) for p in self.manifest.components.values())

    def write(self, directory: Path | str) -> str:
        """Write a new directory. Publication is a separate operation."""
        root = Path(directory)
        root.mkdir(exist_ok=False)
        for digest, block in sorted(self.blocks.items()):
            with (root / digest).open("xb") as out:
                out.write(block)
        with (root / "manifest.ipom").open("xb") as out:
            out.write(self.manifest.to_bytes())
        return self.digest

    @classmethod
    def load(cls, directory: Path | str, *, expected: str) -> "SystemImage":
        """Verify an externally pinned directory without importing Python from it."""
        root = Path(directory)
        if root.is_symlink() or not root.is_dir():
            raise ValueError("missing or linked image directory")
        manifest = SystemManifest.restore(_read(root / "manifest.ipom"), expected=expected)
        sizes = {p.digest: p.size for p in manifest.components.values()}
        if {file.name for file in root.iterdir()} != set(sizes) | {"manifest.ipom"}:
            raise ValueError("incomplete or unexpected inventory")
        return cls(manifest, {k: _read(root / k, n) for k, n in sizes.items()})

    def session(
        self, owner: str, drivers: Sequence[Provider], *, batch: int = 1
    ) -> Session:
        """Prepare a fresh session with trusted, explicitly registered local code."""
        if drivers is None:
            raise ValueError("explicit driver registry required")
        return self._assemble(owner, drivers, batch, frozenset())

    def _context(self, name: str, version: str, learned: dict | None, kernel: Kernel | RegionalStack) -> RegionContext:
        spec = self.manifest
        part = spec.components[name]
        # A hard dependency on a region grants no access to its private material.
        assets = set()
        for key in part.requires:
            if spec.components[key].kind != "region":
                assets.add(key)
                assets.update(spec.dependencies(key))
        return RegionContext(
            part.region, version, kernel if "kernel" in assets else None,
            self.value(name),
            MappingProxyType({n: self.value(n) for n in sorted(assets - {"kernel"})}),
            Personal.restore(learned["state"]) if learned is not None else None,
        )

    def _teaching_context(
        self, name: str, version: str, learned: dict | None, drivers: Sequence[Provider] = (),
    ) -> RegionContext:
        model = self._kernel(drivers).eval().requires_grad_(False)
        return self._context(name, version, learned, model)

    def _effective(self, personal: dict) -> dict[str, str]:
        static = self.manifest.identities()
        current = static.copy()
        for name in self.manifest.order:
            part = self.manifest.components[name]
            parents = {k: current[k] for k in part.requires if current[k] != static[k]}
            if name in personal or parents:
                current[name] = _digest(encode({
                    "component": static[name], "parents": parents,
                    "personal": _digest(encode(personal[name])) if name in personal else None,
                }))
        return current

    def _assemble(
        self, owner: str, drivers: Sequence[Provider] | None, batch: int, revoked: frozenset[str],
        *, personal: dict | None = None, suspended: frozenset[str] = frozenset(),
    ) -> Session:
        """Construct the authorized subset. Metadata-only sessions cannot execute."""
        spec = self.manifest
        pool = {}
        providers = () if drivers is None else tuple(drivers)
        for driver in providers:
            if type(driver) is LayerStore:
                continue
            if type(driver) is not Driver or driver.key in pool:
                raise ValueError("invalid or duplicated driver")
            pool[driver.key] = driver
        if type(batch) is not int or not 0 < batch <= spec.policy.batch_limit:
            raise ValueError("batch limit exceeded")
        personal = {} if personal is None else personal
        enabled = set()
        roles = {}
        for name in spec.order:
            part = spec.components[name]
            role = part.region
            if role is None or name in suspended:
                continue
            if name in personal:
                role = replace(role, support=role.support + tuple(personal[name]["support"]))
            if revoked.isdisjoint(role.support) and enabled.issuperset(role.requires):
                enabled.add(name)
                roles[name] = role
        activated = [spec.components[n] for n in sorted(enabled)]
        if drivers is not None and any(part.implementation not in pool for part in activated):
            raise ValueError("an implementation was not registered")
        session = Session(owner, spec.ports, batch=batch, capacity=spec.policy.capacity)
        for source in sorted({s for role in roles.values() for s in role.support}):
            session.cite(source)

        def inactive(*args):
            raise RuntimeError("metadata view")

        if drivers is not None:
            kernel = self._kernel(providers).eval().requires_grad_(False)

        def ordered(*args):
            raise Conflict("the acquired program requires an explicit binding")

        identities = self._effective(personal)
        for name in spec.order:
            part = spec.components[name]
            if name not in enabled:
                continue
            effective = replace(roles[name], version=identities[name])
            if drivers is None:
                session.install(effective, inactive)
                continue
            if name in personal and personal[name]["rule"] == _RULE:
                session.install(effective, ordered)
                continue
            driver = pool[part.implementation]
            context = self._context(name, identities[name], personal.get(name), kernel)
            session.install(effective, driver.build(context))
        return session
