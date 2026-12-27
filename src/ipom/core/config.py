"""Shape and routing declarations for the IPOM kernel."""

from dataclasses import asdict, dataclass

from torch import nn


@dataclass(frozen=True)
class Edge:
    """A directed port. Edges with the same channel share a projection."""

    source: str
    target: str
    channel: str


@dataclass(frozen=True)
class CoreConfig:
    """Static kernel dimensions and the ordered graph used by its state tensors."""

    width: int = 32
    ffn_width: int = 64
    rank: int = 8
    stream_layers: int = 2
    workspace_width: int = 16
    vocab_size: int = 64
    regional_block: int = 32
    region_names: tuple[str, ...] = ("common", "code", "science", "visual")
    edges: tuple[Edge, ...] = (
        Edge("common", "code", "context"),
        Edge("code", "common", "result"),
        Edge("common", "science", "context"),
        Edge("science", "common", "result"),
        Edge("common", "visual", "context"),
        Edge("visual", "common", "result"),
    )
    norm_epsilon: float = 1e-5

    def __post_init__(self) -> None:
        for name in (
            "width",
            "ffn_width",
            "rank",
            "stream_layers",
            "workspace_width",
            "vocab_size",
            "regional_block",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.rank > self.width:
            raise ValueError("rank must not exceed width")
        if type(self.region_names) is not tuple or not self.region_names:
            raise ValueError("region_names must be a nonempty tuple")
        if any(
            type(name) is not str or not name.isidentifier() or name.startswith("_")
            for name in self.region_names
        ):
            raise ValueError("region names must be public Python identifiers")
        if len(set(self.region_names)) != len(self.region_names):
            raise ValueError("region names must be unique")
        if any(hasattr(nn.ModuleDict(), name) for name in self.region_names):
            raise ValueError("region names must not collide with module container attributes")
        if "common" not in self.region_names:
            raise ValueError("a common region is required for event ingress")
        if type(self.edges) is not tuple or any(type(edge) is not Edge for edge in self.edges):
            raise ValueError("edges must be an explicit tuple of Edge declarations")
        for edge in self.edges:
            if any(type(value) is not str for value in (edge.source, edge.target, edge.channel)):
                raise ValueError("edge fields must be strings")
            if edge.source not in self.region_names or edge.target not in self.region_names:
                raise ValueError("edge endpoint is not a declared region")
            if (
                not isinstance(edge.channel, str)
                or not edge.channel.isidentifier()
                or edge.channel.startswith("_")
            ):
                raise ValueError("channel names must be public Python identifiers")
        if len(set(self.edges)) != len(self.edges):
            raise ValueError("duplicate edges are not allowed")
        if type(self.norm_epsilon) is not float or not 0 < self.norm_epsilon < 1:
            raise ValueError("norm_epsilon must be a finite float in (0, 1)")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["region_names"] = list(self.region_names)
        result["edges"] = [asdict(edge) for edge in self.edges]
        return result

    @classmethod
    def from_dict(cls, value: dict) -> "CoreConfig":
        expected = set(cls.__dataclass_fields__)
        if type(value) is not dict or set(value) != expected:
            raise ValueError("core config requires exactly the declared fields")
        if type(value["region_names"]) is not list or type(value["edges"]) is not list:
            raise ValueError("region_names and edges must be lists")
        edges = []
        for edge in value["edges"]:
            if type(edge) is not dict or set(edge) != {"source", "target", "channel"}:
                raise ValueError("malformed typed edge")
            edges.append(Edge(**edge))
        return cls(**{**value, "region_names": tuple(value["region_names"]), "edges": tuple(edges)})
