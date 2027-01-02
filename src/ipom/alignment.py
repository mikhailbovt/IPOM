"""Two directed measurement maps with separate, externally grounded acceptance data."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .codec import decode, encode
from .manifest import _digest, _reference, _restore_schema, _schema
from .ports import Schema, _identifier


class Misalignment(ValueError):
    """The observed correspondence does not meet its public calibration limits."""


@dataclass(frozen=True)
class Alignment:
    source: Schema
    destination: Schema
    evidence: str
    observations: str
    calibration_count: int
    validation_count: int
    max_condition: float
    tolerance: float
    condition: float
    calibration_error: float
    validation_error: float

    def __post_init__(self) -> None:
        _pair(self.source, self.destination)
        _identifier(self.evidence)
        _reference(self.observations)
        _limits(self.tolerance, self.max_condition)
        for n in (self.calibration_count, self.validation_count):
            if type(n) is not int or n <= self.source.width:
                raise Misalignment("each split must span the affine coordinates")
        for error in (self.calibration_error, self.validation_error):
            if type(error) is not float or not 0 <= error <= self.tolerance:
                raise Misalignment("prediction failed the absolute calibration tolerance")
        if type(self.condition) is not float or not 1 <= self.condition <= self.max_condition:
            raise Misalignment("ill-conditioned calibration or anchor design")


def _pair(source, destination):
    if (
        type(source) is not Schema or type(destination) is not Schema
        or source == destination or source.width != destination.width
        or source.dtype != destination.dtype
    ):
        raise ValueError("two distinct schemas of matching width and precision are required")


def _limits(tolerance, max_condition):
    if (
        type(tolerance) is not float or not math.isfinite(tolerance) or tolerance < 0
        or type(max_condition) is not float or not math.isfinite(max_condition) or max_condition < 1
    ):
        raise ValueError("invalid limits")


def _rows(x, schema):
    if (
        type(x) is not Tensor or x.device.type != "cpu" or x.ndim != 2
        or not x.numel() or x.layout != torch.strided
    ):
        raise ValueError("expected a nonempty CPU observation matrix")
    schema.check(x, len(x), torch.device("cpu"))


def _augment(x):
    return torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)


def _mapping(x, y):
    q, r = torch.linalg.qr(_augment(x), mode="reduced")
    return torch.linalg.solve_triangular(r, q.mT @ y, upper=True).contiguous()


def _condition(x):
    values = torch.linalg.svdvals(x)
    if float(values[-1]) <= float(values[0]) * torch.finfo(x.dtype).eps * max(x.shape):
        raise Misalignment("the observations do not span the interface")
    result = float(values[0] / values[-1])
    if not math.isfinite(result):
        raise Misalignment("non-finite condition")
    return result


def _check_matrix(x, schema):
    _rows(x, schema)
    if len(x) != schema.width + 1:
        raise ValueError("missing affine coefficients")


class PairedBridge:
    """Bidirectional affine estimates. A round trip cannot approve this bridge.

    Fit and validation each need paired independent measurements in both frames.
    The caller establishes physical pairing, provenance and independence. The
    runtime also checks exact row overlap to prevent accidental reuse.
    """

    def __init__(self, report: Alignment, forward: Tensor, backward: Tensor):
        if type(report) is not Alignment:
            raise ValueError("missing calibration report")
        for m in (forward, backward):
            _check_matrix(m, report.source)
            if _condition(m[:-1]) > report.max_condition:
                raise Misalignment("unstable measurement map")
        self._report = report
        self._forward = forward.detach().contiguous().clone()
        self._backward = backward.detach().contiguous().clone()

    @property
    def report(self) -> Alignment:
        return self._report

    @classmethod
    @torch.no_grad()
    def fit(
        cls, source: Schema, destination: Schema, x: Tensor, y: Tensor, *,
        anchors: tuple[Tensor, Tensor], evidence: str, tolerance: float, max_condition: float,
    ) -> "PairedBridge":
        """Fit both directions using only x and y. Require new anchors for admission."""
        _pair(source, destination)
        _limits(tolerance, max_condition)
        _identifier(evidence)
        if type(anchors) is not tuple or len(anchors) != 2:
            raise ValueError("supply a pair of held-out matrices")
        a, b = anchors
        for data, other, schema in ((x, a, source), (y, b, destination)):
            _rows(data, schema)
            _rows(other, schema)
            if min(len(data), len(other)) <= source.width:
                raise Misalignment("too few independent measurements")
            joined = torch.cat((data, other))
            if torch.unique(joined, dim=0).size(0) != len(joined):
                raise Misalignment("duplicate measurement or reused anchor")
        if len(x) != len(y) or len(a) != len(b):
            raise ValueError("pairing must be one to one")

        condition = max(_condition(_augment(t)) for t in (x, y, a, b))
        if condition > max_condition:
            raise Misalignment("ill-conditioned observation or validation set")
        forward, backward = _mapping(x, y), _mapping(y, x)

        def error(left, right):
            first = float((_augment(left) @ forward - right).abs().max())
            second = float((_augment(right) @ backward - left).abs().max())
            if not math.isfinite(first) or not math.isfinite(second):
                raise Misalignment("non-finite prediction")
            return max(first, second)

        observations = _digest(encode({
            "source": _schema(source), "destination": _schema(destination),
            "fit": [x, y], "validate": [a, b], "evidence": evidence,
        }))
        report = Alignment(
            source, destination, evidence, observations, len(x), len(a), max_condition, tolerance,
            condition, error(x, y), error(a, b),
        )
        return cls(report, forward, backward)

    def __call__(self, x: Tensor, *, source: Schema, destination: Schema) -> Tensor:
        """Transform a matrix of measurements. The declared direction is mandatory."""
        _pair(source, destination)
        _rows(x, source)
        if source == self.report.source and destination == self.report.destination:
            coefficients = self._forward
        elif source == self.report.destination and destination == self.report.source:
            coefficients = self._backward
        else:
            raise ValueError("wrong measurement boundary")
        y = _augment(x) @ coefficients
        destination.check(y, len(y), x.device)
        return y

    def to_bytes(self) -> bytes:
        config = self.report
        return encode({
            "profile": "paired-affine-v1", "source": _schema(config.source),
            "destination": _schema(config.destination), "evidence": config.evidence,
            "observations": config.observations, "calibration_count": config.calibration_count,
            "validation_count": config.validation_count, "max_condition": config.max_condition,
            "tolerance": config.tolerance, "condition": config.condition,
            "calibration_error": config.calibration_error, "validation_error": config.validation_error,
            "forward": self._forward, "backward": self._backward,
        })

    @property
    def digest(self) -> str:
        return _digest(self.to_bytes())

    @classmethod
    def restore(cls, raw: bytes, *, expected: str) -> "PairedBridge":
        """Load a trusted, pinned bridge. Retain original pairs separately for revalidation."""
        _reference(expected)
        if type(raw) is not bytes or _digest(raw) != expected:
            raise ValueError("unrecognized measurement map")
        data = decode(raw)
        try:
            if type(data) is not dict or data.pop("profile") != "paired-affine-v1":
                raise ValueError("wrong measurement representation")
            forward, backward = data.pop("forward"), data.pop("backward")
            data["source"] = _restore_schema(data["source"])
            data["destination"] = _restore_schema(data["destination"])
            result = cls(Alignment(**data), forward, backward)
            if raw != result.to_bytes():
                raise ValueError("noncanonical measurement map")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("incomplete calibration") from exc
        return result
