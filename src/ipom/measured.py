"""Consult capabilities measured on the same observed stimulus in one live session."""

from collections.abc import Mapping
from weakref import ref

from torch import Tensor

from .exchange import Session
from .learning import Estimate
from .life import Window
from .ports import _names
from .routing import Assignment, Matcher, Shortlist


class MeasuredCatalog:
    """Rank real responses, checking their producer and continued validity on every use.

    The host must supply a meaningful common test, check its semantics and authorize
    the reads. This index gives advice. Include the response addresses as ordinary
    inputs of a decision that must be invalidated along with its evidence.
    """

    def __init__(
        self,
        view: Session | Window,
        probes: tuple[str, ...],
        responses: Mapping[str, str],
        calibration: Estimate | None = None,
    ) -> None:
        session = view._view if isinstance(view, Window) else view
        if not isinstance(session, Session) or session.branch is not None:
            raise ValueError("measure in a real session")
        if type(probes) is not tuple or not probes or not isinstance(responses, Mapping) or not responses:
            raise ValueError("expected probe addresses and one response per producer")
        _names(probes)
        table = dict(responses)
        _names(tuple(table))
        _names(tuple(table.values()))
        versions = session.versions()
        observations = {key: session.explain(key) for key in probes}
        if any(info.origin != "observed" for info in observations.values()):
            raise ValueError("expected direct observations")
        required = frozenset((key, info.revision) for key, info in observations.items())
        schema = session.ports[next(iter(table.values()))].schema
        measured = {}
        descriptors = {}
        for name, key in table.items():
            info = session.explain(key)
            if (
                info.origin != "inferred"
                or info.owner != session.owner
                or info.producer != name
                or (name, versions.get(name)) not in info.mechanisms
                or info.ancestors != required
                or session.ports[key].schema != schema
            ):
                raise ValueError("response does not match producer, probe set or schema")
            measured[key] = info
            descriptors[name] = session.read(key).detach().flatten()
        self._index = Matcher(descriptors, calibration)
        self._measurements = measured
        self._session = ref(session)
        self._check()

    def _check(self) -> None:
        session = self._session()
        if session is None:
            raise RuntimeError("measurement session no longer available")
        try:
            for key, info in self._measurements.items():
                if session.explain(key) is not info:
                    raise RuntimeError("stale response")
        except KeyError as exc:
            raise RuntimeError("missing or withdrawn response") from exc

    @property
    def addresses(self) -> tuple[str, ...]:
        """Measured W addresses, in descriptor order."""
        return tuple(self._measurements)

    @property
    def index_bytes(self) -> int:
        """Resident floating point tensors, excluding workspace and metadata."""
        return self._index.index_bytes

    def select(self, query: Tensor, count: int) -> Shortlist:
        """Return the strongest current responses over the query directions."""
        self._check()
        result = self._index.select(query, count)
        self._check()
        return result

    def assign(self, query: Tensor, *, per_query: int, budget: int) -> Assignment:
        """Allocate a distinct current response to each request."""
        self._check()
        result = self._index.assign(query, per_query=per_query, budget=budget)
        self._check()
        return result
