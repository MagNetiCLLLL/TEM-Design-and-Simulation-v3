"""Fast, process-local input comparison without restoring arbitrary object streams."""

from hashlib import sha256
import pickle
from types import MappingProxyType

from temsim import input_io
from temsim.calculation_manifest import capture_external_input_identities
from temsim.instrument_snapshot import _attribute_names, _model_types, _STATE_PRODUCT_NAMES


class _IdentityStream(pickle.Pickler):
    """Hash the live graph once, without JSON encoding every scalar twice.

    No serialized payload is saved or loaded. Model attributes follow the
    snapshot policy, retaining even default-valued fields and graph aliases.
    """
    def __init__(self, sink):
        super().__init__(sink, protocol=5)
        self.models = frozenset(_model_types().values())

    def reducer_override(self, obj):
        cls = type(obj)
        if cls is MappingProxyType:
            return dict, (tuple(obj.items()),)
        if cls in self.models:
            names = _attribute_names(obj)
            if cls.__name__ == "State":
                names = [name for name in names if name not in _STATE_PRODUCT_NAMES]
            # These private names affect which explicit defaults are
            # represented on the wire even when values are identical.
            if hasattr(obj, "_snapshot_explicit_default_fields"):
                names.append("_snapshot_explicit_default_fields")
            # Include the type and complete names to distinguish otherwise
            # identical parameters on different components.
            return dict, (), (cls.__module__, cls.__qualname__, tuple(
                (name, getattr(obj, name)) for name in names))
        return NotImplemented


class _Digest:
    def __init__(self):
        self.content = sha256()

    def write(self, data):
        self.content.update(data)
        return memoryview(data).nbytes


def instrument_input_identity(state, method=None, modes=None, revision=None):
    with input_io.input_scope(state, inherit=False):
        files = [(d.role, d.path, d.sha256, d.available) for d in capture_external_input_identities(state)]
        digest = _Digest()
        try:
            _IdentityStream(digest).dump((state, method, modes, revision, files, input_io.archive_payload(state)))
        except (pickle.PicklingError, TypeError, AttributeError, RecursionError):
            from temsim.instrument_snapshot import capture_instrument_snapshot
            return capture_instrument_snapshot(state).digest, method, modes, revision
        return digest.content.hexdigest()
