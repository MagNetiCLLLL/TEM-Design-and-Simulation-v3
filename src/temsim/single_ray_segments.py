"""Private exact work retained by one serial single-electron worker."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
import json


def signature(*parts):
    return sha256(json.dumps(parts, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).digest()


@dataclass
class Segments:
    # A single entry per stage bounds memory independently of the number of
    # launches. The editor checkpoint includes the private captured runtime.
    snapshot_key: bytes | None = None
    restore_editor: object = None
    input_identity: object = None
    field_identity: str | None = None
    runtime: object = None
    magnetic_capture: tuple | None = None
    plans: dict = field(default_factory=dict)
    gun_key: bytes | None = None
    gun: object = None
    checkpoints: dict = field(default_factory=dict)
    illumination_key: bytes | None = None
    illumination: object = None
    incident_key: bytes | None = None
    incident: object = None
    projector_key: bytes | None = None
    projector: object = None


_active = ContextVar("single_ray_segments", default=None)


@contextmanager
def segment_session():
    """Scope large field tables and restart checkpoints to the worker lifetime."""
    token = _active.set(Segments())
    try:
        yield
    finally:
        _active.reset(token)


def current():
    return _active.get()
