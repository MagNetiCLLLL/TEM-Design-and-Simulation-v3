"""Resume an open projection only at a bitwise identical RK observation plane."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from zipfile import BadZipFile

import numpy as np
from scipy.constants import c

from .projector_session import session_file
from .projector_transport import ProjectorTransport, ProjectionPaths, REST_EV, _trace


class RetryFullTrace(Exception):
    """The final population may have changed, so all its moments must be recomputed."""


def _add(digest, *arrays):
    for array in arrays:
        a = np.ascontiguousarray(array)
        digest.update(str((a.dtype.str, a.shape)).encode())
        digest.update(a)


def prepare(tracer, states, energy, weights, ids, windows, saved, sums, batch):
    """Keep only four canonical states per ray, display coordinates and ordered moments."""
    n = len(states)
    if (not windows or ids is None or not 0 < n <= 150000 or len(saved) > min(n, 128)
            or type(tracer) is not ProjectorTransport or tracer.cs_index != -1 or tracer.hexes is None
            or states.shape != (n, 4) or states.dtype != np.float64 or ids.shape != (n,)
            or not np.isfinite(states).all() or not np.isfinite(energy).all() or np.any(energy <= 0)
            or np.any(np.hypot(states[:, 0], states[:, 1]) > tracer.radii[0])):
        return None
    z = tracer.z[tracer.obs]
    # Leave space for the non-local cubic spline tails. This only selects
    # candidate cuts. Every actual coefficient up to each cut is checked.
    margin = 600.*np.diff(tracer.field_samples[0])[0]
    planes = [windows[k][0]-margin for k in ("DL", "IL", "P1", "P2") if k in windows]
    cuts = np.unique(np.searchsorted(z, planes))
    cuts = cuts[(cuts > 0) & (cuts < len(z)-1)]
    if not len(cuts) or tracer.obs[0] != 0 or tracer.obs[-1] != len(tracer.z)-1:
        return None
    digest = sha256()
    _add(digest, ids, states, energy, weights, tracer.z, tracer.obs, tracer.owners, tracer.radii,
         [tracer.dr, tracer.sample_bz_t], cuts, [batch, len(saved)])
    file = session_file(("projector-prefix-v1", digest.hexdigest()))
    if file is None:
        return None
    path = file.with_name("states-"+file.name)
    # Bind the packet itself to this launch and solver, including a copied
    # pair of files accidentally placed under a different session key.
    digest.update(path.name.encode("ascii"))
    signatures = []
    start = 0
    for cut in cuts:
        end = 2*tracer.obs[cut]+1
        _add(digest, tracer.coeff[start:end], tracer.hexes[start:end])
        signatures.append(digest.hexdigest())
        start = end
    return _Prefix(path, tracer, states, energy, cuts, signatures, saved, sums)


def segment(t, initial, factor, a, b, checkpoint):
    """Transport observation indices a through b with the original RK stages.

    At a=0 input uses mechanical slopes. All subsequent segments resume
    directly from canonical states written at the previous segment's end.
    """
    low, high = t.obs[a], t.obs[b]
    return _trace(initial, factor, bool(a), t.z[low:high+1], t.coeff[2*low:], t.dr,
                  t.radii[low:], t.owners[low:], t.obs[a:b+1]-low, len(factor), checkpoint,
                  t.cs_index, t.excitation, t.hexes[2*low:])


class _Prefix:
    def __init__(self, path, tracer, states, energy, cuts, signatures, saved, sums):
        self.path, self.tracer, self.states = path, tracer, states
        self.factors = c*.001/np.sqrt(energy*(energy+2.*REST_EV))
        self.boundaries = np.r_[0, cuts, len(tracer.obs)-1]
        self.signatures = signatures
        self.checkpoints = np.empty((len(cuts), *states.shape))
        self.first = 0
        try:
            payload = path.read_bytes()
            if sha256(payload).hexdigest() != path.with_suffix(".sha256").read_text(encoding="ascii"):
                return
            with np.load(BytesIO(payload), allow_pickle=False) as packet:
                stored = packet["signatures"].tolist()
                count = next((i for i, value in enumerate(signatures) if stored[i] != value), len(cuts))
                if not count:
                    return
                cut = self.boundaries[count]
                old = packet["checkpoints"]
                display, moments = packet["display"], packet["moments"]
            last = cuts[-1]
            for a, b in ((old, self.checkpoints), (display, saved[:, :last]), (moments, sums[:last])):
                if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all():
                    return
            self.checkpoints[:count] = old[:count]
            saved[:, :cut], sums[:cut] = display[:, :cut], moments[:cut]
            self.first = count
            print(f"Verified {len(states)} projector states at {tracer.z[tracer.obs[cut]]:.6f} mm", flush=True)
        except (OSError, KeyError, ValueError, TypeError, IndexError, EOFError, BadZipFile):
            return

    @property
    def offset(self):
        return self.boundaries[self.first]

    def trace(self, part):
        t = self.tracer
        factor = self.factors[part]
        xy = None
        for i in range(self.first, len(self.boundaries)-1):
            a, b = self.boundaries[i:i+2]
            initial = self.checkpoints[i-1, part] if i else self.states[part]
            checkpoint = self.checkpoints[i, part] if i < len(self.checkpoints) else np.empty_like(initial)
            paths, final, lost, end_z = segment(t, initial, factor, a, b, checkpoint)
            if np.any(lost != -1):
                raise RetryFullTrace
            if self.first == len(self.checkpoints):
                xy = paths
            else:
                if xy is None:
                    xy = np.empty((len(factor), len(t.obs)-self.offset, 2))
                xy[:, a-self.offset:b-self.offset+1] = paths
        hit = t.geometry.active(final[:, 0], final[:, 1])
        if not hit.all():
            # Early moments depend on exactly the same final hit mask. No
            # subtraction or reordered accumulation for changed membership.
            raise RetryFullTrace
        return ProjectionPaths(t.z[t.obs[self.offset:]], xy, final, lost, hit, end_z)

    def save(self, saved, sums):
        try:
            buf = BytesIO()
            last = self.boundaries[-2]
            np.savez(buf, signatures=self.signatures, checkpoints=self.checkpoints,
                     display=saved[:, :last], moments=sums[:last])
            payload = buf.getbuffer()
            self.path.write_bytes(payload)
            self.path.with_suffix(".sha256").write_text(sha256(payload).hexdigest(), encoding="ascii")
            # Bound the disposable session independently of the GUI result store.
            others = (p for p in self.path.parent.glob("states-insert-*.npz") if p != self.path)
            for old in sorted(others, key=lambda p: p.stat().st_mtime_ns, reverse=True)[3:]:
                old.unlink(missing_ok=True)
                old.with_suffix(".sha256").unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            pass
