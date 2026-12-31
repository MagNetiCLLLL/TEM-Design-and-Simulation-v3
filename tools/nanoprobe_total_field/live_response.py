"""Session-only current interpolation for the live diagram. Never count particles here."""
from __future__ import annotations

import numpy as np

from temsim.fem.illumination import LENSES, read_lenses, set_lenses
from temsim.fem.normal_default import PROBE_TRIMS

# Maximum component discrepancy on independent check traces, in mm.
# Use a tighter bound at the incident-to-projector handoff.
PATH_MM = 5.e-5        # 50 nm in the column or projector
SPECIMEN_MM = 5.e-10   # 0.5 pm at the specimen
MAX_BYTES = 256 << 20


def _difference(lo, mid, hi, dtype=np.float32):
    """Store only the changes, retaining the reference coordinates and native dtypes."""
    plus = hi.astype(np.float64) - mid
    minus = lo.astype(np.float64) - mid
    return ((plus-minus)*.5).astype(dtype), ((plus+minus)*.5).astype(dtype)


def _evaluate(mid, coefficients, fraction):
    if coefficients is None:
        return mid
    fraction = coefficients[0].dtype.type(fraction)
    change = coefficients[-1] * fraction
    for component in reversed(coefficients[:-1]):
        change += component
        change *= fraction
    return mid + change


def _refine(outer, inner):
    """Fit the odd and even parts separately at normalized distances 1 and 1/2."""
    if outer is None:
        return None
    odd, even = outer
    cubic = (odd - 2*inner[0]) * (4./3.)
    quartic = (even - 4*inner[1]) * (4./3.)
    return odd - cubic, even - quartic, cubic, quartic


def _matches(predicted, actual, *, gain=1.):
    for key in ("upstream", "xy_mm"):
        delta = predicted[key] - actual[key]
        if not np.max(np.abs(delta)) <= PATH_MM/gain:
            return False
        if not np.max(np.abs(delta[:, -1 if key == "upstream" else 0])) <= SPECIMEN_MM/gain:
            return False
    # Transverse position in m, direction slopes in rad. Reuse this state
    # only after checking the angular components as well as the diagram.
    error = np.abs(predicted["exit_state"] - actual["exit_state"])
    return np.max(error[:, :2]) <= SPECIMEN_MM * 1.e-3/gain and np.max(error[:, 2:]) <= 1.e-7/gain


class LiveResponse:
    """Interpolate one drive at a time. A separately edited projector is retraced."""

    def __init__(self, session, reference):
        self.session = session
        self.reference = reference
        self.up = session.plan["current_A"].copy()
        self.down = session.amps.copy()
        self.lenses = read_lenses(self.up)
        self.trims = {label: k for k, label in PROBE_TRIMS.items() if k in self.up}
        self.values = self.lenses | {label: self.up[k] for label, k in self.trims.items()} | self.down
        self.tables = {}
        self.checked = set()
        self.field_trace = False
        self.fields = None
        self.used = 0

    def _setting(self, name, value):
        up, down = self.up, self.down
        if name in self.lenses:
            up = set_lenses(up, {name: value})
        elif name in self.trims:
            up = up | {self.trims[name]: value}
        if name in down:  # Includes the downstream side of the same OL supply.
            down = down | {name: value}
        return up, down

    def _eligible(self, data):
        base = self.reference
        return (np.array_equal(base["source_ids"], data["source_ids"])
                and np.array_equal(base["z_mm"], data["z_mm"])
                and data["hit"].all() and np.array_equal(base["hit"], data["hit"])
                and np.isfinite(data["exit_state"]).all()
                and np.isfinite(data["upstream"]).all() and np.isfinite(data["xy_mm"]).all())

    def _paths(self, table, fraction):
        _, before, after, state = table
        base = self.reference
        return dict(base, upstream=_evaluate(base["upstream"], before, fraction),
                    exit_state=_evaluate(base["exit_state"], state, fraction),
                    xy_mm=_evaluate(base["xy_mm"], after, fraction))

    def enable_fields(self):
        """Snapshot the verified working point before the first edit."""
        from tools.nanoprobe_total_field.live_fields import DisplayFields
        try:
            self.fields = DisplayFields(self.session, self)
        except MemoryError:
            self.fields = None

    @property
    def prepared(self):
        """Names with a validated field response or an independent path fit."""
        return self.tables.keys() | (self.fields.valid if self.fields is not None else set())

    def attach_verified_column(self, session):
        """Adopt the verified reference object so reset packets remain exact."""
        self.session = self.fields.session = session
        self.reference = session.reference
        try:
            self.fields.attach_column(session.bundle)
        except MemoryError:
            self.fields = None
            self.checked.intersection_update(self.tables)

    def _sample(self, name, stop):
        """Interpolate *fields* for compact live packets, even near the capture.

        At fixed geometry the magnetic response is linear. Form its slope
        from the negative endpoint and the capture. Check the opposite
        endpoint against an independently assembled field and a numerical
        trace of every displayed electron. A nonlinear trajectory polynomial
        is unnecessary when we integrate each requested current directly.
        """
        centre = self.values[name]
        radius = max(abs(centre)*.01, .001)
        if name == "OL":
            radius = min(radius, abs(centre)*.25)
        s, fields = self.session, self.fields
        fields.discard(name)
        if not radius or not np.isfinite(centre):
            return None
        up, down = self._setting(name, centre-radius)
        # The negative endpoint is a field sample only. No transport is
        # needed there, even if this drive would intercept the beam.
        if up != self.up:
            s.last = self.up, s.original
            s.bundle.prepare_field(up, stop)
        if down != self.down:
            s.relay.parts.clear()
            s.relay.update(down, stop)
        if stop():
            raise InterruptedError
        fields.capture(name, (centre-radius)-centre)
        if name not in fields.basis:
            return None
        return self._setting(name, centre+radius)

    def _check_pair(self, names, stop):
        """Project two independent column tests in one vectorized batch.

        Each drive has its own signed field, direct column solve and
        interpolated column solve. All four sets of 16 specimen states use
        exactly the captured downstream field. OL can never enter this path.
        """
        bank, session = self.fields, self.session
        beams = []
        try:
            for name in names:
                if stop():
                    raise InterruptedError
                args = self._sample(name, stop)
                if args is None:
                    return
                direct = session.column(args[0], stop)
                candidate = bank.trace(*args, stop, checking=name, column_only=True)
                if candidate is None:
                    return
                beams.extend((direct, candidate))

            # Never use the residual projector settings of the previous
            # single-drive check. This bank has a dedicated captured buffer.
            bank._projector(((), (), ()), stop)
            states = np.concatenate([beam[0] for beam in beams])
            states[:, :2] *= 1000.
            energies = np.concatenate([beam[1] for beam in beams])
            if stop():
                raise InterruptedError
            result = bank.tracer.trace(states, energies, keep=len(states))
            if stop():
                raise InterruptedError
            packets = []
            for i, (end, _, paths) in enumerate(beams):
                part = slice(i*len(end), (i+1)*len(end))
                packets.append(dict(source_ids=session.ids, exit_state=end, upstream=paths,
                                    z_mm=result.z_mm, hit=result.hit[part], xy_mm=result.xy_mm[part]))
            for name, truth, other in zip(names, packets[::2], packets[1::2], strict=True):
                if self._eligible(truth) and self._eligible(other) and _matches(other, truth):
                    bank.validate(name, other, truth)
                    self.checked.add(name)
        finally:
            for name in names:
                if name not in bank.valid:
                    bank.discard(name)

    def _direct_endpoint(self, name, args, stop):
        s, fields = self.session, self.fields
        if args[0] != self.up or not fields.relay.cuts:
            return s.trace(*args, superseded=stop)
        terms = fields.factors(*args, checking=name)
        if terms is None:
            return s.trace(*args, superseded=stop)
        # Only a projector check with the original beam may resume from
        # the capture. OL always uses an independently solved incident beam.
        s.relay.parts.clear()
        s.relay.update(args[1], stop)
        if stop():
            raise InterruptedError
        end, energy, paths = s.original
        states = end.copy()
        states[:, :2] *= 1000.
        direct = (s.base, fields.fields[1].reference, fields.fields[2].reference)
        xy, hit = fields.relay.trace(states, energy, terms, True, None, direct=direct)
        if stop():
            raise InterruptedError
        return dict(source_ids=s.ids, exit_state=end, upstream=paths, hit=hit,
                    z_mm=s.base.z[s.base.obs], xy_mm=xy)

    def _field_fit(self, name, stop):
        s, fields = self.session, self.fields
        try:
            args = self._sample(name, stop)
            if args is None:
                return False
            truth = self._direct_endpoint(name, args, stop)
            if not self._eligible(truth):
                return False
            other = fields.trace(*args, stop, checking=name)
            if other is None or not self._eligible(other) or not _matches(other, truth):
                return False
            fields.validate(name, other, truth)
            return True
        finally:
            if name not in fields.valid:
                fields.discard(name)

    def _fit(self, name, stop):
        base = self.reference
        centre = self.values[name]
        # Try the default range. Halve it on loss, clipping or excessive
        # error. Valid midpoint checks can become the next endpoints.
        radius = max(abs(centre)*.01, .001)
        if name == "OL":
            radius = min(radius, abs(centre)*.25)

        def sample(factor):
            if stop():
                raise InterruptedError
            args = self._setting(name, centre + radius*factor)
            fields = self.fields
            packet = None
            if fields is not None and name in fields.valid:
                packet = fields.trace(*args, stop)
            if packet is None:
                if fields is not None and factor == -1. and name not in fields.valid:
                    # Do not derive a field from a cached handoff if a newer
                    # interrupted trace changed the numerical scratch arrays.
                    self.session.last = self.up, self.session.original
                packet = self.session.trace(*args, superseded=stop)
            if not self._eligible(packet):
                raise ValueError("Changed display population")
            if fields is not None and name not in fields.valid:
                # The first endpoint supplies the field increment. Require
                # the opposite endpoint to reproduce independent transport
                # before using that increment anywhere else.
                if factor == -1.:
                    fields.discard(name)
                    fields.capture(name, (centre-radius)-centre)
                elif factor == 1. and name in fields.basis:
                    other = fields.trace(*args, stop, checking=name)
                    if other is not None and self._eligible(other) and _matches(other, packet):
                        fields.validate(name, other, packet)
                    else:
                        fields.discard(name)
            return packet

        def terms(lo, hi):
            before = state = None
            if name in self.lenses or name in self.trims:
                before = _difference(lo["upstream"], base["upstream"], hi["upstream"])
                state = _difference(lo["exit_state"], base["exit_state"], hi["exit_state"], np.float64)
            after = _difference(lo["xy_mm"], base["xy_mm"], hi["xy_mm"])
            return before, after, state

        outer = None
        for _ in range(5):
            try:
                if outer is None:
                    outer = terms(sample(-1.), sample(1.))
                halves = sample(-.5), sample(.5)
                table = (radius, *outer)
                if all(_matches(self._paths(table, f), test) for f, test in zip((-.5, .5), halves)):
                    return table
                inner = terms(*halves)
                # Strongly nonlinear controls such as OL can need two more
                # terms. The old checks now fit the curve, so test new points.
                refined = (radius, *map(_refine, outer, inner))
                if all(_matches(self._paths(refined, f), sample(f)) for f in (-.75, .75, -.25, .25)):
                    return refined
                outer = inner
            except (ValueError, ArithmeticError):
                outer = None
            radius *= .5
        return None

    def prepare(self, names, stop):
        """Run only in idle time. An edit takes precedence over the next field or RK step."""
        names = tuple(dict.fromkeys(names))
        paired = set()
        for index, name in enumerate(names):
            if name in self.checked or name not in self.values:
                continue
            if stop():
                return False
            try:
                if not self._eligible(self.reference):
                    return True
                if self.fields is not None:
                    if (name not in self.down and name not in paired
                            and len(self.reference["source_ids"]) == 16):
                        partner = next((k for k in names[index+1:] if k in self.values
                                        and k not in self.down and k not in self.checked
                                        and k not in paired), None)
                        if partner is not None:
                            paired.update((name, partner))
                            try:
                                self._check_pair((name, partner), stop)
                            except (ValueError, ArithmeticError, MemoryError):
                                pass  # Retry each channel independently below.
                            if name in self.checked:
                                continue
                    try:
                        if self._field_fit(name, stop):
                            self.checked.add(name)
                            continue
                    except (ValueError, ArithmeticError):
                        pass  # Try shrinking the range with direct trajectory samples.
                table = self._fit(name, stop)
                if table is not None:
                    size = sum(a.nbytes for pair in table[1:] if pair for a in pair)
                    if self.used+size <= MAX_BYTES:
                        self.tables[name] = table
                        self.used += size
            except InterruptedError:
                return False
            except (ValueError, ArithmeticError, KeyError, MemoryError):
                pass  # An unsupported range must remain available through exact transport.
            self.checked.add(name)
        return True

    def lookup(self, up, down, superseded=None):
        self.field_trace = False
        if self.down.keys() != down.keys() or self.up.keys() != up.keys():
            return None
        if up == self.up and down == self.down:
            return self.reference
        # Mixed drives must be combined in field space, not by adding
        # separate ray displacements. Prefer a checked local curve only
        # for a single drive.
        if self.fields is not None:
            result = self._single(up, down, superseded, allow_mixed=False)
            if result is not None:
                return result
            try:
                packet = self.fields.trace(up, down, superseded, interactive=True)
                self.field_trace = packet is not None
                return packet
            except (ValueError, ArithmeticError, MemoryError):
                return None
        return self._single(up, down, superseded, allow_mixed=True)

    def _single(self, up, down, superseded, *, allow_mixed):
        for name, table in self.tables.items():
            if name in self.down:
                value = down[name]
            elif name in self.trims:
                value = up[self.trims[name]]
            else:
                value = next(v for k, v in up.items() if k.partition("/")[0] == LENSES[name])
            delta = value - self.values[name]
            if not 0 < abs(delta) <= table[0]:
                continue
            # Match every incident winding and both sides of the shared OL.
            # Never add separate responses. If the user also changed the
            # projector, propagate all exit states through its actual fields.
            expected_up, expected_down = self._setting(name, value)
            if expected_up != up or expected_down.get("OL") != down.get("OL"):
                continue
            fraction = delta/table[0]
            if expected_down != down:
                if not allow_mixed or table[3] is None:
                    continue
                base = self.reference
                beam = (_evaluate(base["exit_state"], table[3], fraction),
                        self.session.original[1], _evaluate(base["upstream"], table[1], fraction))
                try:
                    packet = self.session.project(beam, down, superseded)
                except (ValueError, ArithmeticError):
                    # A marginal handoff can cross the entrance boundary.
                    # Retry the whole column numerically before giving up.
                    return None
                return packet if self._eligible(packet) else None
            data = self._paths(table, fraction)
            x, y = data["xy_mm"][:, -1].T
            if self.session.base.geometry.active(x, y).all():
                return data
        return None
