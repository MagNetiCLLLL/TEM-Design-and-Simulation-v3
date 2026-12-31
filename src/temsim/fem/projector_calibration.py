"""Calibrate the four projector windings with the specimen and objective held fixed.

At a magnetic specimen, the input angular coordinate is electron canonical
transverse momentum divided by reference momentum. A and B below are the
real, co-rotating position blocks in mm and radians. The laboratory position
is the rotated sum A*r + B*u. The first-order axisymmetric model retains the
full axial field profile and does not include off-axis aberrations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from numba import njit
import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import brentq, least_squares

from temsim.physics.fei_tip_transport import REST_EV

_NAMES = ("OL", "DL", "IL", "P1", "P2")


def _interior_zeros(z, values, spline, receiver):
    """Locate simple conjugate roots, counting exact grid-node zeros once."""
    changes = np.flatnonzero(values[1:]*values[:-1] < 0.)
    zeros = list(z[1:-1][values[1:-1] == 0.])
    zeros.extend(brentq(spline, z[i], z[i+1]) for i in changes)
    # The calibrated receiver conjugate can fall just inside the last step
    # due to finite integration accuracy. It is already reported separately.
    return sorted(float(x) for x in zeros if not receiver or x < z[-2])


@dataclass(frozen=True)
class ProjectorTransfer:
    z_mm: np.ndarray
    a: np.ndarray
    b_mm: np.ndarray
    c_per_mm: np.ndarray
    d: np.ndarray
    rotation_rad: np.ndarray
    k0_per_mm: float
    currents_a: dict[str, float]
    energy_ev: float
    cutoff_mrad: float
    limiting_bore: str
    detector: str
    mode: str | None = None
    target: float | None = None
    validation: dict | None = None

    def xy(self, xy_mm, slopes_mrad, *, canonical=False, index=-1):
        """Map (...,2) inputs to (...,2) or (...,n,2) laboratory positions.

        Use canonical=True with wave spatial frequencies scaled by wavelength.
        For mechanical slopes the specimen-field vector potential is included.
        Aperture losses and detector hits are evaluated separately by the caller.
        """
        x, t = np.asarray(xy_mm, dtype=float), np.asarray(slopes_mrad, dtype=float)
        if (x.shape[-1:] != (2,) or t.shape[-1:] != (2,) or
                not np.isfinite(x).all() or not np.isfinite(t).all()):
            raise ValueError("Specify finite transverse pairs in mm and mrad")
        r = x[..., 0]+1j*x[..., 1]
        u = (t[..., 0]+1j*t[..., 1])*1.e-3
        if not canonical:
            u = u-1j*self.k0_per_mm*r
        if np.ndim(self.a[index]):
            r, u = r[..., None], u[..., None]
        xy = (r*self.a[index]+u*self.b_mm[index])*np.exp(1j*self.rotation_rad[index])
        return np.stack((xy.real, xy.imag), axis=-1)

    def intermediate_planes(self):
        """Paraxial specimen conjugates strictly between specimen and receiver.

        In the rotating frame A'=C and B'=D, so the integrated transfer
        supplies both values and slopes for cubic interpolation. B=0 removes
        input-angle dependence and A=0 removes specimen-position dependence.
        Neither criterion uses a minimum in the traced beam envelope.
        """
        z = self.z_mm
        a = CubicHermiteSpline(z, self.a, self.c_per_mm)
        b = CubicHermiteSpline(z, self.b_mm, self.d)
        passed = (self.validation or {}).get("status") == "PASS"
        images = _interior_zeros(z, self.b_mm, b, passed and self.mode == "imaging")
        diffraction = _interior_zeros(z, self.a, a, passed and self.mode == "diffraction")
        return dict(images=[dict(z_mm=x, a=float(a(x))) for x in images],
                    diffraction=[dict(z_mm=x, b_mm=float(b(x))) for x in diffraction])

    def report(self):
        """Return JSON-compatible calibration and receiver-plane measurements."""
        return dict(schema="fem-projector-calibration-v1", mode=self.mode, detector=self.detector,
                    target=self.target, currents_a=self.currents_a, energy_ev=self.energy_ev,
                    sample_z_mm=float(self.z_mm[0]), detector_z_mm=float(self.z_mm[-1]),
                    a=float(self.a[-1]), b_mm=float(self.b_mm[-1]),
                    rotation_rad=float(self.rotation_rad[-1]), k0_per_mm=self.k0_per_mm,
                    magnification=abs(float(self.a[-1])) if self.mode == "imaging" else None,
                    camera_length_mm=abs(float(self.b_mm[-1])) if self.mode == "diffraction" else None,
                    cutoff_mrad=self.cutoff_mrad, limiting_bore=self.limiting_bore,
                    validation=self.validation, intermediate_planes=self.intermediate_planes(),
                    scope="First-order canonical Larmor transport. Cutoff is the on-axis bore limit "
                          "before the active detector. Excitations are simulation settings only.")


@njit(cache=True)
def _integrate(h, left, right, power, path):
    """Symplectic fourth-order commutator-free Magnus step with two Gauss nodes.

    Each exponential is a constant-strength rotation (or its hyperbolic
    continuation). Tiny arguments use the even Taylor polynomials throughout.
    """
    a, b, c1, d = 1., 0., 0., 1.
    for j in range(len(h)):
        w = .5*h[j]
        for p in (power*left[j], power*right[j]):
            t = p*w*w
            if abs(t) > .01:
                raise ValueError("Under-resolved projector phase advance")
            cs = 1.-t*(.5-t*(1/24-t*(1/720-t*(1/40320-t/3628800))))
            sn = w*(1.-t*(1/6-t*(1/120-t*(1/5040-t*(1/362880-t/39916800)))))
            a, b, c1, d = cs*a+sn*c1, cs*b+sn*d, cs*c1-p*sn*a, cs*d-p*sn*b
        if len(path):
            path[j, 0], path[j, 1], path[j, 2], path[j, 3] = a, b, c1, d
    return a, b, c1, d


def resolve_window_edges(grid, field):
    """Resolve the hard cut of a shared return before squaring or integrating B.

    Installed nonlinear lenses can have substantial cross-talk at the end of
    a window. Halving the *field* pitch alone leaves that discontinuity in a
    single step. Subdivide the surrounding spline intervals in both solvers.
    """
    edges = getattr(field, "edge_positions_mm", ())
    if not len(edges):
        return grid
    h = field.z_mm[1] - field.z_mm[0]
    mid = .5*(grid[1:] + grid[:-1])
    near = np.zeros(len(mid), dtype=bool)
    for edge in edges:
        near |= abs(mid-edge) <= 12*h
    local = grid[:-1][near,None] + np.diff(grid)[near,None]*(np.arange(1,17)/17.)
    return np.unique(np.r_[grid,local.ravel()])


def _nodes(field, geometry, energy_ev, *, refine=False, sa_plane=False):
    z = np.asarray(field.z_mm, dtype=float)
    fixed = hasattr(field, "bz_t")
    basis = np.asarray(field.bz_t[:,None] if fixed else field.bz_t_per_a, dtype=float)
    if (field.names != _NAMES or z.ndim != 1 or len(z) < 3 or np.any(np.diff(z) <= 0.)
            or basis.shape != (len(z), 1 if fixed else 5) or not np.isfinite(basis).all() or not np.isfinite(z).all()
            or abs(z[0]-geometry.sample_z_mm) > 1.e-9 or abs(z[-1]-geometry.detector_z_mm) > 1.e-9
            or not math.isfinite(energy_ev) or energy_ev <= 0):
        raise ValueError("Projector field, sample, detector or beam energy mismatch")
    scale = 1.e-3*c/(2.*math.sqrt(energy_ev*(energy_ev+2*REST_EV)))
    spline = CubicSpline(z, basis*scale, axis=0)
    grid = np.unique(np.r_[z, geometry.boundaries_mm])
    grid = resolve_window_edges(grid,field)
    if sa_plane:
        # A specimen-referred integration error in B shifts a highly magnified
        # intermediate image by A² times that error. Resolve the powered OL
        # and cartridge on a finer axial grid without moving any plate face.
        local = grid[:-1] < geometry.sample_z_mm + 40.
        extra = grid[:-1][local, None] + np.diff(grid)[local, None]*np.arange(1, 4)/4.
        grid = np.unique(np.r_[grid, extra.ravel()])
    if refine:
        grid = np.unique(np.r_[grid, .5*(grid[:-1]+grid[1:])])
    mid, h = .5*(grid[:-1]+grid[1:]), np.diff(grid)
    return grid, h, spline(mid-h*math.sqrt(3)/6), spline(mid+h*math.sqrt(3)/6), basis[0]*scale


def _strength(u, v):
    p, q = u*u, v*v
    correction = (p-q)*(math.sqrt(3)/3)
    return .5*(p+q)+correction, .5*(p+q)-correction


def _path(nodes, amps):
    z, h, u, v, initial = nodes
    left, right = u @ amps, v @ amps
    history = np.empty((len(z), 4))
    history[0] = [1., 0., 0., 1.]
    _integrate(h, *_strength(left, right), 1., history[1:])
    rotation = np.r_[0., np.cumsum(.5*(left+right)*h)]
    return history, rotation, float(initial @ amps)


def _result(nodes, geometry, amps, energy_ev, **details):
    z = nodes[0]
    history, rotation, k0 = _path(nodes, np.ones(1) if nodes[2].shape[1]==1 else amps)
    radii = geometry.radii_mm(z)
    opening = np.maximum(abs(history[:-1, 1]), abs(history[1:, 1]))/radii
    index = int(np.argmax(opening))
    centre = .5*(z[index]+z[index+1])
    key = next(k for lo, hi, r, k in geometry.stops if lo <= centre <= hi and r == radii[index])
    currents = dict(zip(_NAMES, map(float, amps), strict=True))
    return ProjectorTransfer(z, *history.T, rotation, k0, currents, float(energy_ev),
                             1000./float(opening[index]), key, geometry.detector, **details)


def transport(field, geometry, currents_a, *, energy_ev=300000.):
    """Re-evaluate the same signed currents at the actual energy. No refit."""
    if (not isinstance(currents_a, dict) or set(currents_a) != set(_NAMES)
            or not all(math.isfinite(v) for v in currents_a.values())):
        raise ValueError("Supply all five signed lens currents")
    amps = np.array([currents_a[name] for name in _NAMES], dtype=float)
    if hasattr(field,"bz_t"):
        field.require_currents(amps)
    return _result(_nodes(field, geometry, energy_ev), geometry, amps, energy_ev)


def _basis_tables(nodes, field, ol_a, phase_pi=1.5):
    """Tabulate exact thick-segment maps for fast, reversible branch search.

    Only the seed search uses these interpolants. Final correction, validation
    and all displayed trajectories integrate the sum of the five fields.
    """
    z, h, u, v, _ = nodes
    integral = .5*h @ (abs(u)+abs(v))
    if np.any(integral <= 0):
        raise ValueError("Missing projector lens response")
    # Bound the search by phase advance rather than undocumented supply ratings.
    signs = np.where(np.asarray(field.currents_a) < 0., -1., 1.)
    drive = signs[1:]*(phase_pi*np.pi/integral[1:])
    active = [np.flatnonzero(q) for q in field.bz_t_per_a.T]
    centres = [.5*(field.z_mm[a[-1]]+field.z_mm[b[0]]) for a, b in zip(active, active[1:])]
    edges = np.r_[0, np.searchsorted(z, centres), len(h)]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Invalid projector lens order")
    axis = np.linspace(0., 1., int(phase_pi*64)+1)
    empty = np.empty((0, 4))
    tables = []
    for j in range(5):
        sl = slice(edges[j], edges[j+1])
        left, right = _strength(u[sl, j], v[sl, j])
        if j == 0:
            objective = np.asarray(_integrate(h[sl], left, right, ol_a**2, empty)).reshape(2, 2)
        else:
            values = [_integrate(h[sl], left, right, (drive[j-1]*x)**2, empty) for x in axis]
            tables.append(CubicSpline(axis, np.asarray(values).reshape(-1, 2, 2)))
    return drive, objective, tables


def _image_seeds(objective, tables):
    """Bracket B=0 for DL at fixed IL, P1 and P2 on the higher imaging branches."""
    from scipy.stats import qmc

    triplets = qmc.Sobol(d=3, seed=145).random_base2(12)
    downstream = tables[3](triplets[:, 2]) @ tables[2](triplets[:, 1]) @ tables[1](triplets[:, 0])
    grid = np.linspace(0., 1., 40)
    angular = (tables[0](grid) @ objective)[:, :, 1]
    b = downstream[:, 0, :] @ angular.T
    i, j = np.nonzero(np.diff(np.sign(b), axis=1))
    lo, hi = grid[j], grid[j+1]
    for _ in range(11):
        mid = .5*(lo+hi)
        updated = downstream[i] @ tables[0](mid) @ objective
        same = updated[:, 0, 1]*b[i, j] >= 0
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    return np.column_stack(((lo+hi)*.5, triplets[i]))


def _search(nodes, field, geometry, mode, target, ol_a, energy_ev, *, extended=False):
    from scipy.stats import qmc

    drive, objective, tables = _basis_tables(nodes, field, ol_a, phase_pi=2.5 if extended else 1.5)
    diff = mode == "diffraction"
    goal = np.array([0., target]) if diff else np.array([target, 0.])
    scale = target*(np.array([10., 1.]) if diff else np.array([1., .02]))

    def approximate(x):
        mat = objective
        for j, lens in enumerate(tables):
            mat = lens(x[..., j]) @ mat
        return mat[..., 0, :]

    def exact(x):
        amps = np.r_[ol_a, drive*x]
        _, h, u, v, _ = nodes
        history = _integrate(h, *_strength(u @ amps, v @ amps), 1., np.empty((0, 4)))
        return np.asarray(history[:2])

    # Independent instrument modes only share the incident objective. Search
    # both image parities and prefer a broad physical acceptance at low drive.
    seeds = (_image_seeds(objective, tables) if extended else
             qmc.Sobol(d=4, seed=781).random_base2(16)*.8)
    output = approximate(seeds)
    parity = np.where(output[:, int(diff)] < 0., -1., 1.)
    residuals = (output-parity[:, None]*goal)/scale
    costs = np.linalg.norm(residuals, axis=1)+.1*np.linalg.norm(seeds, axis=1)
    best = None
    for i in np.argsort(costs)[:12]:
        desired = parity[i]*goal
        sol = least_squares(lambda x: (approximate(x)-desired)/scale, seeds[i], bounds=(0., 1.),
                            gtol=1.e-11, xtol=1.e-11, ftol=1.e-11, max_nfev=80)
        if np.linalg.norm(sol.fun) > 1.e-4:
            continue
        x = sol.x.copy()
        # Minimum-norm Newton updates remove the interpolation error while
        # staying on this branch. Each response uses the assembled field.
        for _ in range(4):
            error = (exact(x)-desired)/scale
            if np.linalg.norm(error) < 1.e-12:
                break
            step = np.eye(4)*1.e-6
            jac = np.column_stack([(exact(x+t)-exact(x-t))/(2.e-6*scale) for t in step])
            x -= np.linalg.lstsq(jac, error, rcond=1.e-12)[0]
        if np.any((x < 0) | (x > 1)) or np.linalg.norm((exact(x)-desired)/scale) > 1.e-9:
            continue
        amps = np.r_[ol_a, drive*x]
        trial = _result(nodes, geometry, amps, energy_ev)
        # The fixed DPA and bore define an on-axis angular limit. Do not
        # optimise against a preferred Si result or discard intercepted rays.
        score = min(trial.cutoff_mrad, 140. if diff else 50.)-.5*np.linalg.norm(x)
        if best is None or score > best[0]:
            best = score, amps
    return None if best is None else best[1]


def _settings(nodes, field, geometry, mode, target, ol_a, energy_ev):
    args = nodes, field, geometry, mode, target, ol_a, energy_ev
    amps = _search(*args)
    # Retain existing calibrations. Higher-order round-lens solutions are a
    # fallback for high magnifications with the objective still held fixed.
    if amps is None and mode == "imaging" and geometry.detector == "camera" and target >= 200000.:
        amps = _search(*args, extended=True)
    if amps is None:
        raise ValueError(f"No projector solution for {mode} target {target:g} on the sampled branches")
    return amps


def _rotation_error(larmor_rad, signed_gain, rotation_deg):
    """Use the parity of A for a real image and of B for an angular image."""
    angle = larmor_rad + (math.pi if signed_gain < 0. else 0.)
    return math.remainder(angle - math.radians(rotation_deg), math.tau)


def refine_branch(nodes, mode, target, objective_a, drives, *, rotation_deg=None):
    """Keep a chosen relay branch while restoring conjugacy on the actual mesh.

    The minimum-norm correction may change the four downstream currents only.
    Use signed scales so that a solution cannot switch parity during refinement.
    """
    if set(drives) != set(_NAMES[1:]) or not all(math.isfinite(v) for v in drives.values()):
        raise ValueError("Expected four finite projector currents")
    if rotation_deg is not None and not math.isfinite(rotation_deg):
        raise ValueError("Rotation lock requires a finite orientation")
    initial = np.array([drives[key] for key in _NAMES[1:]], float)
    _, h, u, v, _ = nodes
    # Integrate each signed basis on the same Gauss nodes used in _path.
    # For a fixed optical branch this is also the exact angular Jacobian.
    phase = .5*h @ (u+v) if rotation_deg is not None else None

    def endpoint(x):
        amps = np.r_[objective_a, x]
        result = _integrate(h, *_strength(u @ amps, v @ amps), 1., np.empty((0, 4)))
        return np.asarray(result[:2])

    diff = mode == "diffraction"
    goal = np.zeros(2)
    goal[int(diff)] = math.copysign(target, endpoint(initial)[int(diff)])
    scale = target*np.array([10., 1.] if diff else [1., .02])
    x = initial.copy()
    for _ in range(9):
        ab = endpoint(x)
        err = (ab-goal)/scale
        if phase is not None:
            err = np.r_[err, _rotation_error(phase @ np.r_[objective_a, x], ab[int(diff)], rotation_deg)]
        if np.linalg.norm(err) < 1.e-11:
            if np.max(abs(x-initial)) > .5:
                break
            return np.r_[objective_a, x]
        step = 1.e-5
        jac = np.column_stack([(endpoint(x+d)-endpoint(x-d))/(2*step*scale)
                               for d in np.eye(4)*step])
        if phase is not None:
            jac = np.vstack((jac, phase[1:]))
        x -= np.linalg.lstsq(jac, err, rcond=1.e-12)[0]
    raise ValueError("The selected projector branch could not be restored on this mesh")


def calibrate(field, geometry, mode, *, objective_a=None, energy_ev=300000., target=None, drives=None,
              rotation_deg=None, sa_plane=False):
    """Fit DL, IL, P1 and P2 at a fixed OL. Target is magnification or camera length in mm."""
    if hasattr(field,"bz_t"):
        raise ValueError("A nonlinear field must be solved again at each trial current")
    if mode not in ("diffraction", "imaging"):
        raise ValueError("Choose diffraction or imaging")
    if rotation_deg is not None and drives is None:
        raise ValueError("Rotation lock requires a selected branch")
    diff = mode == "diffraction"
    if target is None:
        target = 50. if diff else 100000.
    ol = float(field.currents_a[0] if objective_a is None else objective_a)
    if not math.isfinite(ol) or not ol or not math.isfinite(target) or target <= 0.:
        raise ValueError("Need a powered objective and a positive finite projector target")
    nodes = _nodes(field, geometry, energy_ev, sa_plane=sa_plane)
    amps = (_settings(nodes, field, geometry, mode, float(target), ol, energy_ev)
            if drives is None else refine_branch(nodes, mode, float(target), ol, drives, rotation_deg=rotation_deg))
    return validate_setting(field, geometry, mode, target, energy_ev, amps, nodes, rotation_deg=rotation_deg,
                            sa_plane=sa_plane)


def validate_setting(field, geometry, mode, target, energy_ev, amps, nodes=None, *, rotation_deg=None,
                     sa_plane=False, measure_only=False):
    """Reintegrate a setting. Manual measurements never claim preset calibration."""
    from temsim.physics.scan_geometry import (
        DIFFRACTION_CONJUGACY_TOLERANCE, IMAGE_CONJUGACY_TOLERANCE_M_PER_RAD,
    )
    diff = mode == "diffraction"
    if nodes is None:
        nodes = _nodes(field, geometry, energy_ev, sa_plane=sa_plane)
    if hasattr(field, "bz_t"):
        field.require_currents(amps)
    fine = _nodes(field, geometry, energy_ev, refine=True, sa_plane=sa_plane)
    history, rotation, _ = _path(fine, np.ones(1) if hasattr(field, "bz_t") else amps)
    a, b = map(float, history[-1, :2])
    tolerance = DIFFRACTION_CONJUGACY_TOLERANCE if diff else 1000.*IMAGE_CONJUGACY_TOLERANCE_M_PER_RAD
    error = abs(a if diff else b)
    relative = abs(abs(b if diff else a)/target-1.)
    if not np.isfinite((a, b, error, relative)).all():
        raise ValueError("Non-finite projector response")
    if not measure_only and not (error <= tolerance and relative <= 1.e-3):
        raise ValueError(f"Refined {mode} conjugacy or scale failed. Refine the axial grid.")
    validation = dict(a=a, b_mm=b, relative_scale_error=float(relative),
                      conjugacy_error=error, tolerance=tolerance, status="MEASURED" if measure_only else "PASS",
                      maximum_step_mm=float(np.max(fine[1])))
    if rotation_deg is not None:
        from .projector_zoom import TOLERANCE_DEG
        error_deg = math.degrees(_rotation_error(rotation[-1], b if diff else a, rotation_deg))
        if not abs(error_deg) <= TOLERANCE_DEG:
            raise ValueError("Refined projector orientation exceeds the rotation tolerance")
        validation.update(target_rotation_deg=rotation_deg, angle_error_deg=error_deg)
    return _result(nodes, geometry, amps, energy_ev, mode=mode, target=float(target), validation=validation)
