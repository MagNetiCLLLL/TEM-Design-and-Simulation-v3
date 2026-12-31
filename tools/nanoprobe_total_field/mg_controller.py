"""Solve the regulated extractor and stationary gun space charge on the installed P1 mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.constants import epsilon_0
from scipy.optimize import brentq
from scipy.sparse.linalg import splu
from scipy.stats import qmc

from temsim.fem import illumination_mesh
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, gun_inputs, input_file, load_profile
from temsim.physics import mg_emission as mg
from temsim.physics.axisymmetric_cut_field import AxisymmetricCutField
from temsim.physics.cold_feg_sampling import MATCH_NM, R_NM, REST_EV, total_ev
from temsim.physics.continuous_curvature_conductor import ContinuousCurvatureConductor
from temsim.physics.continuous_gun_field import _boundary_arrays
from temsim.physics.fei_tip_transport import field_at, transport
from temsim.physics.gun_accelerator_boundaries import material_arguments
from temsim.physics.uniform_accelerator import apply_uniform_accelerator


@njit(cache=True)
def deposit(history, weights, charge, r2, z, lookup, origins, inverse, triangles):
    """Integrate each azimuthal ring's signed dwell charge with P1 shape functions."""
    for row in range(len(history)):
        for s, zz, dt in history[row]:
            if dt == 0:
                break
            i = np.searchsorted(r2, s, side="right")-1
            j = np.searchsorted(z, zz, side="right")-1
            if not 0 <= i < len(r2)-1 or not 0 <= j < len(z)-1:
                raise ValueError("Charge outside gun")
            u = (s-r2[i])/(r2[i+1]-r2[i])
            v = (zz-z[j])/(z[j+1]-z[j])
            parent = 2*(i*(len(z)-1)+j) + int(v > u)
            for k in lookup[parent]:
                if k < 0:
                    continue
                a, b = s-origins[k, 0], zz-origins[k, 1]
                mat = inverse[k]
                h = mat[0, 0]*a+mat[0, 1]*b
                t = mat[1, 0]*a+mat[1, 1]*b
                if min(h, t, 1-h-t) >= -1e-8:
                    q = -dt*weights[row]
                    charge[triangles[k, 0]] += q*(1-h-t)
                    charge[triangles[k, 1]] += q*h
                    charge[triangles[k, 2]] += q*t
                    break
            else:
                raise ValueError("Charge in a clipped conductor")


class Response:
    def __init__(self, profile):
        self.req = load_profile(input_file(profile, "electrodes"))["request"]
        self.source = load_profile(input_file(profile, "source_profile"))
        self.mag = load_bore_table(profile, "gun")
        self.cap = self.req["cathode_geometry"]
        self.geometry = ContinuousCurvatureConductor(**self.cap).validate()
        with np.load(input_file(profile, "electric_fem")) as archive:
            self.original = dict(archive)
        r, z = self.original["r"], self.original["z"]
        fixed, values = _boundary_arrays(self.req, r, z, self.geometry)
        materials = material_arguments(self.req, r, z)
        illumination_mesh.check_axes(r, z)
        illumination_mesh.check_electrodes(fixed, materials)
        mask = np.zeros_like(fixed)
        for part in self.req["rings"]:
            if part["key"] == "extractor":
                mask |= ((z >= part["start_m"]) & (z <= part["stop_m"]))[None, :] & (
                    (r >= part["inner_m"]) & (r <= part["outer_m"]))[:, None]
        self.bias = float(self.req["extraction_v"])
        if not mask.any() or not np.all(values[mask] == self.bias):
            raise ValueError("Extractor does not match installed field")
        self.indices = np.flatnonzero(mask)
        self.fem = AxisymmetricCutField(r, z, fixed, values, geometry=self.geometry, **materials,
                                        poisson=self, mesh_check=illumination_mesh.check_gun_triangles)
        fem = self.fem
        lookup = fem.lookup[np.repeat(fem.cut_cells.ravel(), 2)]
        ids = np.unique(lookup[lookup >= 0])
        np.testing.assert_array_equal(self.original["origin"], fem.origin[ids])
        np.testing.assert_array_equal(self.original["inverse"], fem.inverse[ids])
        np.testing.assert_array_equal(self.original["lookup"], np.where(lookup >= 0, np.searchsorted(ids, lookup), -1))
        self.cut = self.triangles[ids]
        self.inv = fem.inverse[ids]
        self.window = self.req["accelerator_field_model"]
        base = apply_uniform_accelerator(z, fem.nodal_voltage, self.window)
        self.rebuild_error = float(abs(base-self.original["voltage"]).max())
        if self.rebuild_error > 1.e-3:
            raise ValueError(f"Uncharged rebuilt potential differs by {self.rebuild_error} V")

    def factor(self, matrix, block, rhs, diagonal, unknown, triangles, voltage):
        self.unknown, self.triangles, self.diagonal = unknown, triangles, diagonal
        self.lu = splu(block.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                       options={"SymmetricMode": True})
        self.unit = np.zeros_like(voltage)
        self.unit[self.indices] = 1.
        self.unit[unknown] = self.lu.solve(-(matrix @ self.unit)[unknown]/diagonal)
        return self.lu.solve(rhs)

    def perturbation(self, charge):
        # Weak form is divided by pi*epsilon_0 for coordinates s=r²,z.
        correction = np.zeros_like(self.unit)
        correction[self.unknown] = self.lu.solve(charge[self.unknown]/(np.pi*epsilon_0*self.diagonal))
        return correction

    def maps(self, dv):
        voltage = dv[:self.fem.nodal_voltage.size].reshape(self.fem.nodal_voltage.shape).copy()
        voltage[:, self.fem.z >= self.window["start_m"]-1e-12] = 0.
        v = dv[self.cut]
        return dict(voltage=voltage, phi0=v[:, 0],
                    grad=np.sum((v[:, 1:]-v[:, :1])[:, :, None]*self.inv, axis=1))

    def field(self, dv):
        maps = self.maps(dv)
        return {**self.original, **{key: self.original[key]+value for key, value in maps.items()}}

    def inputs(self, dv):
        return gun_inputs(self.source, self.field(dv), self.mag)

    def charge(self, ef, bf, stops, table, d, count, seed):
        # An independent full-law net integrates dwell time, including trajectories
        # that do not pass the extractor. Axial symmetry removes the global angle.
        s, c, _, v, amps = table
        u, h, a, w = qmc.Sobol(4, scramble=True, seed=seed, bits=52).random_base2(count.bit_length()-1).T
        i = np.searchsorted(np.cumsum(amps)/amps.sum(), u, side="right")
        t = np.sqrt(-2*d[i]*np.log1p(-h)/REST_EV)
        radial, azimuth = t*np.cos(2*np.pi*a), t*np.sin(2*np.pi*a)
        k = v[i]+total_ev(w, d[i])
        un = np.sqrt(k*(k+2*REST_EV)/REST_EV**2 - t*t)
        x = np.column_stack(((R_NM+MATCH_NM)*s[i]*1e-9, np.zeros(count),
                             ((R_NM+MATCH_NM)*c[i]-R_NM)*1e-9,
                             un*s[i]+radial*c[i], azimuth, un*c[i]-radial*s[i]))
        if not np.isfinite(x).all() or np.any(k <= 0.):
            raise ValueError("Invalid steady-state emission")
        q = np.zeros_like(self.unit)
        current = amps.sum()*1e-6/count
        clock, entered = 0., 0
        for j in range(0, count, 128):
            rays = x[j:j+128]
            history = np.zeros((len(rays), 12000, 3))
            events, final, _ = transport(rays, ef, bf, stops, np.empty(0), 0, .5,
                                         gun_exit_m=self.window["start_m"], residence=history)
            if np.any(events < -2):
                raise ValueError(f"Unresolved space-charge paths {events.min()}")
            clock += final[:, 6].sum()
            entered += int(np.sum(events == -1))
            deposit(history, np.full(len(rays), current), q, self.fem.r**2, self.fem.z,
                    self.fem.lookup, self.fem.origin, self.fem.inverse, self.triangles)
        np.testing.assert_allclose(-q.sum(), clock*current, atol=0, rtol=1.e-11)
        return q, entered


def solve(out, *, count=4096):
    if count < 128 or count & (count-1):
        raise ValueError("Use complete charge quadrature nets")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    profile = load_profile(default_fem_profile())
    lock = illumination_mesh.verify_inputs(profile)
    target = profile["source_current_uA"]
    print("Factoring the fixed gun mesh", flush=True)
    system = Response(profile)
    req = system.req
    sites = mg.sites(system.cap)
    base = system.inputs(0.*system.unit)[0]
    f0 = mg.boundary(base, sites)[0]
    df = mg.boundary(system.inputs(100.*system.unit)[0], sites)[0]-f0
    def current(f):
        return mg.supply(f)[0] @ sites[2] * 1.e6

    control = current(f0)
    print("Bare current uA", control, "F", f0.min(), f0.max(), "rebuild V", system.rebuild_error, flush=True)
    sc = np.zeros_like(system.unit)
    steps = []
    for iteration in range(14):
        fc = mg.boundary(system.inputs(sc)[0], sites)[0]
        delta = brentq(lambda dv: current(fc+df*(dv/100.))-target, -2700., 0., xtol=1e-12)
        dv = sc+delta*system.unit
        ef, bf, stops = system.inputs(dv)
        table, d = mg.table(ef, system.cap)
        amps = table[4].sum()
        apex = -field_at(0., 0., 1.e-10, ef)[3]*1.e-9
        q, entered = system.charge(ef, bf, stops, table, d, count, 23851)
        new = system.perturbation(q)
        err = np.max(np.abs(new-sc))
        steps.append(dict(iteration=iteration, extractor_V=system.bias+delta, emitted_uA=amps, apex_V_nm=apex,
                          charge_C=q.sum(), peak_depression_V=-new.min(), delta_V=err, exit_anode=entered))
        print(steps[-1], flush=True)
        if iteration >= 2 and err < 2.e-5 and abs(amps-target) < 1e-9:
            break
        sc = new
    else:
        raise ValueError("Regulated Poisson/MG iteration did not converge")
    if abs(amps-target) > 1.e-12*target:
        raise ValueError("Current closure failed")
    maps = system.maps(dv)
    check, _ = system.charge(ef, bf, stops, table, d, count, 34733)
    independent = system.perturbation(check)
    test_field = mg.boundary(system.inputs(delta*system.unit+independent)[0], sites)[0]
    summary = dict(schema=mg.METHOD, mesh=lock, installed_electric=profile["assets"]["electric_fem"]["sha256"],
                   electrode_request=profile["electrode_request_sha256"], sites=mg.SITES, temperature_K=mg.young.T_K,
                   phi_ev=mg.young.PHI_EV, support_nm=system.cap["emission_support_radius_nm"],
                   target_uA=target, bare_uA=control, bare_extractor_V=system.bias, bare_apex_V_nm=-field_at(
                       0., 0., 1.e-10, base)[3]*1.e-9, charge_launches=count, iterations=steps,
                   independent_charge_current_uA=current(test_field),
                   independent_delta_V=abs(independent-sc).max(), zero_charge_check_V=system.rebuild_error,
                   integrated_area_m2=sites[2].sum(), source_step=mg.young.FIELD_NM,
                   current_without_space_charge_uA=current(f0+df*delta/100.),
                   field_min_V_nm=table[2].min(), field_max_V_nm=table[2].max())
    path = out/"response.npz"
    np.savez_compressed(path, **maps)
    summary["response_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out/"controller.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Regulated field verified", summary["response_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=4096)
    solve(**vars(parser.parse_args()))
