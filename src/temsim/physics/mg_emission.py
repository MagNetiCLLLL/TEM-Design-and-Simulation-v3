"""Current-regulated tungsten field emission on the installed FEM cap.

Murphy-Good supply integrated over actual spherical surface area. The
angular proposal changes variance only. No current is set after emission.
"""

import hashlib
import json
import numpy as np
from scipy.special import ellipe, ellipk

from temsim.physics import cold_feg_sampling as young
from temsim.physics.fei_tip_transport import field_at
from temsim.paths import project_root

METHOD = "cold_feg_mg_v1"
SITES = 32768
PROFILE = "physics/fem_inputs/mg-source-v1"
INWARD = 2.31e-4
WIDTHS = (2.8e-5, 5.5e-5, 1.5e-4)


def supply(field):
    """SN barrier v and t from complete elliptic integrals, F in V/nm."""
    field = np.asarray(field, dtype=float)
    f = 1.439965*field/young.PHI_EV**2
    if not np.all((f > 0.) & (f < 1.)):
        raise ValueError("No cold-field barrier")
    root = np.sqrt(1.-f)
    high, low = (1.+root)*.5, (1.-root)*.5
    m = 1.-low/high
    t = np.sqrt(high)*ellipe(m)
    v = t - 2*low*np.sqrt(high)*ellipk(m)
    # v(f) = t(f) + 4f v'(f)/3, with v' = -3 K(m)/(8 sqrt(high)).
    d = 2*field/(3*6.83089*np.sqrt(young.PHI_EV)*t)
    if np.any(d <= young.KT):
        raise ValueError("Outside cold field regime")
    j = (1.541434e12*field**2 / (young.PHI_EV*t*t)
         * np.exp(-6.830890*young.PHI_EV**1.5*v/field)/np.sinc(young.KT/d))
    return j, d


def sites(geometry, n=SITES):
    """Equal polar angles with exact annular areas including the axis cell."""
    r = geometry["apex_radius_nm"]
    if r != young.R_NM:
        raise ValueError("Expected installed spherical tip")
    limit = np.arcsin(geometry["emission_support_radius_nm"]/r)
    if limit > np.deg2rad(90.-geometry["cone_half_angle_deg"]):
        raise ValueError("Emitter extends beyond cap")
    edges = np.linspace(0., limit, n+1)
    angles = .5*(edges[1:]+edges[:-1])
    area = -2*np.pi*(r*1.e-9)**2*np.diff(np.cos(edges))
    return np.sin(angles), np.cos(angles), area


def boundary(ef, site, *, probe_nm=young.FIELD_NM):
    s, c, _ = site
    def evaluate(gap):
        return np.array([field_at(x, 0., z, ef) for x, z in zip(
            s*(young.R_NM+gap)*1e-9, (c*(young.R_NM+gap)-young.R_NM)*1e-9)])
    edge = evaluate(probe_nm)
    return -(edge[:, 1]*s + edge[:, 3]*c)*1e-9, evaluate(young.MATCH_NM)[:, 0]


def table(ef, geometry):
    site = sites(geometry)
    field, volts = boundary(ef, site)
    j, d = supply(field)
    return (site[0], site[1], field, volts, j*site[2]*1e6), d


def draw(ef, geometry, emitted, seed, *, inward=INWARD, widths=WIDTHS):
    population, d = table(ef, geometry)
    rows = young.sampling(emitted, seed)["runs"]
    launches, weights, energies = [], [], []
    for row in rows:
        x, w, e = young._net(population, **row, inward=inward, energy_scale=d, widths=widths)
        launches.append(x)
        weights.append(w*(row["emitted"]/emitted))
        energies.append(e)
    return np.concatenate(launches), np.concatenate(weights), np.arange(emitted)//2, np.concatenate(energies)


def receipt():
    path = project_root()/"configs"/PROFILE/"controller.json"
    report = json.loads(path.read_text(encoding="utf8"))
    if (report["schema"] != METHOD or report["sites"] != SITES or report["temperature_K"] != young.T_K
            or report["phi_ev"] != young.PHI_EV or report["source_step"] != young.FIELD_NM
            or report["iterations"][-1]["delta_V"] >= 2.e-5):
        raise ValueError("Unmatched regulated source or unconverged space charge")
    return report


def sampling(emitted, seed):
    params = young.sampling(emitted, seed)
    r = receipt()
    params.update(method=METHOD, radial_law="Murphy-Good integrated cap", inward_mc_per_nm=INWARD,
                  proposal_sigma_mc=list(WIDTHS), sites=SITES, extractor_V=r["iterations"][-1]["extractor_V"],
                  response_sha256=r["response_sha256"], target_uA=r["target_uA"])
    return params


def gun_field(profile, electric):
    """Apply the self-consistent fixed-mesh correction up to the installed anode plane."""
    from temsim.fem import illumination_mesh

    receipt_data = receipt()
    path = project_root()/"configs"/PROFILE/"response.npz"
    if (receipt_data["installed_electric"] != profile["assets"]["electric_fem"]["sha256"]
            or str(electric["sha"]) != profile["electrode_request_sha256"]
            or receipt_data["electrode_request"] != str(electric["sha"])
            or receipt_data["mesh"]["mesh_sha256"] != illumination_mesh.MESH_SHA256
            or receipt_data["target_uA"] != profile["source_current_uA"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != receipt_data["response_sha256"]):
        raise ValueError("Regulated response or installed gun changed")
    result = dict(electric)
    with np.load(path, allow_pickle=False) as response:
        if set(response) != {"voltage", "phi0", "grad"}:
            raise ValueError("Expected only a fixed-grid potential and cut gradients")
        for key in response.files:
            x = response[key]
            if x.shape != result[key].shape or not np.isfinite(x).all():
                raise ValueError("Incompatible response array")
            if key == "voltage" and np.any(x[:, result["z"] >= .0365-1.e-12]):
                raise ValueError("Extractor changed the accelerator")
            result[key] = result[key] + x
    return result


def replay(profile, emitted, seed):
    from temsim.fem.profiles import input_file, load_profile, gun_inputs
    from temsim.fem.lens_scan_fields import load_bore_table

    source = load_profile(input_file(profile, "source_profile"))
    geometry = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]
    with np.load(input_file(profile, "electric_fem")) as z:
        ef, _, _ = gun_inputs(source, gun_field(profile, z), load_bore_table(profile, "gun"))
    return draw(ef, geometry, emitted, seed)
