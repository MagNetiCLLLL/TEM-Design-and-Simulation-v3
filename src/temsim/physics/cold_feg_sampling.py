"""Finite-temperature Young total energy on the installed Normal B emitting cap.

Only the radial current measure is inherited. At fixed normal field the
linearized barrier gives independent total energy relative to the Fermi level
and transverse energy. See docs/eels/cold/README.md for conventions.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import physical_constants
from scipy.special import betaincinv, logit
from scipy.stats import qmc

from .fei_tip_transport import REST_EV, field_at
from .fem_source_sampling import INWARD_PER_NM, angular_budgets

METHOD = "cold_feg_young_v1"
PHI_EV = 4.32
T_K = 300.
KT = physical_constants["Boltzmann constant in eV/K"][0] * T_K
MATCH_NM = 2.
R_NM = 100.
FIELD_NM = .1
WIDTHS = (2.8e-5, 5.5e-5, 1.5e-4)
BATCH = 131072


def gun_gain_ev(voltage=300000.):
    """Predict the installed pusher's work in the column kinetic-energy units.

    The discrete gradient uses a frozen electron mass while the column uses
    SciPy constants. This is an audit only. Never move the measured axis.
    """
    from .discrete_gradient import ELEMENTARY_CHARGE_C, ELECTRON_MASS_KG, SPEED_OF_LIGHT_M_PER_S
    return voltage * (REST_EV * ELEMENTARY_CHARGE_C / (ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_PER_S**2))


def sampling(emitted, seed):
    sizes = [min(BATCH, n) for n in angular_budgets(emitted) for _ in range(max(1, n // BATCH))]
    return dict(method=METHOD, temperature_K=T_K, work_function_ev=PHI_EV,
                field_probe_nm=FIELD_NM, classical_match_nm=MATCH_NM, fermi_offset_ev=0.,
                radial_law="installed cap current", proposal_sigma_mc=list(WIDTHS),
                inward_mc_per_nm=INWARD_PER_NM, paired=True,
                runs=[dict(emitted=n, seed=seed+i) for i, n in enumerate(sizes)])


def slope(field):
    """Linearized Schottky-Nordheim energy scale in eV, field in V/nm."""
    field = np.asarray(field, float)
    if not np.all(np.isfinite(field) & (field > 0.) & (1.439965*field < PHI_EV**2)):
        raise ValueError("Require an emitting surface with a tunnelling barrier")
    y = np.sqrt(1.439965*field)/PHI_EV
    d = 2*field/(3*6.83089*np.sqrt(PHI_EV)*(1 + .1107*y**1.33))
    if np.any(d <= KT):
        raise ValueError("Young's cold-field distribution requires kT < d")
    return d


def total_ev(u, d):
    """Exact quantile of exp(epsilon/d)/(1+exp(epsilon/kT)), without clipping tails."""
    p = KT/d
    eps = KT*logit(betaincinv(p, 1-p, u))
    if not np.isfinite(eps).all():
        raise ValueError("Non-finite Young quantile")
    return eps


def cap_table(phase, current, electric):
    # Evaluate once at each radial site, using the same interpolator as the gun.
    s = np.linalg.norm(phase[::2, :2], axis=1)/(R_NM*1.e-9)
    c = np.sqrt(1.-s*s)
    def evaluate(gap):
        return np.array([field_at(x, 0., z, electric) for x, z in zip(
            s*(R_NM+gap)*1e-9, (c*(R_NM+gap)-R_NM)*1e-9)])
    edge = evaluate(FIELD_NM)
    field = -(edge[:, 1]*s + edge[:, 3]*c)*1e-9
    return s, c, field, evaluate(MATCH_NM)[:, 0], current[::2]*2


def _net(table, emitted, seed, *, inward=INWARD_PER_NM, energy_scale=None, widths=WIDTHS):
    s, c, field, volts, amps = table
    d = slope(field) if energy_scale is None else energy_scale
    sig2 = d/REST_EV
    b = inward*R_NM*s
    prob = amps/amps.sum()
    # Target p(site)*N(0,sig2 I). Three proposals concentrate near inward
    # cancellation. One eighth draws the full law, bounding p/q by eight.
    radial = np.exp(-.5*b*b/sig2)
    radial /= prob @ radial
    rng = np.random.default_rng(seed)
    result, weights, epsilons = [], [], []
    for band, size in enumerate((emitted//4, emitted//8, emitted//16, emitted//16)):
        net = qmc.Sobol(d=5, seed=int(rng.integers(2**32)), scramble=True, bits=52)
        u, v, w, a, h = net.random_base2(size.bit_length()-1).T
        cdf = np.cumsum(prob*radial if band < 3 else prob)
        i = np.searchsorted(cdf/cdf[-1], u, side="right")
        rho = np.sqrt(-2*np.log1p(-v))
        t = rho * (widths[band] if band < 3 else np.sqrt(sig2[i]))
        tx = t*np.cos(2*np.pi*w) - (b[i] if band < 3 else 0.)
        ty = t*np.sin(2*np.pi*w)
        t2 = tx*tx+ty*ty
        residual = (tx+b[i])**2 + ty*ty
        ratio = np.full(size, .125)
        for scale, share in zip(widths, (.5, .25, .125)):
            ratio += share*radial[i]*sig2[i]/scale**2*np.exp(
                .5*(t2/sig2[i] - residual/scale**2))
        # Independent fifth coordinate of this same net, not a second
        # Sobol sequence indexed in lockstep with the source radius.
        eps = total_ev(h, d[i])
        k = volts[i] + eps
        un2 = k*(k+2*REST_EV)/REST_EV**2 - t2
        if not np.all((k > 0) & (un2 > 0) & np.isfinite(ratio) & (ratio > 0)):
            raise ValueError("Invalid current or matching surface inside a turning point")
        un = np.sqrt(un2)
        r = s[i]*(R_NM+MATCH_NM)*1e-9
        z = (c[i]*(R_NM+MATCH_NM)-R_NM)*1e-9
        ur = un*s[i]+tx*c[i]
        cp, sp = np.cos(np.pi*a), np.sin(np.pi*a)
        result.append(np.column_stack((r*cp, r*sp, z, ur*cp-ty*sp, ur*sp+ty*cp, un*c[i]-tx*s[i])))
        weights.append(1./ratio)
        epsilons.append(eps)
    out = np.empty((emitted, 6))
    out[::2] = np.concatenate(result)
    out[1::2] = out[::2]*[-1, -1, 1, -1, -1, 1]
    weight = np.repeat(np.concatenate(weights), 2)
    weight *= amps.sum()/weight.sum()  # normalize at emission only
    return out, weight, np.repeat(np.concatenate(epsilons), 2)


def draw(phase, current, electric, emitted, seed):
    table = cap_table(phase, current, electric)
    rows = sampling(emitted, seed)["runs"]
    launches, weights, energies = [], [], []
    for row in rows:
        x, w, e = _net(table, **row)
        launches.append(x)
        weights.append(w*(row["emitted"]/emitted))
        energies.append(e)
    return np.concatenate(launches), np.concatenate(weights), np.arange(emitted)//2, np.concatenate(energies)


def replay(profile, emitted, seed):
    """Regenerate all phases and currents from verified inputs, without a trace archive."""
    from temsim.fem.profiles import gun_inputs, input_file, load_profile, paired_tip_population
    from temsim.fem.lens_scan_fields import load_bore_table
    source = load_profile(input_file(profile, "source_profile"))
    with np.load(input_file(profile, "original_source")) as z:
        phase, current, digest = paired_tip_population(
            z["phase"], z["weight_uA"], sampling=source.get("source_sampling"))
    if digest != profile["source_phase_current_sha256"] or len(current) != profile["source_count"]:
        raise ValueError("Cold FEG radial source measure changed")
    with np.load(input_file(profile, "electric_fem")) as electric:
        if str(electric["sha"]) != profile["electrode_request_sha256"]:
            raise ValueError("Cold FEG field mismatch")
        ef, _, _ = gun_inputs(source, electric, load_bore_table(profile, "gun"))
        return draw(phase, current, ef, emitted, seed)
