"""Analytical test of a future coherent probe calculation. No particle phase is inferred."""
import math

from scipy.constants import c, e, h, m_e
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros


def encircled(u):
    """Fraction of circular-pupil intensity inside dimensionless radius u."""
    return 1. - j0(u)**2 - j1(u)**2


def airy_reference(voltage_kv, aperture_mrad):
    """Uniform coherent disk, flat phase, no aberrations or specimen scattering.

    The semi-angle is the outer pupil edge. A particle angular percentile is
    not the pupil edge. Use this only as a separate propagation unit test.
    """
    if not (math.isfinite(voltage_kv) and voltage_kv > 0 and 0 < aperture_mrad < 500*math.pi):
        raise ValueError("Require positive voltage and a finite forward aperture")
    kinetic = voltage_kv * 1000 * e
    wavelength = h * c / math.sqrt(kinetic * (kinetic + 2*m_e*c*c))
    scale_nm = 1.e9 * wavelength / (2*math.pi*math.sin(aperture_mrad/1000))
    zero = float(jn_zeros(1, 1)[0])
    half = brentq(lambda u: (2*j1(u)/u)**2 - .5, 1.e-10, zero)
    r95 = brentq(lambda u: encircled(u) - .95, 0., 50.)
    return dict(voltage_kV=voltage_kv, aperture_edge_mrad=aperture_mrad,
                wavelength_pm=wavelength*1.e12, fwhm_nm=2*half*scale_nm,
                first_zero_radius_nm=zero*scale_nm, central_fraction=float(encircled(zero)),
                d95_nm=2*r95*scale_nm)


if __name__ == "__main__":
    import json
    print(json.dumps([airy_reference(300., a) for a in (27., 30., 33.)], indent=2))
