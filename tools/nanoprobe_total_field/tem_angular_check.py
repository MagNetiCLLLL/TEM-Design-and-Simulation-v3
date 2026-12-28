"""Plot an audited angular transfer and independent multipole ray measurements."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.tem_angular import BRANCH, evaluate, object_vectors, wave_surface
from temsim.fem.tem_camera import load_camera
from temsim.fem.tem_field_camera import fit_field, _jacobian


def displacement(coeff, h, t, phi):
    """Return the fitted ray displacement in the input radial basis."""
    raw = evaluate(coeff, t, phi)[1]
    if h is None:
        return raw
    field = raw*np.exp(1j*phi)
    lab = np.stack((field.real, field.imag), axis=-1)
    inv = np.linalg.inv(_jacobian(h, t, phi).swapaxes(-1, -2))
    vector = np.einsum("...ij,...j->...i", inv, lab)
    return (vector[..., 0]+1j*vector[..., 1])*np.exp(-1j*phi)


def pencils(table, calibration, channel):
    """Compare the fitted gradient with a disjoint set of measured ray endpoints."""
    edge = table["u_rad"][-1]
    wavelength = channel["wavelength_nm"]
    h = None
    if "field_jacobian" in table:
        h, coeff, _ = fit_field(table, calibration, wavelength, 0.)
    else:
        coeff, _ = wave_surface(table, calibration, wavelength, 0.)
    coeff /= 2.*np.pi*edge/wavelength
    u = table["held_u_rad"]
    phi = table["held_phi_rad"]
    raw = object_vectors(table["held_xy_mm"], phi, calibration)
    predicted = displacement(coeff, h, u/edge, phi)
    index, = np.flatnonzero(u == np.sin(.03))
    return dict(edge=edge, coeff=coeff, h=h, angle=1000.*np.arcsin(u), offsets=phi,
                measured=raw[index], error=abs(predicted-raw), energy=channel["energy_eV"])


def figure(samples):
    """One physical 30 mrad ring per energy, with all azimuths retained."""
    from matplotlib.figure import Figure
    ink, note = "#102237", "#3c566c"
    colours = ["#985428", "#007969", "#6758bc"]
    fig = Figure(figsize=(12, 6.8), facecolor="white")
    fig.text(.045, .925, "Image transfer   /   Si [110] at 100,000×", fontsize=18, color=ink, weight="bold")
    fig.text(.045, .875, "Normal B    ·    Object-space displacement at the fixed camera plane"
             "    ·    Signed magnification and rotation removed", fontsize=11, color=note)
    mid = samples[1]
    ax = fig.add_axes([.08, .25, .31, .55])
    t = np.linspace(0., 1., 180)
    phi = np.linspace(0., 2*np.pi, 361)
    grad = displacement(mid["coeff"], mid["h"], t, phi)
    ray = (1000.*np.arcsin(t*mid["edge"]))[:, None]*np.exp(1j*phi)
    mesh = ax.contourf(ray.real, ray.imag, abs(grad), levels=64, cmap="viridis")
    ax.plot(30.*np.cos(phi), 30.*np.sin(phi), "--", color="white", lw=1.)
    ax.set(aspect="equal", xlabel="Horizontal angle  (mrad)", ylabel="Vertical angle  (mrad)")
    ax.set_title("Middle energy   /   fitted shift", loc="left", color=ink, fontsize=12, pad=10)
    cb = fig.colorbar(mesh, cax=fig.add_axes([.08, .148, .31, .019]), orientation="horizontal")
    cb.set_label("Displacement magnitude  (nm)", fontsize=10, color=note)
    cb.ax.tick_params(labelsize=9, colors=note)
    ring = fig.add_axes([.508, .57, .445, .22])
    check = fig.add_axes([.508, .175, .445, .22])
    for sample, colour in zip(samples, colours, strict=True):
        fit = displacement(sample["coeff"], sample["h"], np.array([np.sin(.03)/sample["edge"]]), phi)[0]
        ring.plot(np.degrees(phi), abs(fit), color=colour, lw=1.4, label=f"{sample['energy']:.3f} eV")
        ring.scatter(np.degrees(sample["offsets"]), abs(sample["measured"]), s=12,
                     color=colour, edgecolors="white", linewidths=.3, zorder=5)
        check.plot(sample["angle"], 1000.*sample["error"].max(axis=1), "o-",
                   color=colour, lw=1.4, ms=4.)
    ring.set(xlabel="Azimuth  (°)", ylabel="Shift  (nm)", xlim=(0., 360.), xticks=np.arange(0., 361., 60.))
    check.set(xlabel="Incidence angle  (mrad)", ylabel="Peak error  (pm)", ylim=(0., None))
    ring.set_title("30 mrad   /   independent rays and fitted curves", loc="left", fontsize=12, color=ink, pad=9)
    check.set_title("Largest vector error among 36 test azimuths", loc="left", fontsize=12, color=ink, pad=9)
    for chart in (ring, check):
        chart.spines[["top", "right"]].set_visible(False)
        chart.tick_params(colors=note, labelsize=9)
        chart.grid(alpha=.23)
        chart.set_axisbelow(True)
    ring.legend(ncols=3, bbox_to_anchor=(.5, -2.23), loc="upper center", frameon=False, fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imaging", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, meta = load_camera(args.imaging, load_profile(default_fem_profile()), repeat_draw=True)
    calibration = meta["projection"]["calibration"]
    if (meta["mode"] != "imaging" or meta["underfocus_nm"] != 0. or meta["target"] != 100000.
            or calibration.get("branch") != BRANCH):
        raise ValueError("The angular check needs a focused, distributed Normal B image")
    samples = []
    with np.load(args.imaging/"transfer.npz", allow_pickle=False) as records:
        for i, channel in enumerate(meta["transfer"]["channels"]):
            prefix = f"group_{i}_"
            table = {k[len(prefix):]: records[k] for k in records if k.startswith(prefix)}
            samples.append(pencils(table, calibration, channel))
    figure(samples).savefig(args.output, dpi=165)


if __name__ == "__main__":
    main()
