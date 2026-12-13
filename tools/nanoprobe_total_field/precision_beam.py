"""Trace one newly emitted weighted Hard-Edge FEM population on a specified grid."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import psutil
import numpy as np

import single_fan as sf
from fresh import write_tip_source, _write
from temsim.fem.population import population_plan, launch_population, pool_currents
from temsim.fem.profiles import fem_illumination_mode, paired_tip_population, TIP_PAIR_SCHEMA
from temsim.physics.fem_source_sampling import landing_metrics, angular_quadrature
from temsim.physics.joint_fem_column import _trace_column, column_inputs, inner_coefficients


def kinetic_eV(phase):
    u2 = np.sum(phase[:, 3:6]**2, axis=1)
    return sf.REST_EV*u2/(np.sqrt(1.+u2)+1.)


def energy_statistics(values, weight):
    mean = np.average(values, weights=weight)
    return dict(mean_eV=float(mean), sigma_eV=float(np.sqrt(
        np.average((values-mean)**2, weights=weight))))


def spread_launches(phase, weights, radius, plan, center, fraction, *, separate=False):
    """Emit with common angles across controls or independently stratify each source."""
    energy = kinetic_eV(phase[::2])
    if np.any(energy <= 0.) or fraction not in (0., .25, 1.):
        raise ValueError("Invalid energy control")
    factors = {}
    for f in (0., .25, 1.):
        new = center+f*(energy-center)
        factors[f] = np.sqrt(new*(new+2.*sf.REST_EV)/(energy*(energy+2.*sf.REST_EV)))
    proposals = (factors[0.], factors[.25])
    if separate:
        phase = phase.copy()
        phase[:, 3:] *= np.repeat(factors[fraction], 2)[:, None]
        proposals = ()
    nets = [angular_quadrature(phase, weights, radius, run["emitted"], run["seed"],
             band_edges=plan["band_edges_mc"], proposal_scales=proposals)
            for run in plan["runs"]]
    emitted, current, parents, bands = (np.concatenate(xs) for xs in zip(*nets))
    pool_currents(current, [run["emitted"] for run in plan["runs"]])
    np.testing.assert_allclose(current.sum(), weights.sum(), rtol=1.e-12, atol=0.)
    if not separate and fraction != 1.:
        emitted[:, 3:] *= factors[fraction][parents, None]
    np.testing.assert_allclose(kinetic_eV(emitted), center+fraction*(energy[parents]-center),
                               rtol=1.e-11, atol=1.e-13)
    return emitted, current, parents, bands


class Recorder:
    """Retain the real path for a small display pool and 64-bit states for all rays."""
    def __init__(self, root, n, resolve_cap=True, cap_refinement=1,
                 column_spread=None, center=.30):
        self.root = root
        self.resolve_cap = resolve_cap
        self.cap_refinement = cap_refinement
        self.column_spread = column_spread
        self.center = center
        self.pool = min(n, 1536)
        self.start = monotonic()

    def tick(self, name, count):
        msg = f"{name} {count} {monotonic()-self.start:.1f}s"
        print(msg, flush=True)
        with (self.root/'progress.txt').open('a', encoding='utf8') as out:
            print(msg, file=out)

    def gun(self, phase, ef, bf, metal, scale, exit_z):
        n = len(phase)
        event = np.empty(n, np.int32)
        ends = np.empty((n, 10))
        self.z0 = np.unique(np.r_[0., np.geomspace(1.e-10, .002, 240),
                                  np.linspace(.002, .04, 251), np.linspace(.04, exit_z, 411)])
        for first in range(0, n, 4000):
            block = slice(first, first+4000)
            ev, states, xy = sf.transport(phase[block], ef, bf, metal, self.z0,
                                          self.pool if first == 0 else 0, scale, gun_exit_m=exit_z,
                                          resolve_cap=self.resolve_cap, cap_refinement=self.cap_refinement)
            if np.any(ev < -2):
                raise ArithmeticError(f"Unfinished gun ray at {first+np.flatnonzero(ev < -2)[0]}")
            if first == 0:
                self.first = xy
            ends[block], event[block] = states, ev
            self.tick('gun', first+len(ev))
        self.event = event
        self.exits = ends
        return event, ends

    def column(self, mesh, table, exits, indices, ids):
        z = mesh['z']
        initial, energy, field, scales, ep, r2, factor, polar = column_inputs(mesh, table, exits)
        self.axial_field_T = float(field[-1, 0, 0, 2])
        if self.column_spread is not None:
            # Ideal diagnostic only. Retain the freshly traced gun angles,
            # positions and weights. K-phi is the conserved quantity and ep
            # uses a 300 kV offset. Refer the target to the specimen axis.
            s = np.sum(initial[:, :2]**2, axis=1)
            j = np.searchsorted(r2, s, side="right")-1
            if np.any((j < 0) | (j >= len(r2)-1)):
                raise ValueError("Gun exit outside the electric field")
            phi = ep[0,j,0] + (s-r2[j])*ep[0,j,1]
            reference = 300000. + self.center - ep[-1,0,0]
            energy = phi + reference + self.column_spread*(energy-phi-reference)
        if not polar:
            raise ValueError("Expected polar FEM bore tables")
        inner = inner_coefficients(field)
        slots = np.full(len(z), -1, dtype=np.int64)
        slots[indices] = np.arange(len(indices))
        states = np.full((len(ids), len(indices), 5), np.nan)
        end = np.empty_like(initial)
        loss = np.empty(len(ids), np.int64)
        obs = np.unique(np.r_[0, np.searchsorted(z, np.arange(z[0], z[-1], .0002)),
                              indices, len(z)-1])
        self.z1 = z[obs]
        self.second = np.full((self.pool, len(obs), 2), np.nan, dtype=np.float32)
        for first in range(0, len(ids), 4000):
            block = slice(first, first+4000)
            sample = obs if first == 0 else np.array([0, len(z)-1], np.int64)
            final, stops, path = _trace_column(initial[block], energy[block], z, mesh['radius'],
                sample, field, scales, ep, r2, factor, polar, None, inner, slots, states[block])
            if np.any(stops < -1):
                raise ArithmeticError("Outside the validated column field")
            if first == 0:
                use = ids[block] < self.pool
                self.second[ids[block][use]] = path[use]
            end[block], loss[block] = final, stops
            self.tick('column', first+len(stops))
        return end, loss, dict(plane_z=z[indices], plane_states=states)

    def rays(self, c2, at):
        groups = np.where(self.event != -1, 0, np.where(~c2, 1, np.where(at, 3, 2)))[:self.pool]
        rows = []
        for g, n in [(0, 36), (1, 52), (2, 16), (3, 48)]:
            eligible = np.flatnonzero(groups == g)
            if len(eligible):
                rows.extend(eligible[np.linspace(0, len(eligible)-1, min(n,len(eligible)), dtype=int)])
        rows = np.sort(np.asarray(rows, int))
        z = np.r_[self.z0[:-1], self.z1]
        xy = np.concatenate((self.first[rows, :-1], self.second[rows]), axis=1)
        np.savez_compressed(self.root/'rays.npz', z_mm=z*1e3, xy_mm=xy*1e3,
                            ids=rows, groups=groups[rows])
        return len(rows), int(at[rows].sum())


class ParityRecorder(Recorder):
    """Run a field diagnostic without updating the installed field or excitation."""
    def column(self, mesh, table, exits, indices, ids):
        from inversion_study import winding_parity
        projected, self.projection = winding_parity(self.point, table, self.parity_case)
        return super().column(mesh, projected, exits, indices, ids)


def specimen_wave(root, end, current_uA, energy, ids, axial_field_T, bins, check=False):
    """Reconstruct the live accepted beam only, without changing the physical pupil."""
    from temsim.fem.diffraction import calculate_probe
    from scipy.ndimage import shift

    def evaluate(groups, pixels, pitch):
        wave = calculate_probe(end, current_uA, energy, ray_ids=ids, axial_field_T=axial_field_T,
                               energy_bins=groups, pixels=pixels, pitch_nm=pitch, phase_order=6,
                               include_residuals=True)
        image = wave.intensity
        for power in (image, wave.far_field):
            np.testing.assert_allclose(power.sum(), current_uA.sum(), rtol=1.e-10, atol=0.)
        # Reflection about the intensity centroid on a periodic FFT grid.
        # At even N the optical origin is N//2, not the midpoint of the array.
        inverted = np.roll(image[::-1, ::-1], (1, 1), axis=(0, 1))
        offset = np.asarray(wave.metrics["centroid_xy_nm"])[::-1]*2/pitch
        inverted = shift(inverted, offset, order=3, mode="grid-wrap")
        wave.metrics["inversion_tv"] = float(.5*np.abs(image-inverted).sum()/image.sum())
        wave.metrics["energy_bins_requested"] = groups
        return wave

    wave = evaluate(bins, 1024, .004)
    np.savez_compressed(root/"wave.npz", x_nm=wave.x_nm, intensity_uA=wave.intensity,
                        q_inv_nm=wave.q_inv_nm, far_field_uA=wave.far_field)
    _write(root/"wave.json", wave.metrics)
    if check:
        checks = [("pitch", bins, 1536, 4.096/1536), ("extent", bins, 1536, .004)]
        if bins > 1:
            checks.append(("groups", bins+2 if bins <= 62 else bins-2, 1024, .004))
        for label, groups, pixels, pitch in checks:
            extra = evaluate(groups, pixels, pitch)
            _write(root/("wave-"+label+".json"), extra.metrics)
            del extra
    return wave.metrics


def run(root, currents, seed, count, gun, column, *, resolve_cap=True, cap_refinement=1,
        tip_spread=None, column_spread=None, center=.30, separate=False, parity_case=None,
        winding_half_turn=False, wave_bins=None, wave_check=False):
    if wave_check and wave_bins is None:
        raise ValueError("Specify wave bins to check reconstruction")
    if wave_bins is not None and (type(wave_bins) is not int or not 1 <= wave_bins <= 64):
        raise ValueError("Select 1-64 specimen energy groups")
    if winding_half_turn and parity_case is not None:
        raise ValueError("Select either winding composition or a diagnostic intervention")
    if separate and tip_spread is None:
        raise ValueError("Independent stratification requires a tip spread control")
    if ((tip_spread is not None and column_spread is not None)
            or not np.isfinite(center) or center <= 0.
            or (column_spread is not None and not 0. <= column_spread <= 1.)):
        raise ValueError("Choose one spread control and a positive finite reference energy")
    root.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=root) as temp:
        point = sf.live_fields(Path(temp), settings=currents, winding_half_turn=winding_half_turn)
        request = sf.read(sf.input_file(point, "electrodes"))["request"]
        write_tip_source(point, Path(temp), request)
        plan = population_plan(fem_illumination_mode(point), count, seed=seed)
        radius = request["cathode_geometry"]["apex_radius_nm"]
        with np.load(Path(temp)/"tip-source.npz") as data:
            if tip_spread is None:
                phase, weight, parent = launch_population(data["phase"], data["weight_uA"], radius, plan)
                bands = np.full(count, -1, dtype=int)
            else:
                phase, weight, parent, bands = spread_launches(
                    data["phase"], data["weight_uA"], radius, plan, center, tip_spread,
                    separate=separate)
        phase, weight, identity = paired_tip_population(phase, weight, sampling=TIP_PAIR_SCHEMA)
        kind = Recorder if parity_case is None else ParityRecorder
        rec = kind(root, count, resolve_cap, cap_refinement, column_spread, center)
        if parity_case is not None:
            rec.point, rec.parity_case = point, parity_case
        rec.tick('emitted',len(phase))
        states, at, c2, dest, names, z = sf.trace_launches(
            point, request, phase, splits=column, gun_scale=.5/gun, recorder=rec)
        if names[-1]!='specimen' or np.any(at & ~c2):
            raise ValueError("Unexpected specimen or transmission")
        gates = {}
        for name, mask in [('emitted',np.ones(count,bool)),('gun',rec.event==-1),('C2',c2),('sample',at)]:
            gates[name] = dict(n=int(mask.sum()),pA=float(weight[mask].sum()*1e6),
                               one_sided=int(np.count_nonzero(mask[::2]!=mask[1::2])))
        n, arrivals = rec.rays(c2, at)
        end = states[at,-1,:4]
        probe = landing_metrics(end,weight[at],parent[at])
        both = at[::2] & at[1::2]
        even, odd = states[::2][both], states[1::2][both]
        mean = .5*(even+odd)
        def rms(v):
            return float(np.sqrt(np.average(np.sum(v*v,axis=1),weights=weight[::2][both])))
        stations = [dict(name=str(k),z_mm=float(z[j]),mid_pm=rms(mean[:,j,:2])*1e12,
                         slope_sum_mrad=rms(mean[:,j,2:4])*2e3) for j,k in enumerate(names)]
        spread = dict(tip_fraction=tip_spread, column_fraction=column_spread,
                      separate_strata=separate,
                      reference_offset_eV=center, source=energy_statistics(kinetic_eV(phase), weight),
                      sample=energy_statistics(states[at,-1,4], weight[at]))
        result = dict(gates=gates,seed=seed,gun=gun,column=column,field=point["solution_sha256"],spread=spread,
                      launch_sha=identity,currents=sf.read_controls(point['current_A']),
                      probe=probe,stations=stations,display=n,display_sample=arrivals,
                      resolve_cap=resolve_cap,cap_refinement=cap_refinement)
        if parity_case is not None:
            result.update(field=rec.projection['projected_array_sha256'], projection=rec.projection)
        if winding_half_turn:
            result["winding_half_turn"] = point["linear_composition"]["reference"]["winding_half_turn"]
        np.savez_compressed(root/'beam.npz',ids=np.flatnonzero(at),end=end,source=phase,
                            exit=rec.exits,event=rec.event,weights_pA=weight*1e6,
                            c2=c2,at=at,parent=parent,bands=bands,states=states,names=names,z_mm=z)
        _write(root/'summary.json',result)
        if wave_bins is not None:
            stats = specimen_wave(root, end, weight[at], states[at, -1, 4], np.flatnonzero(at),
                                  rec.axial_field_T, wave_bins, wave_check)
            rec.tick('wave', stats["rays"])
        rec.tick('complete',len(end))
        print(gates,probe,stations[-1],flush=True)


if __name__=='__main__':
    if hasattr(psutil,'BELOW_NORMAL_PRIORITY_CLASS'):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    cli.add_argument('currents',type=Path)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--count',type=int,default=100000)
    cli.add_argument('--gun',type=int,default=8,choices=(1,2,4,8,16,32))
    cli.add_argument('--column',type=int,default=4,choices=(1,2,4,8))
    cli.add_argument('--cap-refinement',type=int,default=1,
                     help="Additional step divisor up to z=2 nm for a convergence check")
    cli.add_argument('--midpoint-cap', action='store_true',
                     help="Diagnostic control with the original midpoint electric field")
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--tip-spread', type=float, choices=(0., .25, 1.),
                       help="Tip kinetic-energy spread fraction with paired angular sampling")
    group.add_argument('--column-spread', type=float,
                       help="Ideal column-only control preserving actual gun-exit positions and slopes")
    cli.add_argument('--separate-strata', action='store_true',
                     help="Recompute angular strata for this tip energy law independently")
    cli.add_argument('--center-eV', dest='center', type=float, default=.30,
                     help="Tip energy, or target energy above 300 keV on the specimen axis")
    cli.add_argument('--parity-case', choices=('winding', 'winding_hp1', 'winding_tl22', 'winding_both'),
                     help='Diagnostic half-turn projection on individual signed winding fields')
    cli.add_argument('--winding-half-turn',action='store_true',help='Compose signed projected FEM responses')
    cli.add_argument('--wave-bins', type=int, help='Fit a sixth-order coherent pupil in each energy group')
    cli.add_argument('--wave-check', action='store_true', help='Also check FFT grid and energy grouping')
    a=cli.parse_args()
    run(a.output.resolve(),sf.read(a.currents),a.seed,a.count,a.gun,a.column,
        resolve_cap=not a.midpoint_cap,cap_refinement=a.cap_refinement,
        tip_spread=a.tip_spread,column_spread=a.column_spread,center=a.center,
        separate=a.separate_strata,parity_case=a.parity_case,winding_half_turn=a.winding_half_turn,
        wave_bins=a.wave_bins,wave_check=a.wave_check)
