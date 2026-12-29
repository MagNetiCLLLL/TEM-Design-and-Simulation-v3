"""Dose accounting and independent native-frame replay of translated exposures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.constants import elementary_charge

from .camera_counts import count_camera
from .tem_camera import digest


BINS = 128
SIDE = 2048
GRID = tuple((i,j) for j in range(-4,5,2) for i in range(-4,5,2))
FRAME_KEYS = ("frames","vacuum","diffraction","blank_diffraction")
LABELS = ("incident","unresolved","blocked","missed","detected")
SCHEMA = "normal-b-si-stage-exposure-v1"


def population(report, *, high_statistics=False):
    """Check actual specimen arrivals, keeping the emission and dose ledgers distinct."""
    n, arrivals = report["emitted"], report["sample"]
    if n < 100_000 or not 0 < arrivals <= n:
        raise ValueError("A complete source trace of at least 100,000 launches is required")
    if high_statistics and arrivals <= 2_000_000:
        raise ValueError("The high-statistics exposure needs over 2,000,000 specimen arrivals")
    sampling = report.get("source_sampling",{})
    info = dict(emitted=n,specimen_rays=arrivals,high_statistics=bool(high_statistics),
                source_method=sampling.get("method"))
    if report.get("schema")=="dual-normal-pool-v1":
        runs = sampling["runs"]
        sectors = sampling["azimuths"]
        if (not runs or sectors < 1 or len({r["seed"] for r in runs})!=len(runs)
                or sum(r["launches"] for r in runs)!=n
                or sum(r["sample"] for r in runs)!=arrivals
                or sampling["base_count"]*sectors!=n
                or sampling["base_arrivals"]*sectors!=arrivals
                or not np.isclose(np.mean([r["sample_pA"] for r in runs]),
                                  report["sample_nA"]*1000.,rtol=1.e-10,atol=0.)):
            raise ValueError("Inconsistent sampling or current among the pooled launches")
        info.update(azimuths=sectors,base_launches=sampling["base_count"],
                    base_arrivals=sampling["base_arrivals"],distinct_parents=sampling["distinct_parents"],
                    runs=runs,scope="The angular quadrature is correlated within each base ray. "
                                    "The complete launches contribute their mean source current.")
    return info


def illumination_statistics(rays,channels):
    """Measure energy grouping error and the range of effective ray counts."""
    w,energy = rays["current_uA"], rays["energy_eV"]
    current = np.array([c["current_uA"] for c in channels])
    centres = np.array([c["energy_eV"] for c in channels])
    if (len(channels)!=BINS or not np.all(current>0.) or not np.all(np.diff(centres)>0.)
            or sum(c["rays"] for c in channels)!=len(w)
            or not np.isclose(current.sum(),w.sum(),rtol=1.e-12,atol=0.)):
        raise ValueError("The energy groups do not account for all specimen arrivals")
    mean = np.average(energy,weights=w)
    if abs(np.average(centres,weights=current)-mean)>2.e-8:
        raise ValueError("Mean kinetic energy changed during grouping")
    variance = np.average((energy-mean)**2,weights=w)
    between = np.average((centres-mean)**2,weights=current)
    if not 0.<between<=variance+1.e-9:
        raise ValueError("Invalid grouped energy variance")
    counts = [ch["rays"] for ch in channels]
    effective = [ch["effective_rays"] for ch in channels]
    return dict(mean_eV=float(mean),sd_eV=float(np.sqrt(variance)),grouped_sd_eV=float(np.sqrt(between)),
                within_group_sd_eV=float(np.sqrt(max(0.,variance-between))),
                rays_range=[min(counts),max(counts)],effective_range=[min(effective),max(effective)],
                scope="Current-weighted ray statistics. Effective counts measure weight concentration only.")


def shifts(calibration,pitch_um):
    """Signed nominal specimen displacement producing a positive lab displacement."""
    scale = calibration["a"]*np.exp(1j*calibration["rotation_rad"])
    value = np.array([complex(x,y) for x,y in GRID])*pitch_um*1000./scale
    return np.column_stack((value.real,value.imag))


def frame_table(rows):
    return [*rows["frames"],*rows["vacuum"],rows["diffraction"],rows["blank_diffraction"]]


class Counter:
    """One independent physical shot for each position and beam condition.

    Poisson thinning makes independent draws for the energy components
    equivalent to one Poisson draw followed by a multinomial energy split.
    """
    def __init__(self,stage,seed,exposure_ms):
        self.ms = exposure_ms
        self.ids = []
        self.multiplicity = []
        self.bounds = [0]
        self.counts = []
        self.probability = []

        def row(i,j):
            return dict(seed=seed+BINS*i,shift_px=list(GRID[j]),shift_nm=stage[j].tolist())

        n = len(GRID)
        self.rows = dict(frames=[row(i,i) for i in range(n)],
                         vacuum=[row(i+n,i) for i in range(n)],
                         diffraction=row(n*2,n//2),blank_diffraction=row(n*2+1,n//2))
        self.ordered = frame_table(self.rows)

    def add(self,k,current_pa,probability,transmitted):
        """Draw counts on the computed square support inside the full camera."""
        i = len(self.counts)%len(self.ordered)
        if k != len(self.counts)//len(self.ordered) or not 0<=k<BINS:
            raise ValueError("Unexpected exposure order")
        frame = self.ordered[i]
        n = len(probability)
        # Camera response outside the simulation support is zero. Optical
        # support is checked by enlarging the window on one coherent state.
        if (not 0<n<=SIDE or n%2 or probability.min() < -1.e-12 or not .95<transmitted<=1.+1.e-9):
            raise ValueError("Invalid probability or unresolved current")
        p = np.maximum(probability,0.)
        passed = p.sum()
        if passed>transmitted+1.e-9:
            raise ValueError(f"Camera overdraw at group {k}, frame {i}: {passed} > {transmitted}")
        _,events,stats = count_camera(
            p,current_pa=current_pa,exposure_ms=self.ms,seed=frame["seed"]+k,
            unresolved=max(0.,1.-transmitted),blocked=max(0.,transmitted-passed),missed=0.)
        y,x = np.divmod(events["pixel_id"],n)
        start = (SIDE-n)//2
        ids = (y+start)*SIDE+(x+start)
        runs = events["multiplicity"]
        if len(runs) and runs.max()>=2**32:
            raise OverflowError("Native counter overflow")
        self.ids.append(ids.astype(np.uint32))
        self.multiplicity.append(runs.astype(np.uint32))
        self.bounds.append(self.bounds[-1]+len(ids))
        self.counts.append([stats["counts"][j] for j in LABELS])
        self.probability.append([stats["probability"][j] for j in LABELS[1:]])

    def finish(self):
        n = len(self.ordered)
        if len(self.counts)!=BINS*n:
            raise ValueError("Incomplete exposure series")
        events = dict(pixel_id=np.concatenate(self.ids),multiplicity=np.concatenate(self.multiplicity),
                      offsets=np.asarray(self.bounds),counts=np.asarray(self.counts).reshape(BINS,n,5),
                      probability=np.asarray(self.probability).reshape(BINS,n,4))
        for row,counts in zip(self.ordered,events["counts"].sum(axis=0),strict=True):
            row["counts"] = dict(zip(LABELS,counts.tolist(),strict=True))
        return events,self.rows


def recount(events,rows):
    """Rebuild full frames only from the recorded pixel addresses and multiplicities."""
    counts = events["counts"]
    p = events["probability"]
    n = len(rows)
    offsets = events["offsets"]
    ids = events["pixel_id"]
    runs = events["multiplicity"]
    if (counts.shape!=(BINS,n,5) or p.shape!=(BINS,n,4)
            or any(q.dtype.kind not in "iu" or np.any(q<0) for q in (counts,offsets,ids,runs))
            or np.any(p<0.) or not np.allclose(p.sum(axis=2),1.,atol=1.e-9,rtol=0.)
            or np.any((p==0.) & (counts[:,:,1:]!=0)) or counts.max()>=2**32
            or np.any(counts[:,:,0]!=counts[:,:,1:].sum(axis=2))
            or offsets.shape!=(BINS*n+1,) or offsets[0]!=0 or offsets[-1]!=len(ids)
            or np.any(offsets[1:]<offsets[:-1]) or np.any(ids>=SIDE**2)
            or runs.shape!=ids.shape or runs.ndim!=1 or np.any(runs==0)):
        raise ValueError("Invalid energy-resolved count ledger")
    totals = counts.sum(axis=0)
    canvas = np.zeros((n,SIDE*SIDE),np.uint32)
    for j,row in enumerate(rows):
        if row["counts"]!=dict(zip(LABELS,totals[j].tolist(),strict=True)) or totals[j,-1]>=2**32:
            raise ValueError("Frame total or dynamic range mismatch")
        for k in range(BINS):
            i = k*n+j
            sl = slice(offsets[i],offsets[i+1])
            pixels = ids[sl]
            if np.any(pixels[1:]<=pixels[:-1]) or runs[sl].sum()!=counts[k,j,-1]:
                raise ValueError("Energy component and raw events disagree")
            canvas[j,pixels] += runs[sl]
    return canvas.reshape(n,SIDE,SIDE)


def save_scan(folder,metadata,counter,radial):
    events,rows = counter.finish()
    frames = recount(events,frame_table(rows))
    n = len(GRID)
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/"events.npz",**events)
    np.savez_compressed(folder/"scan.npz",si=frames[:n],vacuum=frames[n:2*n],
                        diffraction=frames[-2],blank_diffraction=frames[-1],
                        **{k:radial[k] for k in ("u_rad","x_mm","y_mm","energy_eV")})
    metadata.update(rows,schema=SCHEMA,files={f:digest(folder/f) for f in ("events.npz","scan.npz")},
                    counts_order=LABELS,probability_order=LABELS[1:],
                    event_order="Energy first, then all Si positions, all vacuum positions, "
                                "centred Si diffraction, centred vacuum diffraction. "
                                "Per-component seed equals the frame seed plus the zero-based energy index. "
                                "Native pixel_id = row * 2048 + column. Row zero is negative camera Y.")
    (folder/"scan.json").write_text(json.dumps(metadata,allow_nan=False,indent=2)+"\n",encoding="utf8")


def verify_scan(folder):
    """Check the optical and current metadata and independently replay every hit."""
    folder = Path(folder)
    meta = json.loads((folder/"scan.json").read_bytes())
    if (meta["schema"]!=SCHEMA or any(meta["files"][f]!=digest(folder/f) for f in ("events.npz","scan.npz"))
            or len(meta["channels"])!=BINS):
        raise ValueError("Invalid or incomplete exposure series")
    pr = meta["projection"]
    if "population" in meta:
        info = meta["population"]
        if (info["emitted"] != meta["emitted"] or info["specimen_rays"] != meta["specimen_rays"]
                or not 0 < meta["specimen_rays"] <= meta["emitted"]
                or info["high_statistics"] and meta["specimen_rays"] <= 2_000_000):
            raise ValueError("Mismatched ray population")
    cal = pr["imaging"]["calibration"]
    coords = shifts(cal,pr["imaging"]["geometry"]["pitch_um"])
    energies = np.array([v["energy_eV"] for v in meta["channels"]])
    masses = np.array([v["current_uA"] for v in meta["channels"]])*1.e6
    if (not np.all(np.diff(energies)>0.) or not np.all(masses>0.)
            or not np.isclose(masses.sum(),meta["current_pa"],rtol=1.e-12)
            or sum(v["rays"] for v in meta["channels"])!=meta["specimen_rays"]
            or len(cal["intermediate_planes"]["images"])!=4 or abs(abs(cal["a"])-100000.)>.02
            or abs(abs(pr["diffraction"]["calibration"]["b_mm"])-50.)>1.e-3):
        raise ValueError("Unmatched illumination or camera optics")
    for key in FRAME_KEYS[:2]:
        if (len(meta[key])!=len(GRID) or not np.array_equal([r["shift_px"] for r in meta[key]],GRID)
                or not np.allclose([r["shift_nm"] for r in meta[key]],coords,atol=1.e-12,rtol=0.)):
            raise ValueError("Invalid specimen coordinates")
    rows = frame_table(meta)
    if np.any(np.diff([row["seed"] for row in rows])<BINS):
        raise ValueError("Repeated shot seeds")
    with np.load(folder/"events.npz",allow_pickle=False) as raw:
        events = dict(raw)
    rebuilt = recount(events,rows)
    counts = events["counts"]
    for j,row in enumerate(rows):
        for k,current in enumerate(masses):
            expected = current*meta["exposure_ms"]*(1.e-15/elementary_charge)
            rng = np.random.default_rng(row["seed"]+k)
            incident = rng.poisson(expected)
            if incident!=counts[k,j,0]:
                raise ValueError("Wrong source dose for this energy and exposure")
            # Reproduce the physical loss draw from the recorded probabilities
            # independently of the pixel ID replay. The largest category is
            # last in the sampler so impossible outcomes remain exactly zero.
            p = events["probability"][k,j]
            order = np.arange(len(p))
            largest = int(np.argmax(p))
            order[[largest,-1]] = order[[-1,largest]]
            if not np.array_equal(rng.multinomial(incident,p[order]),counts[k,j,1:][order]):
                raise ValueError("Camera losses or hits disagree with the recorded transfer probabilities")
    with np.load(folder/"scan.npz",allow_pickle=False) as data:
        arrays = dict(data)
    i = 0
    for key in ("si","vacuum","diffraction","blank_diffraction"):
        native = arrays[key]
        subset = native if native.ndim==3 else native[None]
        if (native.dtype!=np.uint32 or not np.array_equal(subset,rebuilt[i:i+len(subset)])):
            raise ValueError("Camera pixels differ from counted arrivals")
        i += len(subset)
    if i!=len(rows) or float(arrays["energy_eV"])!=energies[meta["representative_group"]]:
        raise ValueError("Mismatched camera frame or diffraction reference")
    return meta,arrays
