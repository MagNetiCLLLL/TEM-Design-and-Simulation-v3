"""Reusable axisymmetric nonlinear P1 circuit for simultaneous winding drives.

The Newton matrix is shared by all differential winding responses. These
responses are local derivatives, never a superposable field basis. The air
block is constant. Only iron contributions are reassembled each iteration.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse.linalg import splu

from temsim.magnetic_materials import BHCurve, MU0


@dataclass(frozen=True)
class CircuitState:
    currents: np.ndarray
    potential: np.ndarray
    derivative: np.ndarray
    relative_residual: float
    iterations: int
    peaks_t: dict


class CoupledCircuit:
    def __init__(self, mesh, labels, materials, densities):
        self.mesh = mesh
        self.curves = {key: BHCurve(value) for key, value in materials.items()}
        labels = np.asarray(labels)
        if (labels.shape != (len(mesh.triangles),) or labels.dtype.kind not in 'iu'
                or np.any((labels < -1) | (labels >= len(materials)))):
            raise ValueError("Invalid magnetic region labels")
        iron = labels >= 0
        densities = np.asarray(densities, float)
        if (densities.ndim != 2 or densities.shape[1] != len(iron) or not len(densities)
                or not np.isfinite(densities).all() or np.any(densities[:, iron])):
            raise ValueError("Invalid current packs or overlap with iron")
        self.loads = np.column_stack([mesh.forcing(j)[mesh.free] for j in densities])
        if np.any(np.linalg.norm(self.loads, axis=0) == 0):
            raise ValueError("Unresolved winding")
        self.regions = {key: labels[iron] == i for i, key in enumerate(materials)}
        self.iron = iron
        self.weights = mesh.weights[iron]
        self.curl = mesh.curl[iron]
        self.triangles = mesh.triangles[iron]
        self.rows = np.repeat(self.triangles, 3, axis=1).ravel()
        self.cols = np.tile(self.triangles, (1,3)).ravel()
        air = np.zeros((len(iron), 3, 3))
        air[~iron] = np.einsum('tqci,tqcj,tq->tij',mesh.curl[~iron],mesh.curl[~iron],mesh.weights[~iron]/MU0)
        self.air = mesh.assemble_matrix(air)[mesh.free][:, mesh.free].tocsc()
        self.air.eliminate_zeros()

    def flux(self, potential):
        return np.einsum('tqci,ti->tqc', self.curl, potential[self.triangles])

    def constitutive(self, magnitude, *, strict):
        nu = np.empty_like(magnitude)
        slope = np.empty_like(magnitude)
        for name, curve in self.curves.items():
            mask = self.regions[name]
            b = magnitude[mask]
            h, d = curve.evaluate(b, allow_iteration_extension=not strict)
            nu[mask] = np.divide(h, b, out=d.copy(), where=b>0.)
            slope[mask] = d
        return nu, slope

    def _factor(self, flux, b, nu, slope):
        from scipy.sparse import coo_matrix
        m = self.mesh
        local = np.einsum('tqci,tqcj,tq->tij',self.curl,self.curl,self.weights*nu)
        unit = np.divide(flux,b[:,:,None],out=np.zeros_like(flux),where=b[:,:,None]>0.)
        proj = np.einsum('tqci,tqc->tqi', self.curl, unit)
        local += np.einsum('tqi,tqj,tq->tij',proj,proj,self.weights*(slope-nu))
        metal = coo_matrix((local.ravel(),(self.rows,self.cols)),shape=(m.size,m.size)).tocsc()
        return splu(self.air + metal[m.free][:,m.free], permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.)

    def solve(self, currents, *, initial=None, tolerance=1.e-8, max_iterations=70):
        """Minimize magnetic energy with a bracketed directional derivative search."""
        m = self.mesh
        x = np.asarray(currents,float)
        if (x.shape != (self.loads.shape[1],) or not np.isfinite(x).all()
                or not 0 < tolerance <= 1.e-5 or max_iterations < 1):
            raise ValueError("Invalid nonlinear excitation or tolerance")
        rhs = self.loads@x
        scale = max(1.e-15,np.linalg.norm(rhs))
        u = np.zeros(m.size)
        if initial is not None and np.any(rhs):
            guess = np.asarray(initial,float)
            if guess.shape != u.shape or not np.isfinite(guess).all():
                raise ValueError("Invalid nonlinear initial condition")
            u[m.free] = guess[m.free]
        for i in range(max_iterations+1):
            flux = self.flux(u)
            b = np.linalg.norm(flux,axis=2)
            nu,slope = self.constitutive(b,strict=False)
            g = np.einsum('tqci,tqc,tq->ti',self.curl,flux,self.weights*nu)
            air = self.air@u[m.free] - rhs
            residual = air + np.bincount(self.triangles.ravel(),g.ravel(),minlength=m.size)[m.free]
            error = float(np.linalg.norm(residual)/scale)
            if error <= tolerance:
                self.constitutive(b,strict=True)
                factor = self._factor(flux,b,nu,slope)
                deriv = np.zeros((m.size,len(x)))
                deriv[m.free] = factor.solve(self.loads)
                peaks = {key: float(np.max(b[mask],initial=0.)) for key,mask in self.regions.items()}
                return CircuitState(x.copy(),u,deriv,error,i,peaks)
            if i == max_iterations:
                break
            factor = self._factor(flux,b,nu,slope)
            du = np.zeros_like(u)
            dx = factor.solve(-residual)
            du[m.free] = dx
            start = float(dx@residual)
            if not np.isfinite(start) or start >= 0:
                raise ValueError("No descent direction for magnetic energy")
            df = self.flux(du)
            air0, air1 = float(dx@air), float(dx@(self.air@dx))
            # A convex energy has a monotone derivative. Accept a full
            # Newton step whenever the overshoot is small.
            def derivative(alpha):
                trial = flux + alpha*df
                v,_ = self.constitutive(np.linalg.norm(trial,axis=2),strict=False)
                return air0 + alpha*air1 + np.einsum('tqc,tqc,tq->',trial,df,v*self.weights)
            alpha = 1.
            if derivative(alpha) > -.2*start:
                lo,hi = 0.,1.
                for _ in range(26):
                    alpha = .5*(lo+hi)
                    value = derivative(alpha)
                    if abs(value) <= -.05*start:
                        break
                    if value < 0:
                        lo = alpha
                    else:
                        hi = alpha
            u += alpha*du
        raise ValueError(f"Nonlinear circuit did not converge in {max_iterations} steps (residual {error:.4g})")
