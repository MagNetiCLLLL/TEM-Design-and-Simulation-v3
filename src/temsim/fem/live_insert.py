"""Recombine the installed image relay on its original joint FEM and RK nodes."""
from __future__ import annotations

import numpy as np

from . import image_bore, image_cartridge, image_drives
from .image_column import ROUND


class LiveInsert:
    """Own only immutable unit fields, plus scratch rows for the installed cartridge."""

    def __init__(self, field, nodes, retained, currents, hexes):
        self.field = field
        spec = field.meta["image_insert"]
        if self.unpack(currents) != image_drives.read(spec):
            raise ValueError("Image current capture differs from its projector")
        fields = retained["fields"]
        self.round = tuple(image_bore.round_profiles(field.z_mm, fields))
        self.harmonics = tuple(image_bore.components(nodes, fields))
        self.bare = retained["bare"]
        # Never threshold a fringe. A changed winding contributes only where
        # its unit field is nonzero at one or more of the native radii.
        self.support = {}
        for j, key in enumerate(field.names):
            unit = self.bare if key == "OL" else field.bz_t_per_a_r[:, :, j]
            self.support[key] = np.any(unit != 0., axis=1)
        local = retained["local"]
        ol = currents["OL"]
        prepared = retained.pop("cartridge_profiles", None)
        self.ix, self.tubes = prepared if prepared is not None else image_cartridge.profiles(field, ol, local)
        self.amps = np.r_[1., [spec["cartridge_A"][k] for k in image_cartridge.COILS]]
        # The 42 independent cartridge drives stay fixed. The powered main
        # changes both the bare field and the response of the insert iron.
        self.main = dict(local, coils=local["coils"][:, :, :0])
        main = image_cartridge.profiles(field, ol, self.main)[1]
        if not np.array_equal(main.view(np.uint64), self.tubes[:, :, :1].view(np.uint64)):
            self.main = local  # Preserve the reference solve on other LAPACK builds.
        self.tube_current = ol
        for ix, values in self.rows(currents):
            if not np.array_equal(values.view(np.uint64), field.bz_t_per_a_r[ix, :, 0].view(np.uint64)):
                raise ValueError("Projected round lens basis differs from its installed field")
        if not np.array_equal(self.multipoles(currents, hexes), hexes):
            raise ValueError("Image multipoles differ from the installed field")

    @staticmethod
    def unpack(currents):
        return {k: currents[label] for k, label in image_drives.LABELS.items()}

    def rows(self, currents, old=None, affected=None):
        """Use the same operation order as image_cartridge.apply and with_transfer."""
        ol = currents["OL"]
        if not ol:
            raise ValueError("The installed projector requires a powered objective")
        # A transfer-only edit needs no new OL cartridge or unrelated coils.
        # Reapply a fixed insert if another round lens changed a shared row.
        def needed(key, ix):
            return old is None or ol != old["OL"] or currents[key] != old[key] or affected[ix].any()

        if needed("OL", self.ix):
            # The checked profiles already include the capture's main current.
            if self.tube_current != ol:
                self.tubes[:, :, 0] = image_cartridge.profiles(self.field, ol, self.main)[1][:, :, 0]
                self.tube_current = ol
            tube = self.bare[self.ix].copy()
            tube[:, :13] += (self.tubes @ self.amps)/ol
            yield self.ix, tube
        for k, (ix, profile) in zip(ROUND, self.round, strict=True):
            # Transfer intervals are disjoint and downstream of the cartridge.
            if not needed(image_drives.LABELS[k], ix):
                continue
            tube = self.bare[ix].copy()
            scale = currents[image_drives.LABELS[k]]/ol
            tube[:, :13] += scale*profile
            tube[:, 13:] += scale*profile[:, -1:]
            yield ix, tube

    def update(self, old, new, previous, hexes):
        round_keys = ("OL", *(image_drives.LABELS[k] for k in ROUND))
        changed = any(old[k] != new[k] for k in round_keys)
        z = [k for k in self.field.names if old[k] != new[k]]
        bz = None
        if changed or z:
            amps = np.array([new[k] for k in self.field.names])
            field = self.field
            bz = previous.copy()
            affected = np.zeros(len(bz), dtype=bool)
            for key in z:
                # A sign change can even change the sign bit on an exact zero.
                affected |= self.support[key] if np.signbit(old[key]) == np.signbit(new[key]) else True
            if z:
                edges = np.flatnonzero(np.diff(affected, prepend=False, append=False))
                for first, last in edges.reshape(-1, 2):
                    bz[first:last] = field.bz_t_per_a_r[first:last] @ amps
            # Restore the true transfer currents, including when a changed
            # downstream lens overlaps a previously tuned insert row.
            for ix, values in self.rows(new, old, affected):
                unit = field.bz_t_per_a_r[ix]
                if not np.array_equal(values[:, 0] != 0., unit[:, 0, 0] != 0.):
                    raise ValueError("Changed transport support requires full projection")
                unit[:, :, 0] = values
                bz[ix] = unit @ amps
        poles = image_drives.POLAR+image_drives.PAIRED
        if any(old[image_drives.LABELS[k]] != new[image_drives.LABELS[k]] for k in poles):
            return bz, self.multipoles(new, hexes)
        return bz, None

    def multipoles(self, currents, hexes):
        # Preserve the pole tags and phase convention of image_bore.multipoles.
        result = hexes.copy()
        result[:, 3:] = 0.
        for key, (ix, basis) in zip(image_drives.POLAR+image_drives.PAIRED, self.harmonics, strict=True):
            amp = currents[image_drives.LABELS[key]]
            result[ix, 3:7] += basis.real*amp
            result[ix, 7:] += basis.imag*amp
        return result
