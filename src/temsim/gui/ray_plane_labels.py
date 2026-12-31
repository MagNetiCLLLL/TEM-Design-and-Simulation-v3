"""Horizontal optical landmarks that stay legible at full-column scale."""

import pyqtgraph as pg
import numpy as np


def thin_projection_labels(state):
    """Return first-order receiver metrics and real specimen conjugates.

    Use the captured transfer, independent of the sampled beam waists.
    A line focus in one meridian alone is not a point image.
    """
    from temsim.thin_projector import POSTFIELD, applied_receiver, supports_thin_projector
    if (not supports_thin_projector(state)
            or POSTFIELD not in getattr(state, "thin_lens_planes", {})):
        return "", ()
    from temsim.physics.thin_optics import capture_thin_actions
    from temsim.optics.direct_alignment import diffraction_transfers
    receiver = applied_receiver(state)
    camera_plane = receiver == "camera" or (receiver == "stem" and state.projector_mode == "image")
    z_end = float((state.camera if camera_plane else state.fluorescent_screen).z_mm)
    try:
        planes = sorted({a.z_mm for a in capture_thin_actions(state)
                         if state.sample.z_mm < a.z_mm < z_end} | {z_end})
        maps = diffraction_transfers(state, planes)
        target = maps[z_end]
        if state.projector_mode != "image":
            if np.linalg.norm(target.j_img) > 1.e-7:
                return "", ()
            lengths = np.linalg.svd(target.j_diff_m_per_rad, compute_uv=False) * 1000.
            if not np.allclose(lengths, lengths[0], rtol=1.e-7):
                return "", ()
            return f" · {lengths[0]:.6g} mm camera length", ()
        images = []
        for z, next_z in zip(planes, planes[1:]):
            b, d = maps[z].j_diff_m_per_rad, maps[z].k_diff
            if not np.any(d):
                continue
            dz = -np.sum(b*d) / np.sum(d*d)
            focus = z + 1000.*dz
            if (z < focus <= next_z and focus < z_end - 1.e-5
                    and np.linalg.norm(b + dz*d) < 1.e-10):
                images.append(float(focus))
        scale = np.linalg.svd(target.j_img, compute_uv=False)
        label = f" · {len(images)} intermediate images"
        if (np.linalg.norm(target.j_diff_m_per_rad) < 1.e-10
                and np.allclose(scale, scale[0], rtol=1.e-7)):
            label += f" · {scale[0]:,.6g}×"
        return label, tuple(images)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        # Unqualified edited optics still have a viewable particle trace.
        return "", ()


_SHORT = {
    "feg_tip": "Tip", "feg_electrostatic_lens": "Gun lens", "thermionic_gun_lens": "Gun lens",
    "condenser_lens_1": "C1", "condenser_lens_2": "C2", "condenser_lens_3": "C3",
    "adapter_lens": "ADL", "mini_condenser": "Mini", "objective_lens": "OL",
    "diffraction_lens": "DL", "intermediate_lens": "IL",
    "projector_lens_1": "P1", "projector_lens_2": "P2",
    "probe_tl22_lens": "TL22", "probe_tl21_lens": "TL21", "probe_tl12_lens": "TL12",
    "image_tl11_lens": "TL11", "image_tl12_lens": "TL12", "image_tl21_lens": "TL21",
    "image_tl22_lens": "TL22", "image_adapter_lens": "Image ADL",
    "flu_screen": "Screen", "haadf": "HAADF", "df": "DF", "bf": "BF", "camera": "Camera",
}
_LANDMARKS = {"Tip", "C1", "C2", "C2 aperture", "C2 Aperture", "C3", "Specimen", "OL · specimen",
              "Screen", "Camera", "HAADF", "DL", "IL", "P1", "P2"}


def short_name(key, text):
    """Keep distinct mechanical and virtual references explicit."""
    for suffix in (" [optical]", " [mechanical]", " [virtual reference]"):
        if key in _SHORT and text.endswith(suffix):
            return _SHORT[key] + suffix
    return _SHORT.get(key, text)


def label_options(colour, *, bottom=False, position=None):
    return {"color": colour, "position": (.04 if bottom else .985) if position is None else position,
            "fill": pg.mkBrush(5, 8, 22, 185), "anchors": [(.5, int(bottom))]*2}


def position_plane_labels(view, entries, *, bottom_rows=2):
    """Allocate rows in plot pixels. Skip crowded captions without removing their lines."""
    lo, hi = view.viewRange()[0]
    if hi <= lo or view.height() <= 0:
        return
    occupied = {}
    candidates = []
    for label, z, priority in entries:
        if not lo <= z <= hi:
            if label.isVisible():
                label.setVisible(False)
            continue
        rank = 0 if label.format in _LANDMARKS else 1 if priority else 2
        candidates.append((rank, z, label))
    for _, z, label in sorted(candidates, key=lambda row: row[:2]):
        x = (z-lo) * view.width() / (hi-lo)
        bottom = label.anchors[0][1]
        width = label.boundingRect().width()
        height = max(18., label.boundingRect().height() + 1.)
        anchor = .5 if width <= 0 else min(.5, x / width)
        if x + (1-anchor)*width > view.width() and width <= view.width():
            anchor = 1. - (view.width()-x)/width
        left, right = x-anchor*width-2., x+(1-anchor)*width+2.
        rows = min(bottom_rows if bottom else 4, max(1, int(view.height()*.32/height)))
        start, end = label.line.span
        for row in range(rows if end > start and width <= view.width() else 0):
            spans = occupied.setdefault((bottom, row), [])
            if all(right < a or left > b for a, b in spans):
                offset = (3. + row*height) / view.height()
                relative = ((offset if bottom else 1.-offset) - start)/(end - start)
                if not 0 <= relative <= 1:
                    continue
                spans.append((left, right))
                label.anchors = [(anchor, bottom)]*2
                if not label.isVisible():
                    label.setVisible(True)
                label.setPosition(relative)
                break
        else:
            if label.isVisible():
                label.setVisible(False)
