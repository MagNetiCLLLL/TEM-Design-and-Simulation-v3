"""Shared presentation for a longitudinal ray diagram, independent of its solver."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QSplitter, QWidget,
)

from temsim.gui.compact_status_label import CompactStatusLabel
from temsim.gui.input_policy import WheelSafeDoubleSpinBox
from temsim.gui.projection_angle_controls import ProjectionAngleControls, VIEW_OPTION_BUTTON_STYLE


POSITION_TAB = "Position X-Y"
OBSERVATION_TAB = "Beam observation"


def ray_heading():
    heading = CompactStatusLabel("Electron ray paths")
    font = heading.font()
    font.setBold(True)
    font.setPointSize(font.pointSize() + 2)
    heading.setFont(font)
    return heading


def view_button(text, name, hint, *, checked=False):
    button = QPushButton(text)
    button.setObjectName(name)
    button.setCheckable(checked)
    button.setChecked(checked)
    button.setToolTip(hint)
    button.setStyleSheet(VIEW_OPTION_BUTTON_STYLE)
    button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    return button


def beam_toggle(name):
    return view_button("Beam analysis", name, "Show or hide the right-hand beam panel.", checked=True)


def ray_splitter(name, paths, beam):
    paths.setMinimumWidth(540)
    beam.setMinimumWidth(340)
    beam.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
    splitter = QSplitter(Qt.Horizontal)
    splitter.setObjectName(name)
    splitter.setChildrenCollapsible(False)
    splitter.setHandleWidth(7)
    selector = f"QSplitter#{name}::handle:horizontal"
    splitter.setStyleSheet(
        selector + " { background: #334155; border-left: 1px solid #64748b;"
        " border-right: 1px solid #0f172a; }"
        + selector + ":hover { background: #2563eb; border-left-color: #60a5fa; }"
    )
    splitter.setToolTip("Drag the vertical separator to resize Ray Diagram and Beam analysis.")
    splitter.addWidget(paths)
    splitter.addWidget(beam)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 1)
    splitter.setSizes((1350, 450))
    return splitter


class RayViewBar(QScrollArea):
    """Keep common viewing actions in the same order at every window width."""

    def __init__(self, prefix, *extra_controls):
        super().__init__()
        self.setObjectName(prefix + "ControlRowScroll")
        panel = QWidget()
        panel.setObjectName(prefix + "ControlRow")
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        self.angle = ProjectionAngleControls()
        self.fit = view_button("Fit rays", prefix + "Fit", "Fit the full ray diagram.")
        self.references = view_button("References", prefix + "References",
                                      "Show reference planes and component markers.", checked=True)
        self.crossovers = view_button("Crossovers", prefix + "Crossovers",
                                      "Show measured beam waists.", checked=True)
        self.arrivals = QCheckBox("Specimen arrivals only")
        self.arrivals.setToolTip("Hide intercepted incident rays. This filter does not change the calculation or current.")
        for widget in (self.angle, self.fit, self.references, self.crossovers, self.arrivals, *extra_controls):
            row.addWidget(widget)
        panel.adjustSize()
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(False)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setWidget(panel)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; border: none; }"
            "QScrollBar:horizontal { height: 12px; }"
        )
        self.horizontalScrollBar().rangeChanged.connect(self._resize_strip)
        self._resize_strip()

    def _resize_strip(self, *_args):
        scrollbar = self.horizontalScrollBar()
        self.setFixedHeight(self.widget().sizeHint().height() + 2
                            + (scrollbar.sizeHint().height() if scrollbar.maximum() > 0 else 0))


class RayPlaneNavigation(QWidget):
    """Address an observation plane using physical Z or a trace landmark."""

    def __init__(self, prefix):
        super().__init__()
        self.z_spin = WheelSafeDoubleSpinBox()
        self.z_spin.setObjectName(prefix + "AxialPosition")
        self.z_spin.setDecimals(9)
        self.z_spin.setSingleStep(.000001)
        self.z_spin.setSuffix(" mm")
        self.z_spin.setKeyboardTracking(False)
        self.z_spin.setToolTip("Axial position in mm. A single step is 1 nm.")
        self.go = view_button("Go to Z", prefix + "GoToPosition", "Select the entered axial position without zooming.")
        self.tip = view_button("Tip", prefix + "Tip", "Inspect the emitting tip.")
        self.specimen = view_button("Specimen", prefix + "Specimen", "Inspect the specimen plane.")
        self.receiver = view_button("Receiver", prefix + "Receiver", "Inspect the selected receiver plane.")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        for widget in (QLabel("Axial Z"), self.z_spin, self.go, self.tip, self.specimen, self.receiver):
            row.addWidget(widget)
        self.setEnabled(False)


def clicked_plane(plot, event):
    """Ignore overlay actions, drags, right clicks and clicks outside the data area."""
    view = plot.getViewBox()
    if (event.button() == Qt.LeftButton and not event.isAccepted()
            and view.sceneBoundingRect().contains(event.scenePos())):
        return float(view.mapSceneToView(event.scenePos()).x())
    return None


def fit_ray_plot(plot, curves, *, extent=None):
    """Fit actual paths with label headroom, independent of large mechanical overlays."""
    visible = [curve for curve in curves if curve.isVisible()]
    if not visible:
        return False
    view = plot.getViewBox()
    view.autoRange(items=visible, padding=.04)
    (left, right), (lo, hi) = view.viewRange()
    if extent is not None:
        # Keep the physical end of a column visible even if all paths were stopped.
        margin = .035 * (extent[1]-extent[0])
        left, right = min(left, extent[0]-margin), max(right, extent[1]+margin)
    headroom = max(.24, min(.60, 60. / max(view.height(), 1.)))
    view.setRange(xRange=(left, right), yRange=(lo, hi+headroom*(hi-lo)),
                  padding=0., disableAutoRange=True)
    return True
