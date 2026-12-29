"""Fit both position plots to the side panel or honour explicit fixed sizes."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QLayout,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from temsim.gui.input_policy import WheelSafeSpinBox


class TransversePlotLayout(QObject):
    """Keep plot dimensions stable while rotating or updating text."""

    DEFAULTS = {"beam": (400, 360), "legend": (184, 184)}
    LABELS = {"beam": "Source and selected-plane plots", "legend": "Colour legend"}
    MINIMUMS = {"beam": (240, 160), "legend": (120, 120)}
    MAXIMUM = 2400

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._sizes = {}
        self._fit_panel = True
        self.dialog = None
        self.button = QPushButton("Plot sizes…")
        self.button.setObjectName("transversePlotSizesButton")
        self.button.setToolTip("Fit both beam plots to the panel or choose a fixed size.")
        self.button.clicked.connect(self.open_dialog)
        toolbar = QHBoxLayout()
        toolbar.addStretch(1)
        toolbar.addWidget(owner.coherent_wave_toggle)
        toolbar.addWidget(self.button)

        self.content = QWidget()
        self.content.setObjectName("transversePlotContent")
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        for panel in (owner.initial_beam_panel, owner.section_beam_panel):
            content_layout.addWidget(panel, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        content_layout.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("transversePlotScrollArea")
        self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidget(self.content)
        # Equal outer sizes also need equal axis gutters, otherwise the source
        # and selected-plane plotting rectangles still have different sizes.
        for plot in (owner.source_plot.plot, owner.plot):
            plot.getAxis("left").setWidth(76)
            plot.getAxis("bottom").setHeight(46)
            # AxisItem nudges the bottom title 5 px outside its own boundary.
            # Reserve that overhang within the fixed picture, including after
            # labels change between position and angular coordinates.
            plot.getPlotItem().layout.setContentsMargins(1, 1, 1, 8)
        layout = QVBoxLayout(owner)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(toolbar)
        layout.addWidget(owner.coherent_wave_status)
        layout.addWidget(self.scroll, 1)
        self._height_timer = QTimer(owner)
        self._height_timer.setSingleShot(True)
        self._height_timer.timeout.connect(self._refresh_panel_heights)
        self._height_panels = (owner.source_plot, owner.initial_beam_panel, owner.section_beam_panel)
        owner.installEventFilter(self)
        for panel in self._height_panels:
            panel.installEventFilter(self)
        self.set_state(None, emit=False)

    def eventFilter(self, watched, event):
        if getattr(self, "_responsive", False):
            return False
        if watched is self.owner:
            if self._fit_panel and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
                self._size_plots()
            return False
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize, QEvent.Type.Show):
            self._height_timer.start(0)
        return False

    def use_available_space(self):
        """Expand a standalone observation view; sidebar sizes remain unchanged."""
        from PySide6.QtWidgets import QSizePolicy
        self._responsive = True
        self._height_timer.stop()
        self.button.hide()
        layout = self.content.layout()
        layout.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
        layout.setAlignment(self.owner.section_beam_panel, Qt.AlignmentFlag(0))
        layout.setStretch(layout.indexOf(self.owner.section_beam_panel), 1)
        layout.setStretch(layout.count()-1, 0)
        for widget in (self.owner.section_beam_panel, self.owner.plot):
            widget.setMinimumSize(0, 0)
            widget.setMaximumSize(16777215, 16777215)
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.owner.section_beam_panel.layout().setAlignment(self.owner.plot, Qt.AlignmentFlag(0))
        self.owner.plot.setMinimumHeight(160)

    def _refresh_panel_heights(self):
        # Qt's ordinary minimumSizeHint can be lower than heightForWidth for
        # wrapped captions. Enforce the latter so a scroll viewport cannot push
        # a caption upwards over its fixed-size plot. Work from inner to outer.
        changed = False
        for panel in self._height_panels:
            layout = panel.layout()
            height = layout.totalHeightForWidth(panel.width())
            if height >= 0 and panel.minimumHeight() != height:
                panel.setMinimumHeight(height)
                changed = True
        if changed:
            self.content.layout().invalidate()
            self.content.layout().activate()

    def state(self):
        return {**{key: list(size) for key, size in self._sizes.items()}, "fit_panel": self._fit_panel}

    @classmethod
    def _normalise(cls, state):
        values = state if isinstance(state, dict) else {}
        result = {}
        for key, default in cls.DEFAULTS.items():
            size = values.get(key)
            if (not isinstance(size, (list, tuple)) or len(size) != 2
                    or any(type(value) is not int or not lower <= value <= cls.MAXIMUM
                           for value, lower in zip(size, cls.MINIMUMS[key]))):
                size = default
            result[key] = tuple(size)
        return result

    def set_state(self, state, *, emit=True):
        sizes = self._normalise(state)
        fit = state.get("fit_panel") if isinstance(state, dict) else None
        if not isinstance(fit, bool):
            fit = sizes["beam"] == self.DEFAULTS["beam"]
        if sizes == self._sizes and fit == self._fit_panel:
            return
        self._sizes = sizes
        self._fit_panel = fit
        self._size_plots()
        if emit:
            self.owner.plot_sizes_changed.emit()

    def _size_plots(self):
        owner = self.owner
        sizes = dict(self._sizes)
        if self._fit_panel:
            # Depend only on panel geometry. Angle labels and transient status
            # updates must never trigger aspect-ratio zoom or pan.
            controls = 30 * owner.fontMetrics().lineSpacing()
            width = max(self.MINIMUMS["beam"][0], owner.width()-32)
            height = max(self.MINIMUMS["beam"][1], (owner.height()-controls)//2)
            sizes["beam"] = (width, height)
        for key, widget in (("beam", owner.source_plot.plot), ("beam", owner.plot),
                            ("legend", owner.angle_colour_wheel)):
            widget.setFixedSize(*sizes[key])
        # Text and controls wrap separately; their contents cannot resize the
        # pictures. A large legend is also reachable inside the local scroll area.
        panel_width = max(340, sizes["beam"][0] + 8, sizes["legend"][0] + 8)
        owner.initial_beam_panel.setFixedWidth(panel_width)
        owner.section_beam_panel.setFixedWidth(panel_width)
        owner.source_plot.layout().setAlignment(owner.source_plot.plot, Qt.AlignmentFlag.AlignLeft)
        owner.section_beam_panel.layout().setAlignment(owner.plot, Qt.AlignmentFlag.AlignLeft)
        self.content.layout().invalidate()
        self.content.layout().activate()
        self._height_timer.start(0)

    def open_dialog(self):
        if self.dialog is not None:
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        dialog = QDialog(self.owner)
        self.dialog = dialog
        dialog.setObjectName("transversePlotSizesDialog")
        dialog.setWindowTitle("Beam plot sizes")
        dialog.setMinimumWidth(430)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        note = QLabel("Sizes include axes and are saved with the workspace. Scroll to see larger plots.")
        note.setWordWrap(True)
        note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                     | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        note.setToolTip("Display pixels are Qt logical pixels and follow the monitor's display scaling. "
                        "Plot size does not change physical coordinates or calculate new trajectories.")
        layout.addWidget(note)
        fit = QCheckBox("Fit both beam plots to the side panel")
        fit.setChecked(self._fit_panel)
        layout.addWidget(fit)
        grid = QGridLayout()
        grid.addWidget(QLabel("Picture"), 0, 0)
        grid.addWidget(QLabel("Width (px)"), 0, 1)
        grid.addWidget(QLabel("Height (px)"), 0, 2)
        self.editors = {}
        for row, (key, size) in enumerate(self._sizes.items(), 1):
            grid.addWidget(QLabel(self.LABELS[key]), row, 0)
            editors = []
            for column, (axis, value, lower) in enumerate(zip(("Width", "Height"), size, self.MINIMUMS[key]), 1):
                editor = WheelSafeSpinBox()
                editor.setObjectName(f"transverse{key.title()}{axis}")
                editor.setRange(lower, self.MAXIMUM)
                editor.setValue(value)
                if key == "beam":
                    editor.setDisabled(fit.isChecked())
                    fit.toggled.connect(editor.setDisabled)
                grid.addWidget(editor, row, column)
                editors.append(editor)
            self.editors[key] = editors
        layout.addLayout(grid)
        for label in dialog.findChildren(QLabel):
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                         | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Apply
                                   | QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.RestoreDefaults)
        layout.addWidget(buttons)

        def apply():
            sizes = {key: [editor.value() for editor in editors] for key, editors in self.editors.items()}
            self.set_state(dict(sizes, fit_panel=fit.isChecked()))

        def reset():
            fit.setChecked(True)
            for key, editors in self.editors.items():
                for editor, value in zip(editors, self.DEFAULTS[key]):
                    editor.setValue(value)

        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(apply)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(reset)
        buttons.accepted.connect(apply)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        dialog.finished.connect(self._dialog_finished)
        dialog.open()

    def _dialog_finished(self, _result):
        self.dialog = None
        self.editors = {}
