"""Route the ordinary Sample and Camera / screen tabs to the active FEM column."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QVBoxLayout, QWidget

from temsim.gui.current_page_tabs import CurrentPageHeightTabs
from temsim.gui.fem_column_observation import Holder


def _sample_page(observation):
    page = QWidget()
    page.setObjectName("femColumnSample")
    layout = QVBoxLayout(page)
    layout.setContentsMargins(6, 6, 6, 6)
    layout.addWidget(Holder(observation, page))
    layout.addWidget(observation.make_view(page), 1)
    return page


class FEMColumnTabs:
    """Keep editor pages intact and bound exclusively to their editor sessions."""

    def __init__(self, workspace, observation):
        self.tabs = workspace.tabs
        self.ray = workspace.ray_page
        self.sample = _sample_page(observation)
        self.illuminating = CurrentPageHeightTabs()
        self.illuminating.setObjectName("femIlluminatingImageTabs")
        receiver = observation.make_view(self.illuminating)
        receiver.setObjectName("femColumnReceiver")
        self.illuminating.addTab(receiver, "Camera / screen")
        self._pairs = ((workspace.sample_page, self.sample),
                       (workspace.illuminating_page, self.illuminating))
        self._original = {}

    def set_active(self, active):
        if bool(self._original) == active:
            return
        tabs = self.tabs
        if any(tabs.currentWidget() in pair for pair in self._pairs):
            tabs.setCurrentWidget(self.ray)
        # Preserve indices and layout titles. Keep both sets of widgets alive,
        # including the editor's nested tab selection and any unfinished edits.
        with QSignalBlocker(tabs):
            for editor, fem in self._pairs:
                outgoing, incoming = (editor, fem) if active else (fem, editor)
                index = tabs.indexOf(outgoing)
                title = tabs.tabText(index)
                if active:
                    self._original[editor] = (tabs.isTabEnabled(index), tabs.isTabVisible(index),
                                              tabs.tabToolTip(index))
                tabs.removeTab(index)
                tabs.insertTab(index, incoming, title)
                if not active:
                    enabled, visible, tip = self._original.pop(editor)
                    tabs.setTabEnabled(index, enabled)
                    tabs.setTabVisible(index, visible)
                    tabs.setTabToolTip(index, tip)

    def show_receiver(self):
        self.tabs.setCurrentWidget(self.illuminating)

    def show_sample(self):
        self.tabs.setCurrentWidget(self.sample)
