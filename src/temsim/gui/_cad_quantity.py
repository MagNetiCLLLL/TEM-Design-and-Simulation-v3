"""Keep a saved quantity exact while a decimal editor displays a rounded value."""

from temsim.gui.input_policy import WheelSafeDoubleSpinBox


class StoredQuantity(WheelSafeDoubleSpinBox):
    def __init__(self, *, display_scale=1.):
        super().__init__()
        self._scale = display_scale
        self._loaded = None

    def load_value(self, value):
        """Load a model value in its storage unit, retaining the display round trip."""
        self._loaded = None
        self.setValue(value * self._scale)
        self._loaded = self.value(), value

    def stored_value(self):
        """Return the original input unless the displayed quantity changed."""
        if self._loaded is not None and self.value() == self._loaded[0]:
            return self._loaded[1]
        return self.value() / self._scale
