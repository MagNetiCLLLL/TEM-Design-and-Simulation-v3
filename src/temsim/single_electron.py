"""Compatibility imports for temsim.fem.single_electron."""

from temsim.fem.single_electron import (
    Emission, trace_electrons, trace_electron, main,
)

__all__ = [
    "Emission", "trace_electrons", "trace_electron", "main",
]


if __name__ == "__main__":
    main()
