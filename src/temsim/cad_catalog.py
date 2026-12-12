"""Compatibility imports for temsim.cad.catalog."""

from temsim.cad.catalog import (
    part_solids, native_reconstruction, is_reconstruction_region, posed_solids, module_catalog,
    build_catalog, main,
)

__all__ = [
    "part_solids", "native_reconstruction", "is_reconstruction_region", "posed_solids",
    "module_catalog", "build_catalog", "main",
]


if __name__ == "__main__":
    main()
