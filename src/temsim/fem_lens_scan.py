"""Compatibility imports for temsim.fem.lens_scan."""

from temsim.fem.lens_scan import (
    SCHEMA, scan_request, run_scan, load_scan_ray, main,
)

__all__ = [
    "SCHEMA", "scan_request", "run_scan", "load_scan_ray", "main",
]


if __name__ == "__main__":
    main()
