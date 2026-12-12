"""Compatibility imports for temsim.assembly.error_study."""

from temsim.assembly.error_study import (
    SCHEMA, ERROR_FIELDS, THIRD_ORDER_NAMES, SCOPE, AssemblyError, AssemblyErrorCase,
    AssemblyStudyOptions, AssemblyStudyRequest, supported_error_parts, capture_study,
    prepare_error_case, report_vector, report_payload, run_study, save_study, load_study, main,
)

__all__ = [
    "SCHEMA", "ERROR_FIELDS", "THIRD_ORDER_NAMES", "SCOPE", "AssemblyError", "AssemblyErrorCase",
    "AssemblyStudyOptions", "AssemblyStudyRequest", "supported_error_parts", "capture_study",
    "prepare_error_case", "report_vector", "report_payload", "run_study", "save_study",
    "load_study", "main",
]


if __name__ == "__main__":
    main()
