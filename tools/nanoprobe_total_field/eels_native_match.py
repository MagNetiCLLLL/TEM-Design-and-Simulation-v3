"""Continue the 4800 µm/eV FEM focus to the native 12000 µm/eV winding setting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-ev", type=float, required=True, help="Projector design energy in eV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new profile path")
    from temsim.fem.resources import limit_worker

    limit_worker()
    from temsim.fem.eels_focus import Match
    from temsim.fem.eels_native import native
    from temsim.fem.eels_trace3d import JointFilter
    from temsim.fem.eels_volume import DRIVES, read

    meta, data = read(args.field, require_fixed=True)
    base = JointFilter(meta, data, args.reference_ev, 4800)
    drives = native(Match(data, args.reference_ev), base.drives)
    profile = {
        "schema": "eels-native-12000-v1",
        "target_um_ev": 12000,
        "reference_ev": args.reference_ev,
        "inputs_sha256": meta["inputs_sha256"],
        "mesh_sha256": meta["mesh_sha256"],
        "drives_a": dict(zip(DRIVES, drives.tolist())),
    }
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(profile, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
