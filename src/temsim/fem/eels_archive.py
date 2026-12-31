"""Preserve the exact compressed bytes of related EELS runs, sharing identical members."""

import hashlib
import itertools
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

_PART = 48 << 20
_TOTAL = 512 << 20
_INDEX = "electrons.parts.json"
_SCHEMA = "eels-npz-parts-v1"


def _read_local(path, limit):
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Unsafe or oversized EELS archive entry")
    return path.read_bytes()


def open_electrons(path):
    """Open the original NPZ or its exact in-memory equivalent. The caller checks result.json."""
    path = Path(path)
    try:
        return path.open("rb")
    except FileNotFoundError:
        pass
    run = path.parent.resolve(strict=True)
    index = json.loads(_read_local(run / _INDEX, 65536))
    parts = index.get("parts") if isinstance(index, dict) else None
    if not isinstance(parts, list) or not 1 <= len(parts) <= 256 or index.get("schema") != _SCHEMA:
        raise ValueError("Invalid EELS archive index")
    out = BytesIO()
    for key in parts:
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid EELS archive identifier")
        data = _read_local(run.parent / "chunks" / (key + ".bin"), min(_PART, _TOTAL - out.tell()))
        if hashlib.sha256(data).hexdigest() != key:
            raise ValueError("EELS archive chunk has changed")
        out.write(data)
    out.seek(0)
    return out


def _blocks(path):
    # Keep local ZIP headers, data descriptors and the offset-dependent directory verbatim.
    size = path.stat().st_size
    with ZipFile(path) as z:
        cuts = sorted({0, *(m.header_offset for m in z.infolist()), z.start_dir, size})
    if size > _TOTAL or cuts[0] != 0 or cuts[-1] != size:
        raise ValueError("Invalid or oversized EELS packet")
    with path.open("rb") as src:
        for lo, hi in itertools.pairwise(cuts):
            for pos in range(lo, hi, _PART):
                yield src.read(min(_PART, hi - pos))


def pack(root, runs):
    """Copy run receipts and losslessly split their NPZs into a new bundle."""
    root = Path(root)
    root.mkdir(parents=True)
    store = root / "chunks"
    store.mkdir()
    (root / ".gitattributes").write_bytes(b"chunks/*.bin binary\n")
    for run in runs:
        run = Path(run).resolve(strict=True)
        target = root / run.name
        target.mkdir()
        receipt = (run / "result.json").read_bytes()
        parts = []
        total = hashlib.sha256()
        for data in _blocks(run / "electrons.npz"):
            total.update(data)
            key = hashlib.sha256(data).hexdigest()
            parts.append(key)
            chunk = store / (key + ".bin")
            if not chunk.exists():
                chunk.write_bytes(data)
        if len(parts) > 256 or total.hexdigest() != json.loads(receipt)["sha256"]:
            raise ValueError(f"Invalid EELS packet or receipt in {run}")
        (target / "result.json").write_bytes(receipt)
        if survey := json.loads(receipt).get("survey"):
            frame = _read_local(run / "survey.npz", 1 << 20)
            if hashlib.sha256(frame).hexdigest() != survey["sha256"]:
                raise ValueError("Inconsistent extended EELS spectrum")
            (target / "survey.npz").write_bytes(frame)
        index = json.dumps({"schema": _SCHEMA, "parts": parts}, indent=2)
        (target / _INDEX).write_text(index + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("new_bundle", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    pack(args.new_bundle, args.runs)
