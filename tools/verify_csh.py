"""Format and geometry checks for the .csh codec.

    python tools/verify_csh.py

1. Reads Photoshop 2023's own preset libraries, re-serialises them and demands
   byte identical output. That is what proves the writer matches Adobe's layout
   instead of merely producing files that happen to parse.
2. Builds synthetic geometry and round trips it through the writer/reader.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import csh  # noqa: E402

PHOTOSHOP = Path(r"C:\Program Files\Adobe\Adobe Photoshop 2023\Required")
LIBRARIES = [PHOTOSHOP / "Default Custom Shapes.csh", PHOTOSHOP / "Legacy Shapes and More.csh"]


def first_difference(a: bytes, b: bytes) -> str:
    limit = min(len(a), len(b))
    for index in range(limit):
        if a[index] != b[index]:
            return f"byte {index}: wrote {b[index - 4:index + 8]!r} expected {a[index - 4:index + 8]!r}"
    return f"length {len(b)} vs {len(a)}"


def check_adobe_round_trip(work: Path) -> int:
    failures = 0
    for library in LIBRARIES:
        if not library.exists():
            print(f"SKIP  {library.name}: not installed")
            continue
        original = library.read_bytes()
        shapes, trailer = csh.read_library(original)
        target = work / library.name
        csh.write_csh(target, shapes, trailer)
        written = target.read_bytes()
        if written == original:
            knots = sum(shape.knot_count() for shape in shapes)
            print(f"OK    {library.name}: {len(shapes)} shapes, {knots} knots, byte identical")
        else:
            failures += 1
            print(f"FAIL  {library.name}: {first_difference(original, written)}")
    return failures


def _knot(anchor, back, forward, linked=True):
    return csh.Knot(anchor=anchor, back=back, forward=forward, linked=linked)


def check_synthetic(work: Path) -> int:
    failures = 0

    # Square with a square hole, in pixel space. Corners are sharp (no handles).
    outer = csh.SubPath(
        knots=[
            _knot((10, 10), (10, 10), (10, 10), linked=False),
            _knot((110, 10), (110, 10), (110, 10), linked=False),
            _knot((110, 110), (110, 110), (110, 110), linked=False),
            _knot((10, 110), (10, 110), (10, 110), linked=False),
        ]
    )
    inner = csh.SubPath(
        knots=[
            _knot((40, 40), (40, 40), (40, 40), linked=False),
            _knot((40, 80), (40, 80), (40, 80), linked=False),
            _knot((80, 80), (80, 80), (80, 80), linked=False),
            _knot((80, 40), (80, 40), (80, 40), linked=False),
        ]
    )
    shape = csh.make_shape("Square with hole", [outer, inner])
    target = work / "synthetic.csh"
    csh.write_csh(target, [shape])
    read_back = csh.read_csh(target)

    if len(read_back) != 1:
        print(f"FAIL  synthetic: expected 1 shape, got {len(read_back)}")
        return failures + 1
    restored = read_back[0]
    checks = [
        ("subpath count", len(restored.subpaths), 2),
        ("knot count", restored.knot_count(), 8),
        ("linked flags", sum(1 for sp in restored.subpaths for k in sp.knots if k.linked), 0),
        ("bounds", restored.bounds, shape.bounds),
        ("name", restored.name, "Square with hole"),
    ]
    bad = [f"{label}: {got!r} != {want!r}" for label, got, want in checks if got != want]
    inside = all(
        0.0 < component < 1.0
        for sp in restored.subpaths
        for knot in sp.knots
        for point in (knot.anchor, knot.back, knot.forward)
        for component in point
    )
    if not inside:
        bad.append("coordinates escaped the 0..1 bounds box")
    if bad:
        failures += 1
        print("FAIL  synthetic: " + "; ".join(bad))
    else:
        print("OK    synthetic: square with hole round trips, bounds and flags intact")

    # A curved shape: handles preserved, smooth knots marked linked.
    blob = csh.SubPath(
        knots=[
            _knot((100, 50), (70, 10), (130, 10)),
            _knot((150, 100), (150, 70), (150, 130)),
            _knot((100, 150), (130, 150), (70, 150)),
            _knot((50, 100), (50, 130), (50, 70)),
        ]
    )
    curved = csh.make_shape("Blob", [blob])
    csh.write_csh(work / "blob.csh", [curved])
    restored = csh.read_csh(work / "blob.csh")[0]
    drift = max(
        abs(a - b)
        for made, got in zip(curved.subpaths[0].knots, restored.subpaths[0].knots)
        for point_made, point_got in (
            (made.anchor, got.anchor),
            (made.back, got.back),
            (made.forward, got.forward),
        )
        for a, b in zip(point_made, point_got)
    )
    if drift > 1e-7 or not all(k.linked for k in restored.subpaths[0].knots):
        failures += 1
        print(f"FAIL  curved: drift {drift:.2e}, linked flags lost")
    else:
        print(f"OK    curved: handles survive quantisation (max drift {drift:.2e}), linked preserved")
    return failures


def main() -> int:
    work_root = Path(tempfile.mkdtemp(prefix="csh-check-", dir=str(ROOT)))
    try:
        failures = check_adobe_round_trip(work_root)
        failures += check_synthetic(work_root)
    finally:
        for leftover in work_root.glob("*"):
            leftover.unlink()
        work_root.rmdir()
    print("FAILURES:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
