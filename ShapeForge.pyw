#!/usr/bin/env python3
"""ShapeForge launcher.

Double-click this file for the GUI, or run it from a console:

    python ShapeForge.pyw --cli logo.png logo.csh [--target white] [--detail 0.55]

Without arguments it opens the window.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def cli(argv: list[str]) -> int:
    from app import csh, tracer

    parser = argparse.ArgumentParser(prog="ShapeForge", description="Image to .csh")
    parser.add_argument("image")
    parser.add_argument("output")
    parser.add_argument("--name", default=None, help="shape name shown in Photoshop")
    parser.add_argument("--target", default="white", choices=["white", "black", "alpha"])
    parser.add_argument("--tolerance", type=int, default=None, help="0-255, default auto")
    parser.add_argument("--detail", type=float, default=0.55, help="0 smooth .. 1 detailed")
    parser.add_argument("--speck", type=int, default=8)
    parser.add_argument("--gaps", type=int, default=0)
    parser.add_argument("--simplify", type=float, default=0.5, help="0 keep every knot .. 1 fewest points")
    parser.add_argument("--max-side", type=int, default=2500)
    parser.add_argument("--svg", action="store_true", help="also write an .svg preview")
    args = parser.parse_args(argv)

    options = tracer.TraceOptions(
        target=args.target,
        tolerance=args.tolerance,
        detail=args.detail,
        speck=args.speck,
        close_gaps=args.gaps,
        max_side=args.max_side,
        simplify=args.simplify,
    )
    shape = tracer.trace_file(args.image, options, args.name or Path(args.image).stem)
    if shape is None:
        print("Nothing was traced for that image/options combination.", file=sys.stderr)
        return 2
    csh.write_csh(args.output, [shape])
    print(
        f"{args.output}: {len(shape.subpaths)} contour(s), {shape.knot_count()} knots, "
        f"bounds {shape.bounds}"
    )
    if args.svg:
        print("svg:", csh.write_svg(Path(args.output).with_suffix(".svg"), shape))
    return 0


def relaunch_without_console() -> bool:
    """Start the GUI with pythonw so no console window lingers.

    Windows' app-execution aliases (the Store Python) do not survive ``start``
    or WScript.Shell.Run, but spawning the sibling pythonw.exe directly does,
    so the console-attached copy hands over and exits.
    """
    exe = Path(sys.executable)
    if exe.name.lower() != "python.exe":
        return False
    windowless = exe.with_name("pythonw.exe")
    if not windowless.exists():
        return False
    script = Path(__file__).resolve()
    subprocess.Popen(
        [str(windowless), str(script), *sys.argv[1:]],
        cwd=str(script.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "--cli":
        return cli(argv[1:])
    if relaunch_without_console():
        return 0
    from app.gui import run

    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
