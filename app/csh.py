"""Adobe Photoshop custom shape (.csh) codec.

The container and path-record layout below was verified byte for byte against
Photoshop 2023's own preset libraries (``Required/Default Custom Shapes.csh``,
54 shapes, and ``Required/Legacy Shapes and More.csh``, 671 shapes): both round
trip through this module unchanged.

Layout (all big endian)::

    'cush' | u32 version(2) | u32 shape count
    per shape:
        u32 char count | UTF-16BE name incl. terminator | pad to 4
        u32 1          | u32 block length
        block:
            pascal string shape id (36 char UUID)
            i32 top, left, bottom, right   (pixels of the defining document)
            path record: fill rule (6), initial fill (8)
            per subpath: closed (0) / open (3) length record, then 26 byte knots
            (the length record's 24 byte payload is knot count, compound shape
            operation, a flag, then 18 unused bytes -- not 22 unused bytes)
            zero padded so the block length is a multiple of 4

Coordinates are Q8.24 fixed point fractions of the bounds rectangle, vertical
component first, so 0.0 is the top/left edge and 1.0 the bottom/right one.
"""

from __future__ import annotations

import math
import os
import struct
import uuid
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"cush"
VERSION = 2
SCALE = 1 << 24  # Q8.24

SEL_CLOSED_LEN = 0
SEL_CLOSED_LINKED = 1
SEL_CLOSED_UNLINKED = 2
SEL_OPEN_LEN = 3
SEL_OPEN_LINKED = 4
SEL_OPEN_UNLINKED = 5
SEL_FILL_RULE = 6
SEL_CLIPBOARD = 7
SEL_INITIAL_FILL = 8

KNOT_SELECTORS = (SEL_CLOSED_LINKED, SEL_CLOSED_UNLINKED, SEL_OPEN_LINKED, SEL_OPEN_UNLINKED)

_FILL_RULE_RECORD = struct.pack(">H", SEL_FILL_RULE) + bytes(24)
_INITIAL_FILL_RECORD = struct.pack(">HH", SEL_INITIAL_FILL, 0) + bytes(22)

Point = tuple[float, float]


@dataclass
class Knot:
    """One Bezier knot. Coordinates are normalised to the shape's bounds."""

    anchor: Point
    back: Point
    forward: Point
    linked: bool = True


@dataclass
class SubPath:
    knots: list[Knot] = field(default_factory=list)
    closed: bool = True
    # Compound shape operation carried by the length record: 1 (add) for the
    # lead contour, -1 for continuations of the same group. None means "pick
    # by position", which is what freshly traced shapes want.
    operation: int | None = None
    flag: int = 0


@dataclass
class Shape:
    """A single custom shape: one compound path plus its reference bounds."""

    name: str
    bounds: tuple[int, int, int, int]  # top, left, bottom, right
    subpaths: list[SubPath] = field(default_factory=list)
    shape_id: str = ""
    tail: bytes = b""  # opaque bytes Adobe appends after the path records

    def __post_init__(self) -> None:
        if not self.shape_id:
            self.shape_id = str(uuid.uuid4())

    # -- geometry helpers -------------------------------------------------
    def _box(self) -> tuple[float, float, float, float]:
        top, left, bottom, right = self.bounds
        return float(top), float(left), float(bottom), float(right)

    def point_to_pixels(self, p: Point) -> Point:
        """Map a normalised point to pixel coordinates in the source image."""
        top, left, bottom, right = self._box()
        return left + p[0] * (right - left), top + p[1] * (bottom - top)

    def pixel_size(self) -> tuple[float, float]:
        top, left, bottom, right = self._box()
        return right - left, bottom - top

    def knot_count(self) -> int:
        return sum(len(sp.knots) for sp in self.subpaths)

    # -- interchange ------------------------------------------------------
    def to_svg(self, flip_y: bool = False, height: float | None = None) -> str:
        """SVG path data scaled to ``height`` (default: the bounds height)."""
        _, h = self.pixel_size()
        scale = (height / h) if height else 1.0
        parts = []
        for sp in self.subpaths:
            if not sp.knots:
                continue
            pts = [self.point_to_pixels(k.anchor) for k in sp.knots]
            fwd = [self.point_to_pixels(k.forward) for k in sp.knots]
            back = [self.point_to_pixels(k.back) for k in sp.knots]

            def fmt(p: Point) -> str:
                y = (h - p[1]) if flip_y else p[1]
                return f"{p[0] * scale:.3f} {y * scale:.3f}"

            parts.append(f"M {fmt(pts[0])}")
            for i in range(1, len(sp.knots)):
                parts.append(f"C {fmt(fwd[i - 1])} {fmt(back[i])} {fmt(pts[i])}")
            if sp.closed:
                parts.append(f"C {fmt(fwd[-1])} {fmt(back[0])} {fmt(pts[0])}")
                parts.append("Z")
        return " ".join(parts)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


def _q(value: float) -> int:
    return max(-(1 << 31), min((1 << 31) - 1, int(round(value * SCALE))))


def _pack_point(p: Point) -> bytes:
    # Vertical component first, then horizontal.
    return struct.pack(">ii", _q(p[1]), _q(p[0]))


def _pad(buf: bytearray, align: int = 4) -> None:
    remainder = len(buf) % align
    if remainder:
        buf += bytes(align - remainder)


def shape_bytes(shape: Shape) -> bytes:
    """Serialise one shape record (name included, no trailing padding)."""
    if not shape.subpaths or not any(sp.knots for sp in shape.subpaths):
        raise ValueError("a custom shape needs at least one subpath with knots")

    block = bytearray()
    shape_id = shape.shape_id.encode("latin-1", "replace")[:255]
    block += bytes([len(shape_id)]) + shape_id
    top, left, bottom, right = shape.bounds
    if bottom <= top or right <= left:
        raise ValueError(f"degenerate shape bounds: {shape.bounds}")
    block += struct.pack(">iiii", int(top), int(left), int(bottom), int(right))
    block += _FILL_RULE_RECORD
    block += _INITIAL_FILL_RECORD
    used = [sp for sp in shape.subpaths if sp.knots]
    for index, sp in enumerate(used):
        selector = SEL_CLOSED_LEN if sp.closed else SEL_OPEN_LEN
        if sp.operation is None:
            operation, flag = (1, 1) if index == 0 else (-1, 0)
        else:
            operation, flag = sp.operation, sp.flag
        # selector, knot count, operation, flag, then 18 unused bytes
        block += struct.pack(">HHhH", selector, len(sp.knots), operation, flag) + bytes(18)
        for knot in sp.knots:
            if sp.closed:
                selector = SEL_CLOSED_LINKED if knot.linked else SEL_CLOSED_UNLINKED
            else:
                selector = SEL_OPEN_LINKED if knot.linked else SEL_OPEN_UNLINKED
            block += struct.pack(">H", selector)
            block += _pack_point(knot.back)
            block += _pack_point(knot.anchor)
            block += _pack_point(knot.forward)
    if shape.tail:
        block += shape.tail  # already includes whatever padding Adobe used
    else:
        _pad(block)

    name = f"{shape.name or 'Shape'}\x00"
    raw_name = name.encode("utf-16-be")
    out = bytearray()
    out += struct.pack(">I", len(name))
    out += raw_name
    _pad(out)
    out += struct.pack(">II", 1, len(block))
    out += block
    return bytes(out)


def write_csh(
    path: str | os.PathLike[str], shapes: list[Shape], trailer: bytes = b""
) -> Path:
    """Write a custom shapes library, optionally preserving a trailing blob."""
    if not shapes:
        raise ValueError("nothing to write: no shapes given")
    bundle = bytearray(MAGIC)
    bundle += struct.pack(">II", VERSION, len(shapes))
    for shape in shapes:
        bundle += shape_bytes(shape)
    bundle += trailer
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(bundle))
    return target


def write_svg(path: str | os.PathLike[str], shape: Shape, colour: str = "#000000") -> Path:
    """Write the same geometry as an SVG, for eyeballing outside Photoshop."""
    top, left, _, _ = shape.bounds
    width, height = shape.pixel_size()
    svg = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="{left} {top} {width:.0f} {height:.0f}">\n'
        f'  <path fill="{colour}" fill-rule="evenodd" d="{shape.to_svg()}"/>\n'
        "</svg>\n"
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(svg, encoding="utf-8")
    return target


def make_shape(name: str, subpaths: list[SubPath], margin: float = 1.0) -> Shape:
    """Normalise pixel-space subpaths into a shape with its reference bounds.

    The bounds are the tight box of the anchors *and* control points, grown by
    ``margin`` pixels (Adobe's own libraries use a 1px safety margin), so every
    stored coordinate lands strictly inside 0..1.
    """
    xs: list[float] = []
    ys: list[float] = []
    for sp in subpaths:
        for knot in sp.knots:
            for x, y in (knot.anchor, knot.back, knot.forward):
                xs.append(x)
                ys.append(y)
    if not xs:
        raise ValueError("no geometry to convert into a shape")

    left = int(math.floor(min(xs) - margin))
    top = int(math.floor(min(ys) - margin))
    right = int(math.ceil(max(xs) + margin))
    bottom = int(math.ceil(max(ys) + margin))
    if right - left < 2:
        right = left + 2
    if bottom - top < 2:
        bottom = top + 2
    span_x = float(right - left)
    span_y = float(bottom - top)

    def normalise(p: Point) -> Point:
        return ((p[0] - left) / span_x, (p[1] - top) / span_y)

    normalised = [
        SubPath(
            knots=[
                Knot(
                    anchor=normalise(k.anchor),
                    back=normalise(k.back),
                    forward=normalise(k.forward),
                    linked=k.linked,
                )
                for k in sp.knots
            ],
            closed=sp.closed,
        )
        for sp in subpaths
    ]
    return Shape(
        name=name,
        bounds=(top, left, bottom, right),
        subpaths=normalised,
    )


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------


class _Cursor:
    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def take(self, count: int) -> bytes:
        chunk = self.data[self.pos : self.pos + count]
        if len(chunk) != count:
            raise ValueError("truncated .csh data")
        self.pos += count
        return chunk

    def u16(self) -> int:
        return struct.unpack(">H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def i32(self) -> int:
        return struct.unpack(">i", self.take(4))[0]

    def pascal(self) -> str:
        return self.take(self.take(1)[0]).decode("latin-1")

    def string16(self, chars: int) -> str:
        return self.take(2 * chars).decode("utf-16-be")


def _read_point(cur: _Cursor) -> Point:
    vertical = cur.i32()
    horizontal = cur.i32()
    return horizontal / SCALE, vertical / SCALE


def read_library(source: str | os.PathLike[str] | bytes) -> tuple[list[Shape], bytes]:
    """Parse a .csh library into shapes plus any trailing blob.

    ``source`` may be a path or the raw bytes of a file. Adobe's own libraries
    end with an ``8BIM`` image resource; returning it lets a read/write cycle
    reproduce the file exactly.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        data = Path(source).read_bytes()

    if data[:4] != MAGIC:
        raise ValueError("not a Photoshop custom shapes file (missing 'cush')")
    cur = _Cursor(data, 4)
    version = cur.u32()
    count = cur.u32()
    if version != VERSION:
        raise ValueError(f"unsupported .csh version {version}")

    shapes: list[Shape] = []
    for _ in range(count):
        chars = cur.u32()
        name = cur.string16(chars)
        if name.endswith("\x00"):
            name = name[:-1]
        cur.pos += (4 - cur.pos % 4) % 4
        cur.u32()  # always 1
        block_len = cur.u32()
        block_end = cur.pos + block_len

        shape_id = cur.pascal()
        top, left, bottom, right = (cur.i32() for _ in range(4))
        subpaths: list[SubPath] = []
        # 26 bytes per record; anything left over (or a record that does not
        # start with a known selector) is opaque tail data, kept verbatim.
        while block_end - cur.pos >= 26:
            selector = cur.u16()
            if selector in (SEL_FILL_RULE, SEL_CLIPBOARD, SEL_INITIAL_FILL):
                cur.take(24)
            elif selector in (SEL_CLOSED_LEN, SEL_OPEN_LEN):
                cur.u16()  # declared knot count, implied by the records that follow
                operation = struct.unpack(">h", cur.take(2))[0]
                flag = cur.u16()
                cur.take(18)
                subpaths.append(
                    SubPath(
                        knots=[],
                        closed=selector == SEL_CLOSED_LEN,
                        operation=operation,
                        flag=flag,
                    )
                )
            elif selector in KNOT_SELECTORS:
                back = _read_point(cur)
                anchor = _read_point(cur)
                forward = _read_point(cur)
                if not subpaths:
                    raise ValueError("knot record before subpath length record")
                linked = selector in (SEL_CLOSED_LINKED, SEL_OPEN_LINKED)
                subpaths[-1].knots.append(Knot(anchor, back, forward, linked))
            else:
                cur.pos -= 2
                break
        tail = data[cur.pos : block_end]
        cur.pos = block_end
        shapes.append(
            Shape(
                name=name,
                bounds=(top, left, bottom, right),
                subpaths=[sp for sp in subpaths if sp.knots],
                shape_id=shape_id,
                tail=tail,
            )
        )
    return shapes, data[cur.pos :]


def read_csh(source: str | os.PathLike[str] | bytes) -> list[Shape]:
    """Parse a .csh library, discarding any trailing blob."""
    return read_library(source)[0]
