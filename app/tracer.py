"""Raster image -> binary mask -> Bezier subpaths.

potrace (via the pure-Python ``potracer`` port) does the vectorising: it finds
corners and straight runs, emits cubic Bezier segments, and keeps holes as
separate contours. This module's job is deciding *which* pixels are the shape
and turning potrace's segments into the knot list the .csh writer wants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import potrace
from PIL import Image, ImageFilter, ImageOps

from . import csh

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


@dataclass
class TraceOptions:
    """Everything the trace depends on. The GUI maps its widgets onto this."""

    target: str = "white"  # white | black | colour | alpha
    colour: tuple[int, int, int] = WHITE
    tolerance: int | None = None  # None = work it out with Otsu
    detail: float = 0.55  # 0 = loose and smooth, 1 = hug the pixels
    speck: int = 8  # ignore blobs up to this area, in pixels squared
    close_gaps: int = 0  # morphological close radius, pixels
    max_side: int = 1400
    simplify: float = 0.5  # 0 = potrace's own knots, 1 = fewest points

    @property
    def alphamax(self) -> float:
        """Corner threshold: low keeps more corners, 1.334 rounds everything."""
        return max(0.0, min(1.334, 1.334 - 1.15 * max(0.0, min(1.0, self.detail))))

    @property
    def opttolerance(self) -> float:
        return 0.02 + 0.7 * (1.0 - max(0.0, min(1.0, self.detail)))

    @property
    def colour_rgb(self) -> tuple[int, int, int]:
        if self.target == "black":
            return BLACK
        if self.target == "colour":
            return self.colour
        return WHITE


# ---------------------------------------------------------------------------
# image -> mask
# ---------------------------------------------------------------------------


def prepare_image(img: Image.Image, max_side: int) -> Image.Image:
    """Normalise orientation/mode and cap the resolution used for tracing."""
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "RGBA", "L", "LA"):
        img = img.convert("RGBA")
    width, height = img.size
    if max(width, height) > max_side > 0:
        scale = max_side / float(max(width, height))
        img = img.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.LANCZOS,
        )
    return img


def otsu_threshold(values: np.ndarray) -> int:
    """Otsu's threshold over an 8-bit-valued array; good for two-tone art."""
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    levels = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = float((hist * levels).sum())
    sum_bg = np.cumsum(hist * levels)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
    variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    variance = np.nan_to_num(variance, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return int(np.argmax(variance))


def build_mask(img: Image.Image, opts: TraceOptions) -> np.ndarray:
    """Boolean mask, True where the pixels belong to the shape."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3].astype(np.int16)
    alpha = rgba[..., 3]

    if opts.target == "alpha":
        mask = alpha >= 128
    else:
        target = np.array(opts.colour_rgb, dtype=np.int16)
        distance = np.abs(rgb - target).max(axis=2).astype(np.uint8)
        tolerance = opts.tolerance
        if tolerance is None:
            tolerance = otsu_threshold(distance)
        mask = distance <= int(tolerance)
        # Transparent pixels are never part of the shape, otherwise a
        # transparent PNG's black backdrop would match a black target.
        if bool((alpha < 255).any()):
            mask &= alpha > 32

    if opts.close_gaps > 0:
        radius = int(opts.close_gaps)
        layer = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        layer = layer.filter(ImageFilter.MaxFilter(2 * radius + 1))
        layer = layer.filter(ImageFilter.MinFilter(2 * radius + 1))
        mask = np.asarray(layer) > 127

    return mask


# ---------------------------------------------------------------------------
# mask -> Bezier subpaths
# ---------------------------------------------------------------------------


def _xy(point) -> tuple[float, float]:
    return float(point.x), float(point.y)


def _same(a: tuple[float, float], b: tuple[float, float], eps: float = 1e-7) -> bool:
    return abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps


def _curve_to_knots(curve) -> list[list]:
    """potrace curve -> [[anchor, back, forward], ...] in pixel coordinates."""
    if curve.start_point is None or not len(curve.segments):
        return []

    start = _xy(curve.start_point)
    chain: list[list] = [[start, start, start]]
    for seg in curve.segments:
        if getattr(seg, "is_corner", False):
            corner = _xy(seg.c)  # type: ignore[attr-defined]
            end = _xy(seg.end_point)
            chain.append([corner, corner, corner])
            chain.append([end, end, end])
        else:
            chain[-1][2] = _xy(seg.c1)  # type: ignore[attr-defined]
            chain.append([_xy(seg.end_point), _xy(seg.c2), _xy(seg.end_point)])  # type: ignore[attr-defined]

    # The final segment lands back on the start point: fold it into knot 0.
    if len(chain) > 1 and _same(chain[-1][0], chain[0][0]):
        back = chain.pop()[1]
        chain[0][1] = back
    return chain


def _drop_redundant_knots(chain: list[list]) -> list[list]:
    """Remove handle-free knots that sit on a straight run between neighbours."""
    changed = True
    while changed and len(chain) > 3:
        changed = False
        count = len(chain)
        for i in range(count):
            anchor, back, forward = chain[i]
            if not (_same(back, anchor) and _same(forward, anchor)):
                continue
            prev = chain[(i - 1) % count][0]
            nxt = chain[(i + 1) % count][0]
            v1 = (anchor[0] - prev[0], anchor[1] - prev[1])
            v2 = (nxt[0] - anchor[0], nxt[1] - anchor[1])
            len1 = math.hypot(*v1)
            len2 = math.hypot(*v2)
            if len1 < 1e-9 or len2 < 1e-9:
                continue
            cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
            if cross <= 1e-6 * max(1.0, len1 * len2):
                del chain[i]
                changed = True
                break
    return chain


def _unit(dx: float, dy: float) -> tuple[float, float]:
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return 0.0, 0.0
    return dx / length, dy / length


def _angle_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
    return math.degrees(math.acos(dot))


def _line_intersection(p, d, q, e):
    """Where ``p + t*d`` meets ``q + u*e``, or None when they are parallel."""
    denom = d[0] * e[1] - d[1] * e[0]
    if abs(denom) < 1e-9:
        return None
    dx, dy = q[0] - p[0], q[1] - p[1]
    t = (dx * e[1] - dy * e[0]) / denom
    return p[0] + t * d[0], p[1] + t * d[1]


def _handle_free(knot) -> bool:
    return _same(knot[1], knot[0]) and _same(knot[2], knot[0])


def _deviation(point, a, b) -> float:
    """Perpendicular distance from ``point`` to the line through ``a`` and ``b``."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(vx, vy)
    if length < 1e-9:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    return abs((point[0] - a[0]) * vy - (point[1] - a[1]) * vx) / length


def _perimeter(chain: list[list]) -> float:
    total = 0.0
    count = len(chain)
    for i in range(count):
        a = chain[i][0]
        b = chain[(i + 1) % count][0]
        total += math.hypot(b[0] - a[0], b[1] - a[1])
    return total


def _drop_stub(chain: list[list], i: int, j: int) -> None:
    """Delete the two knots of a stub, highest index first."""
    for k in sorted({i, j}, reverse=True):
        del chain[k]


def _shrink_handle(knot, target, forward: bool) -> None:
    """Pull a handle in so it cannot overshoot a shortened segment."""
    index = 2 if forward else 1
    handle = knot[index]
    dx, dy = handle[0] - knot[0][0], handle[1] - knot[0][1]
    handle_len = math.hypot(dx, dy)
    if handle_len < 1e-9:
        return
    span = math.hypot(target[0] - knot[0][0], target[1] - knot[0][1])
    if span < handle_len:
        ratio = max(0.0, span / handle_len)
        knot[index] = (knot[0][0] + dx * ratio, knot[0][1] + dy * ratio)


def _clean_chain(chain: list[list], max_stub: float = 6.0) -> list[list]:
    """Fold potrace's raster stubs into single, sharp, strokeable corners.

    potracer leaves 1-6 px stubs wherever the mask edge doubles back on itself,
    steps sideways, or rounds a corner off, and most are not straight: it fits a
    tiny curved chamfer that cuts the corner by a couple of pixels. Invisible in
    a fill, but Photoshop bevels any corner whose two neighbouring segments are
    shorter than the stroke, which is exactly what turns the M and E corners
    into chopped-off blocks.

    So a short run between two longer ones is never real geometry. When the two
    longer runs meet, the stub is a chamfer and becomes the corner they would
    have met at, with the neighbouring handles pulled in so nothing bulges past
    it. When they are one line, it is a raster step and gets bridged. Stubs only
    count when they are small next to their neighbours and the contour, so
    genuinely small shapes pass through untouched.
    """
    perimeter = _perimeter(chain)
    # Small details (a ® mark, a counter, a serif) are made of stubs already,
    # so folding one would cut the detail itself. Only clean contours where a
    # stub is genuinely small next to the whole outline.
    if perimeter < 40.0 * max_stub:
        return chain
    while len(chain) > 4 and perimeter > 0.0:
        count = len(chain)
        folded = False
        for i in range(count):
            j = (i + 1) % count
            head, tail = chain[i], chain[j]
            run = math.hypot(tail[0][0] - head[0][0], tail[0][1] - head[0][1])
            if run > max_stub or run * 25.0 > perimeter:
                continue
            prev = chain[(i - 1) % count]
            nxt = chain[(j + 1) % count]
            if math.hypot(head[0][0] - prev[0][0], head[0][1] - prev[0][1]) <= run:
                continue
            if math.hypot(nxt[0][0] - tail[0][0], nxt[0][1] - tail[0][1]) <= run:
                continue
            # Only fold stubs that carry no real curvature of their own: keep
            # the tail knot and its forward handle, but the handles on the
            # discarded side must be short, or a rounded cap would be eaten.
            kept = max(
                math.hypot(head[0][0] - head[1][0], head[0][1] - head[1][1]),
                math.hypot(head[0][0] - head[2][0], head[0][1] - head[2][1]),
                math.hypot(tail[0][0] - tail[1][0], tail[0][1] - tail[1][1]),
            )
            if kept > max_stub:
                continue
            # Chord directions: at 1-6 px the handles are no more reliable than
            # the anchors, and a long cap handle would read as a reversal.
            v_in = _unit(head[0][0] - prev[0][0], head[0][1] - prev[0][1])
            v_out = _unit(nxt[0][0] - tail[0][0], nxt[0][1] - tail[0][1])
            if v_in == (0.0, 0.0) or v_out == (0.0, 0.0):
                continue
            turn = _angle_between(v_in, v_out)
            if turn >= 150.0 and _handle_free(head) and _handle_free(tail):
                # hairline spur: the path walks out and straight back in again
                _drop_stub(chain, i, j)
                folded = True
                break
            corner = _line_intersection(head[0], v_in, tail[0], v_out)
            if corner is not None:
                offset = math.hypot(corner[0] - head[0][0], corner[1] - head[0][1])
                span_in = math.hypot(corner[0] - prev[0][0], corner[1] - prev[0][1])
                span_out = math.hypot(nxt[0][0] - corner[0], nxt[0][1] - corner[1])
                if (
                    offset <= run + 1.0
                    and span_in > 2.0 * run
                    and span_out > 2.0 * run
                ):
                    # Chamfer across a corner: both knots become the corner.
                    # Keep the tail knot, since its forward handle belongs to
                    # the run that survives; the short edge's own handles are
                    # the only ones being thrown away.
                    forward_handle = tail[2]
                    bare = _same(forward_handle, tail[0])
                    tail[0] = corner
                    tail[1] = corner
                    tail[2] = corner if bare else forward_handle
                    del chain[i]
                    _shrink_handle(prev, corner, forward=True)
                    _shrink_handle(nxt, corner, forward=False)
                    folded = True
                    break
            slack = max(1.0, 0.5 * run)
            if (
                turn < 20.0
                and _deviation(head[0], prev[0], nxt[0]) <= slack
                and _deviation(tail[0], prev[0], nxt[0]) <= slack
            ):
                # needle lying along the run: a raster step, not a feature, so
                # bridge the two long runs and let their ends keep the corners
                _drop_stub(chain, i, j)
                folded = True
                break
        if not folded:
            break
    return chain


# ---------------------------------------------------------------------------
# point reduction
# ---------------------------------------------------------------------------


def _direction(a, b) -> tuple[float, float]:
    return _unit(b[0] - a[0], b[1] - a[1])


def _bezier_point(bez, t: float):
    p0, c1, c2, p3 = bez
    r = 1.0 - t
    return (
        r * r * r * p0[0] + 3 * r * r * t * c1[0] + 3 * t * t * r * c2[0] + t * t * t * p3[0],
        r * r * r * p0[1] + 3 * r * r * t * c1[1] + 3 * t * t * r * c2[1] + t * t * t * p3[1],
    )


def _flatten_chain(
    chain: list[list], step: float = 2.0
) -> tuple[list[tuple[float, float]], list[int]]:
    """Sample the chain's cubics into a dense polyline.

    Also returns the indices of the knots that really are corners: potrace's
    handle-free knots where the outline genuinely turns. The fit below splits
    at those rather than smoothing over them.
    """
    points: list[tuple[float, float]] = []
    starts: list[int] = []
    count = len(chain)
    for i in range(count):
        head = chain[i]
        tail = chain[(i + 1) % count]
        starts.append(len(points))
        p0, p1, p2, p3 = head[0], head[2], tail[1], tail[0]
        span = (
            math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
        )
        steps = max(1, min(48, int(round(span / step))))
        for s in range(steps):
            t = s / steps
            r = 1.0 - t
            x = r * r * r * p0[0] + 3 * r * r * t * p1[0] + 3 * t * t * r * p2[0] + t * t * t * p3[0]
            y = r * r * r * p0[1] + 3 * r * r * t * p1[1] + 3 * t * t * r * p2[1] + t * t * t * p3[1]
            if not points or math.hypot(x - points[-1][0], y - points[-1][1]) > 1e-6:
                points.append((x, y))
    if not points:
        return [], []
    last = len(points) - 1
    total = len(points)
    # A knot without handles is only a corner worth keeping if the outline
    # actually turns there; potrace also drops the handles on gentle bends.
    # potrace also rounds many raster corners off with handles a fraction of
    # a pixel long (or a tiny chamfer), so give knots with negligible handles
    # next to their neighbouring runs the same chance to count as a corner.
    sharp: list[int] = []
    window = 3
    for i in range(count):
        knot = chain[i]
        anchor = knot[0]
        if not _handle_free(knot):
            prev_anchor = chain[(i - 1) % count][0]
            next_anchor = chain[(i + 1) % count][0]
            back_len = math.hypot(knot[1][0] - anchor[0], knot[1][1] - anchor[1])
            forward_len = math.hypot(knot[2][0] - anchor[0], knot[2][1] - anchor[1])
            span_in = math.hypot(anchor[0] - prev_anchor[0], anchor[1] - prev_anchor[1])
            span_out = math.hypot(next_anchor[0] - anchor[0], next_anchor[1] - anchor[1])
            slack = 0.25 * min(span_in, span_out)
            if slack <= 0.0 or max(back_len, forward_len) > slack:
                continue
        start = min(starts[i], last)
        low, high = max(0, start - 3), min(last, start + 3)
        index = min(
            range(low, high + 1),
            key=lambda k: (points[k][0] - anchor[0]) ** 2 + (points[k][1] - anchor[1]) ** 2,
        )
        before = points[(index - window) % total]
        after = points[(index + window) % total]
        v_in = _direction(before, points[index])
        v_out = _direction(points[index], after)
        if v_in == (0.0, 0.0) or v_out == (0.0, 0.0):
            continue
        if _angle_between(v_in, v_out) >= 30.0:
            sharp.append(index)
    return points, sorted(set(sharp))


def _chord_params(seq, first: int, last: int) -> list[float]:
    """Parameter values spread by distance along the span."""
    params = [0.0]
    for k in range(first + 1, last + 1):
        params.append(
            params[-1] + math.hypot(seq[k][0] - seq[k - 1][0], seq[k][1] - seq[k - 1][1])
        )
    total = params[-1]
    if total < 1e-9:
        return [k / max(1, last - first) for k in range(last - first + 1)]
    return [value / total for value in params]


def _fit_bezier(seq, first: int, last: int, t_in, t_out, params=None):
    """Least-squares cubic along a span, with the given end tangents."""
    p0, p3 = seq[first], seq[last]
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    if chord < 1e-9:
        return p0, p0, p3, p3
    third = chord / 3.0
    if last - first < 2:
        return (
            p0,
            (p0[0] + t_in[0] * third, p0[1] + t_in[1] * third),
            (p3[0] + t_out[0] * third, p3[1] + t_out[1] * third),
            p3,
        )
    if params is None:
        params = _chord_params(seq, first, last)

    c00 = c01 = c11 = x0 = x1 = 0.0
    for k in range(1, len(params) - 1):
        u = params[k]
        r = 1.0 - u
        b0, b1, b2, b3 = r * r * r, 3 * r * r * u, 3 * u * u * r, u * u * u
        ax, ay = t_in[0] * b1, t_in[1] * b1
        bx, by = t_out[0] * b2, t_out[1] * b2
        px = seq[first + k][0] - (b0 + b1) * p0[0] - (b2 + b3) * p3[0]
        py = seq[first + k][1] - (b0 + b1) * p0[1] - (b2 + b3) * p3[1]
        c00 += ax * ax + ay * ay
        c01 += ax * bx + ay * by
        c11 += bx * bx + by * by
        x0 += ax * px + ay * py
        x1 += bx * px + by * py

    determinant = c00 * c11 - c01 * c01
    if abs(determinant) > 1e-12:
        alpha1 = (x0 * c11 - x1 * c01) / determinant
        alpha2 = (c00 * x1 - c01 * x0) / determinant
    else:
        alpha1 = alpha2 = third
    if not (0.0 < alpha1 <= chord) or not (0.0 < alpha2 <= chord):
        alpha1 = alpha2 = third
    return (
        p0,
        (p0[0] + t_in[0] * alpha1, p0[1] + t_in[1] * alpha1),
        (p3[0] + t_out[0] * alpha2, p3[1] + t_out[1] * alpha2),
        p3,
    )


def _newton(params: list[float], seq, first: int, last: int, bez) -> list[float]:
    """Slide each parameter onto its closest point on the cubic.

    Without this, a cubic spanning a long arc is compared against points at the
    wrong parameter and looks far worse than it is, which splits the arc into
    needless extra knots.
    """
    p0, c1, c2, p3 = bez
    refined = [0.0]
    for k in range(1, last - first):
        u = params[k]
        r = 1.0 - u
        bx, by = _bezier_point(bez, u)
        dx = 3 * r * r * (c1[0] - p0[0]) + 6 * r * u * (c2[0] - c1[0]) + 3 * u * u * (p3[0] - c2[0])
        dy = 3 * r * r * (c1[1] - p0[1]) + 6 * r * u * (c2[1] - c1[1]) + 3 * u * u * (p3[1] - c2[1])
        ddx = 6 * r * (c2[0] - 2 * c1[0] + p0[0]) + 6 * u * (p3[0] - 2 * c2[0] + c1[0])
        ddy = 6 * r * (c2[1] - 2 * c1[1] + p0[1]) + 6 * u * (p3[1] - 2 * c2[1] + c1[1])
        ex, ey = bx - seq[first + k][0], by - seq[first + k][1]
        denominator = dx * dx + dy * dy + ex * ddx + ey * ddy
        value = u
        if abs(denominator) > 1e-9:
            value = u - (ex * dx + ey * dy) / denominator
        refined.append(min(1.0, max(value, refined[-1] + 1e-6)))
    refined.append(1.0)
    return refined


def _span_error(seq, first: int, last: int, bez, params: list[float]) -> tuple[float, int]:
    """Worst distance between the span's points and the fitted cubic."""
    worst = 0.0
    worst_at = (first + last) // 2
    for k in range(1, len(params) - 1):
        point = _bezier_point(bez, params[k])
        distance = math.hypot(point[0] - seq[first + k][0], point[1] - seq[first + k][1])
        if distance > worst:
            worst = distance
            worst_at = first + k
    return worst, worst_at


def _fit_span(seq, first: int, last: int, t_in, t_out, tolerance: float, depth: int, out: list) -> None:
    """Fit one cubic, splitting at the worst point until it is close enough."""
    if last <= first:
        return
    params = _chord_params(seq, first, last)
    bez = _fit_bezier(seq, first, last, t_in, t_out, params)
    for _ in range(3):
        params = _newton(params, seq, first, last, bez)
        bez = _fit_bezier(seq, first, last, t_in, t_out, params)
    error, split = _span_error(seq, first, last, bez, params)
    if error <= tolerance or last - first <= 2 or depth >= 14:
        out.append((first, last, bez[1], bez[2]))
        return
    if not first < split < last:
        split = (first + last) // 2
    middle = _direction(seq[split - 1], seq[split + 1])
    if middle == (0.0, 0.0):
        middle = _direction(seq[first], seq[last])
    _fit_span(seq, first, split, t_in, (-middle[0], -middle[1]), tolerance, depth + 1, out)
    _fit_span(seq, split, last, middle, t_out, tolerance, depth + 1, out)


def _leave_direction(seq, start: int, end: int, reach: float = 3.0) -> tuple[float, float]:
    """Direction leaving ``seq[start]`` along the outline.

    A corner that potrace rounded off bends over the first sample or two, so
    the very next sample can point into the rounding rather than along the run
    that follows it. Walk a few pixels along the outline before taking the
    direction, so a fit starting at the corner leaves along the real edge.
    """
    base = seq[start]
    previous = base
    travelled = 0.0
    step = 1 if end > start else -1
    index = start
    while index != end:
        index += step
        travelled += math.hypot(seq[index][0] - previous[0], seq[index][1] - previous[1])
        previous = seq[index]
        if travelled >= reach:
            break
    direction = _direction(base, previous)
    if direction == (0.0, 0.0) and index != start:
        direction = _direction(base, seq[start + step])
    return direction


def _reduce_chain(points, corners, tolerance: float, sharp_corners: bool = True) -> list[list] | None:
    """Refit the sampled outline as a handful of smooth cubics."""
    count = len(points)
    if count < 6:
        return None
    turn = corners[0] if corners else 0
    seq = points[turn:] + points[:turn]
    seq.append(seq[0])
    corner_set = {(corner - turn) % count for corner in corners}
    stops = sorted(corner_set) if corner_set else [0]
    if stops[0] != 0:
        stops.insert(0, 0)

    curves: list[tuple[int, int, tuple, tuple]] = []
    for k, first in enumerate(stops):
        last = stops[k + 1] if k + 1 < len(stops) else count
        if last <= first:
            continue
        t_in = _leave_direction(seq, first, last)
        t_out = _leave_direction(seq, last, first)
        if t_in == (0.0, 0.0):
            t_in = _direction(seq[first], seq[last])
        if t_out == (0.0, 0.0):
            t_out = _direction(seq[last], seq[first])
        _fit_span(seq, first, last, t_in, t_out, tolerance, 0, curves)

    knots: dict[int, list] = {}
    for first, last, forward, back in curves:
        start, end = first % count, last % count
        knots.setdefault(start, [seq[start], seq[start], seq[start]])[2] = forward
        knots.setdefault(end, [seq[end], seq[end], seq[end]])[1] = back
    if sharp_corners and corner_set:
        # Photoshop bevels a corner whose knot still carries handles, so give
        # the real corners none where the neighbouring runs can spare them.
        # Runs with real curvature keep their handle, and the knot stays a
        # corner because the two sides still have different tangents.
        #
        # A handle may only be dropped when the segment on that side is a
        # straight line. A cubic whose control point sits on the anchor but
        # whose other control point is off the chord has no usable tangent at
        # the corner, and Photoshop's stroke join then leaves a gap there.
        order = sorted(knots)
        position = {key: i for i, key in enumerate(order)}
        for index in corner_set:
            if index not in knots or _handle_free(knots[index]):
                continue
            knot = knots[index]
            at = position[index]
            before = order[(at - 1) % len(order)]
            after = order[(at + 1) % len(order)]
            saved = (knot[1], knot[2])
            if not _on_chord(knots[before][0], knots[before][2], knot[0]):
                knot[1] = saved[0]
            else:
                knot[1] = knot[0]
            if not _on_chord(knot[0], knots[after][1], knots[after][0]):
                knot[2] = saved[1]
            else:
                knot[2] = knot[0]
            triple = [knots[before], knot, knots[after]]
            run = _between(seq, before, index, count) + _between(seq, index, after, count)[1:]
            if _corner_deviation(triple, run) > tolerance:
                knot[1], knot[2] = saved
    if len(knots) < 3:
        return None
    return [knots[index] for index in sorted(knots)]


def _outline_arrays(points):
    """Polyline arrays used to measure distance to the flattened outline."""
    outline = np.asarray(points, dtype=float)
    starts = outline
    ends = np.roll(outline, -1, axis=0)
    spans = ends - starts
    lengths = np.maximum((spans * spans).sum(axis=1), 1e-12)
    return starts, spans, lengths


def _distance_to_outline(point, starts, spans, lengths) -> float:
    offset = point - starts
    along = np.clip((offset * spans).sum(axis=1) / lengths, 0.0, 1.0)
    nearest = starts + spans * along[:, None]
    return float(np.hypot(nearest[:, 0] - point[0], nearest[:, 1] - point[1]).min())


def _outline_deviation(chain: list[list], points) -> float:
    """Farthest the reduced chain strays from the outline it came from."""
    starts, spans, lengths = _outline_arrays(points)
    worst = 0.0
    count = len(chain)
    for i in range(count):
        knot = chain[i]
        following = chain[(i + 1) % count]
        bez = (knot[0], knot[2], following[1], following[0])
        for step in range(1, 6):
            point = _bezier_point(bez, step / 6.0)
            distance = _distance_to_outline(point, starts, spans, lengths)
            if distance > worst:
                worst = distance
    return worst


def _on_chord(start, control, end, slack: float = 0.5) -> bool:
    """True when ``control`` lies on the line through ``start`` and ``end``.

    A cubic with a control point on its anchor is only a straight line when
    the other control point is on the chord. If it is off the chord, the
    segment is a curve with no tangent at that end, which can make
    Photoshop's stroke join leave a gap at the corner.
    """
    if _same(control, start) or _same(control, end):
        return True
    return _deviation(control, start, end) <= slack


def _rotate_to_smooth(chain: list[list]) -> list[list]:
    """Start a closed contour at a smooth knot, away from a sharp corner.

    Photoshop can leave a gap in the stroke at the first/last knot of a
    closed subpath. Starting the contour at a smooth knot hides that seam:
    the two stroke edges meet along the same tangent, so no wedge is cut out.
    When the contour has no smooth knot, the least sharp corner is the next
    best seam.
    """
    count = len(chain)
    if count < 3:
        return chain
    smooth = [i for i, knot in enumerate(chain) if _is_smooth(knot[0], knot[1], knot[2])]
    if smooth:
        start = smooth[0]
    else:
        turns = []
        for i, knot in enumerate(chain):
            previous = chain[(i - 1) % count][0]
            following = chain[(i + 1) % count][0]
            turns.append(_angle_between(_direction(previous, knot[0]), _direction(knot[0], following)))
        start = min(range(count), key=lambda i: turns[i])
    return chain[start:] + chain[:start]


def _between(seq, start: int, end: int, count: int) -> list:
    """Outline samples walked from ``start`` to ``end``, wrapping at ``count``."""
    run = []
    index = start
    while True:
        run.append(seq[index])
        if index == end % count:
            return run
        index = (index + 1) % count


def _polyline_deviation(samples, polyline) -> float:
    """Largest distance from any of ``samples`` to the ``polyline``."""
    starts, spans, lengths = _outline_arrays(polyline)
    worst = 0.0
    for point in samples:
        distance = _distance_to_outline(point, starts, spans, lengths)
        if distance > worst:
            worst = distance
    return worst


def _corner_deviation(triple: list[list], outline_points) -> float:
    """Two-way gap between the outline and the two segments meeting at ``triple[1]``."""
    curve = []
    for i in range(2):
        knot = triple[i]
        following = triple[i + 1]
        bez = (knot[0], knot[2], following[1], following[0])
        for step in range(0, 17):
            curve.append(_bezier_point(bez, step / 16.0))
    if not curve:
        return float("inf")
    return max(
        _polyline_deviation(curve, outline_points),
        _polyline_deviation(outline_points, curve),
    )


def _simplify_chain(chain: list[list], tolerance: float) -> list[list]:
    """Trade potrace's dense knots for a few smooth cubics.

    potrace walks a rounded arch as a string of short straight-ish segments, so
    a curve ends up in Photoshop with a dozen knots on it. Flattening the chain
    and refitting it with a handful of cubics that stay within ``tolerance``
    pixels of the original outline keeps the same shape with far fewer points,
    while splitting at potrace's corners so they stay sharp.
    """
    points, corners = _flatten_chain(chain)
    if len(points) < 12:
        return chain
    width = max(p[0] for p in points) - min(p[0] for p in points)
    height = max(p[1] for p in points) - min(p[1] for p in points)
    if math.hypot(width, height) < 10.0 * tolerance:
        return chain  # a small detail: it is nearly all corner already

    allowed = max(1.0, 2.0 * tolerance)
    working = tolerance
    for _attempt in range(3):
        candidate = _reduce_chain(points, corners, working, True)
        if candidate is not None and len(candidate) < len(chain):
            if _outline_deviation(candidate, points) <= allowed:
                return _drop_redundant_knots(candidate)
        working *= 0.55
    return chain


def _is_smooth(anchor, back, forward) -> bool:
    in_dir = (anchor[0] - back[0], anchor[1] - back[1])
    out_dir = (forward[0] - anchor[0], forward[1] - anchor[1])
    len_in = math.hypot(*in_dir)
    len_out = math.hypot(*out_dir)
    if len_in < 1e-9 or len_out < 1e-9:
        return False
    cross = abs(in_dir[0] * out_dir[1] - in_dir[1] * out_dir[0])
    dot = in_dir[0] * out_dir[0] + in_dir[1] * out_dir[1]
    return cross <= 1e-6 * len_in * len_out and dot > 0


def trace_mask(mask: np.ndarray, opts: TraceOptions) -> list[csh.SubPath]:
    """Vectorise a boolean mask into closed Bezier subpaths."""
    if mask.size == 0 or not bool(mask.any()):
        return []

    # potracer's Bitmap inverts on construction, so hand it the complement to
    # have it trace the True pixels.
    bitmap = potrace.Bitmap(~mask)
    path = bitmap.trace(
        turdsize=max(0, int(opts.speck)),
        alphamax=opts.alphamax,
        opticurve=True,
        opttolerance=opts.opttolerance,
    )

    # The allowed deviation scales with the image, so the preview and the full
    # resolution export carry the same amount of detail.
    tolerance = opts.simplify * 0.004 * float(max(mask.shape[:2]))

    subpaths: list[csh.SubPath] = []
    for curve in path.curves:
        chain = _drop_redundant_knots(_clean_chain(_drop_redundant_knots(_curve_to_knots(curve))))
        if tolerance > 0.05 and len(chain) > 3:
            chain = _simplify_chain(chain, tolerance)
        if len(chain) < 3:
            continue
        chain = _rotate_to_smooth(chain)
        knots = [
            csh.Knot(
                anchor=anchor,
                back=back,
                forward=forward,
                linked=_is_smooth(anchor, back, forward),
            )
            for anchor, back, forward in chain
        ]
        subpaths.append(csh.SubPath(knots=knots, closed=True))
    return subpaths


def trace_image(
    img: Image.Image,
    opts: TraceOptions,
    name: str = "Shape",
) -> csh.Shape | None:
    """Full pipeline: image -> mask -> subpaths -> normalised Shape."""
    subpaths = trace_mask(build_mask(img, opts), opts)
    if not subpaths:
        return None
    return csh.make_shape(name, subpaths)


def trace_file(
    path: str,
    opts: TraceOptions | None = None,
    name: str | None = None,
) -> csh.Shape | None:
    opts = opts or TraceOptions()
    with Image.open(path) as handle:
        img = prepare_image(handle.copy(), opts.max_side)
    return trace_image(img, opts, name or "Shape")
