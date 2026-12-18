# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from dataclasses import dataclass, field
from math import floor, hypot
from typing import Iterable, Optional

from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry import Point as ShapelyPoint
from shapely.ops import nearest_points, substring

from ...stitch_plan import Stitch
from ...svg import PIXELS_PER_MM
from ...utils import prng
from ...utils.clamp_path import clamp_path_to_polygon
from ...utils.geometry import Point as InkstitchPoint
from ...utils.threading import check_stop_flag
from ..fill import east, stitch_row
from ..running_stitch import even_running_stitch, random_running_stitch
from .stitches import apply_stitches

RAGGED_EDGE_CACHE_VERSION = "ragged_v3"


@dataclass
class RaggedEdgeConfig:
    """Configuration for ragged-edge row perturbation and routing."""

    enabled: bool = False
    length_px: float = 0.0
    style: int = 0  # 0 = Feathered (per-row random), 1 = Tufted / Jagged (clustered)
    direction: int = 0  # 0 = Inward & Outward (centered), 1 = Outward only, 2 = Inward only
    sides: int = 0  # 0 = All row ends, 1 = Row start side only, 2 = Row end side only, 3 = Near edge guide
    frequency: float = 1.0  # tuft frequency multiplier for style=1
    random_seed: str = ""
    parallel_mode: str = "clean"  # future extensibility: "clean", "contour", "frayed"
    edge_guides: list = field(default_factory=list)  # list[LineString] when sides == 3

    @classmethod
    def from_fill(cls, fill) -> "RaggedEdgeConfig":
        """Build a RaggedEdgeConfig from a FillStitch element (or compatible object)."""
        enabled = bool(getattr(fill, "ragged_edge", False))

        raw_length = getattr(fill, "ragged_edge_length", None)
        if raw_length is None:
            raw_mm = getattr(fill, "ragged_edge_length_mm", 0.0)
            length_px = float(raw_mm or 0.0) * PIXELS_PER_MM
        else:
            length_px = float(raw_length or 0.0)
            if length_px <= 0.0:
                raw_mm = getattr(fill, "ragged_edge_length_mm", 0.0)
                if raw_mm:
                    length_px = float(raw_mm) * PIXELS_PER_MM

        style = int(getattr(fill, "ragged_edge_style", 0) or 0)
        direction = int(getattr(fill, "ragged_edge_direction", 0) or 0)
        sides = int(getattr(fill, "ragged_edge_sides", 0) or 0)
        raw_freq = getattr(fill, "ragged_edge_frequency", None)
        frequency = float(1.0 if raw_freq is None else raw_freq)
        random_seed = str(getattr(fill, "random_seed", "") or "")
        parallel_mode = str(
            getattr(fill, "ragged_edge_parallel_mode", None)
            or getattr(fill, "parallel_mode", None)
            or "clean"
        )

        if not enabled or length_px <= 0.0:
            return cls(
                enabled=False,
                length_px=0.0,
                style=style,
                direction=direction,
                sides=sides,
                frequency=frequency,
                random_seed=random_seed,
                parallel_mode=parallel_mode,
            )

        edge_guides: list = []
        if sides == 3 and hasattr(fill, "get_ragged_edge_guides"):
            guides = fill.get_ragged_edge_guides()
            if guides:
                for g in guides:
                    if g is None or g.is_empty:
                        continue
                    if isinstance(g, MultiLineString):
                        edge_guides.extend(ls for ls in g.geoms if not ls.is_empty)
                    else:
                        edge_guides.append(g)

        return cls(
            enabled=True,
            length_px=length_px,
            style=style,
            direction=direction,
            sides=sides,
            frequency=frequency,
            random_seed=random_seed,
            parallel_mode=parallel_mode,
            edge_guides=edge_guides,
        )

    def underlay_extra_inset_px(self) -> float:
        """Extra underlay inset (px) needed so underlay stays hidden inside ragged edges."""
        if not self.enabled or self.length_px <= 0.0:
            return 0.0
        if self.direction == 1:
            return 0.0
        if self.direction == 0:
            return 0.5 * self.length_px
        if self.direction == 2:
            return self.length_px
        return 0.0

    def core_inset_px(self) -> float:
        """Minimum distance inward from shape.exterior where every row is guaranteed solid."""
        if not self.enabled or self.length_px <= 0.0:
            return 0.0
        return self.underlay_extra_inset_px() + 0.8 * PIXELS_PER_MM


@dataclass
class RaggedSegment:
    """Perturbed straight fill segment with inset travel anchors."""

    row_idx: int
    pt_a: tuple[float, float]
    pt_b: tuple[float, float]
    anchor_a: tuple[float, float]
    anchor_b: tuple[float, float]
    ragged_a: bool
    ragged_b: bool


@dataclass
class RaggedCurvedSegment:
    """Perturbed curved fill segment with inset travel anchors."""

    row_idx: int
    line: LineString
    anchor_start: tuple[float, float]
    anchor_end: tuple[float, float]
    ragged_start: bool
    ragged_end: bool


def preprocess_shape_for_ragged_edge(shape, config: RaggedEdgeConfig):
    """Extension hook for parallel-edge displacement (no-op when parallel_mode == 'clean')."""
    if not config.enabled or config.length_px <= 0.0 or config.parallel_mode == "clean":
        return shape
    # Future extension hook for "contour" / "frayed" parallel-edge modes.
    return shape


def filter_parallel_rows_for_ragged_edge(rows, shape, config: RaggedEdgeConfig):
    """Extension hook for frayed parallel row filtering (no-op when parallel_mode == 'clean')."""
    if not config.enabled or config.length_px <= 0.0 or config.parallel_mode == "clean":
        return rows
    # Future extension hook for "contour" / "frayed" parallel-edge modes.
    return rows


def _to_xy(pt) -> tuple[float, float]:
    if hasattr(pt, "x") and hasattr(pt, "y"):
        return (float(pt.x), float(pt.y))
    return (float(pt[0]), float(pt[1]))


def _iter_polygons(geom) -> Iterable[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif hasattr(geom, "geoms"):
        for sub in geom.geoms:
            yield from _iter_polygons(sub)


def _min_distance_to_exteriors(pt_geom: ShapelyPoint, shape) -> float:
    if shape is None or shape.is_empty:
        return float("inf")
    polys = list(_iter_polygons(shape))
    if polys:
        return min(pt_geom.distance(poly.exterior) for poly in polys)
    return pt_geom.distance(shape.boundary)


def _value_noise_1d(seed: str, side_key: int, channel: str, pos: float) -> float:
    i0 = floor(pos)
    i1 = i0 + 1
    frac = pos - i0
    smooth = frac * frac * (3.0 - 2.0 * frac)
    v0 = float(prng.uniform_floats(seed, side_key, channel, i0)[0])
    v1 = float(prng.uniform_floats(seed, side_key, channel, i1)[0])
    return v0 + (v1 - v0) * smooth


def compute_ragged_offset(
    row_idx: int,
    side_key: int,
    config: RaggedEdgeConfig,
    row_spacing: float,
) -> float:
    """Return signed offset in px (positive = extend outward, negative = retract inward)."""
    if not config.enabled or config.length_px <= 0.0:
        return 0.0

    if config.style == 1:
        period = max(
            2.0,
            (2.5 * PIXELS_PER_MM / max(0.2, row_spacing)) / max(0.1, config.frequency),
        )
        pos = row_idx / period
        oct1 = _value_noise_1d(config.random_seed, side_key, "tuft_o1", pos)
        oct2 = _value_noise_1d(config.random_seed, side_key, "tuft_o2", pos * 2.0)
        tuft_wave = (oct1 + 0.35 * oct2) / 1.35
        jitter = float(prng.uniform_floats(config.random_seed, side_key, "tuft_jitter", row_idx)[0])
        u = 0.75 * tuft_wave + 0.25 * jitter
        u = max(0.0, min(1.0, u))
    else:
        u = float(prng.uniform_floats(config.random_seed, side_key, row_idx)[0])

    if config.direction == 1:
        return u * config.length_px
    if config.direction == 2:
        return -u * config.length_px
    return (u - 0.5) * config.length_px


def is_endpoint_eligible(
    pt,
    is_start_end: bool,
    shape,
    config: RaggedEdgeConfig,
    row_spacing: float,
) -> bool:
    """Return True if an endpoint lies on shape.exterior and matches config.sides."""
    if not config.enabled or config.length_px <= 0.0:
        return False

    pt_geom = ShapelyPoint(_to_xy(pt))
    exterior_tol = max(1.5, row_spacing * 1.5)
    if _min_distance_to_exteriors(pt_geom, shape) > exterior_tol:
        return False

    if config.sides == 0:
        return True
    if config.sides == 1:
        return bool(is_start_end)
    if config.sides == 2:
        return not bool(is_start_end)
    if config.sides == 3:
        if not config.edge_guides:
            return False
        guide_tol = max(config.length_px * 1.5, 4.0 * PIXELS_PER_MM)
        min_dist = min(
            (pt_geom.distance(g) for g in config.edge_guides if g is not None and not g.is_empty),
            default=float("inf"),
        )
        return min_dist <= guide_tol
    return False


def _clamp_retractions(
    orig_len: float,
    min_len: float,
    delta_a: float,
    delta_b: float,
) -> tuple[float, float]:
    """Scale down inward retractions so segment length stays >= min_len and never inverts."""
    retract_a = max(0.0, -delta_a)
    retract_b = max(0.0, -delta_b)
    max_retract = max(0.0, orig_len - min_len)
    total_retract = retract_a + retract_b
    if total_retract > max_retract and total_retract > 0.0:
        scale = max_retract / total_retract
        if delta_a < 0.0:
            delta_a *= scale
        if delta_b < 0.0:
            delta_b *= scale
    return delta_a, delta_b


def perturb_straight_segment(
    p0,
    p1,
    row_idx: int,
    angle: float,
    shape,
    config: RaggedEdgeConfig,
    row_spacing: float,
) -> RaggedSegment:
    """Perturb a straight fill row segment along east(angle) and compute inset anchors."""
    xy0 = _to_xy(p0)
    xy1 = _to_xy(p1)

    e = east(angle)
    ex, ey = float(e.x), float(e.y)
    proj0 = xy0[0] * ex + xy0[1] * ey
    proj1 = xy1[0] * ex + xy1[1] * ey
    lo, hi = (xy0, xy1) if proj0 <= proj1 else (xy1, xy0)

    orig_len = hypot(hi[0] - lo[0], hi[1] - lo[1])
    if orig_len < 1e-6:
        return RaggedSegment(row_idx, lo, hi, lo, hi, False, False)

    ux = (hi[0] - lo[0]) / orig_len
    uy = (hi[1] - lo[1]) / orig_len

    ragged_a = is_endpoint_eligible(lo, True, shape, config, row_spacing)
    ragged_b = is_endpoint_eligible(hi, False, shape, config, row_spacing)

    delta_0 = compute_ragged_offset(row_idx, 0, config, row_spacing) if ragged_a else 0.0
    delta_1 = compute_ragged_offset(row_idx, 1, config, row_spacing) if ragged_b else 0.0

    min_len = min(orig_len, max(0.4 * PIXELS_PER_MM, row_spacing))
    delta_0, delta_1 = _clamp_retractions(orig_len, min_len, delta_0, delta_1)

    pt_a = (lo[0] - delta_0 * ux, lo[1] - delta_0 * uy)
    pt_b = (hi[0] + delta_1 * ux, hi[1] + delta_1 * uy)
    new_len = hypot(pt_b[0] - pt_a[0], pt_b[1] - pt_a[1])

    core_inset = config.core_inset_px()

    if ragged_a:
        inset_a = min(new_len * 0.45, max(0.0, delta_0 + core_inset))
        anchor_a = (pt_a[0] + inset_a * ux, pt_a[1] + inset_a * uy)
    else:
        anchor_a = pt_a

    if ragged_b:
        inset_b = min(new_len * 0.45, max(0.0, delta_1 + core_inset))
        anchor_b = (pt_b[0] - inset_b * ux, pt_b[1] - inset_b * uy)
    else:
        anchor_b = pt_b

    return RaggedSegment(row_idx, pt_a, pt_b, anchor_a, anchor_b, ragged_a, ragged_b)


def _endpoint_unit_tangent(line: LineString, at_start: bool) -> tuple[float, float]:
    """Return unit vector pointing into the line at start, or out of the line at end."""
    coords = line.coords
    if at_start:
        p0 = coords[0]
        for c in coords[1:]:
            dx, dy = c[0] - p0[0], c[1] - p0[1]
            d = hypot(dx, dy)
            if d > 1e-6:
                return (dx / d, dy / d)
    else:
        p1 = coords[-1]
        for c in reversed(coords[:-1]):
            dx, dy = p1[0] - c[0], p1[1] - c[1]
            d = hypot(dx, dy)
            if d > 1e-6:
                return (dx / d, dy / d)
    return (1.0, 0.0)


def perturb_curved_segment(
    line: LineString,
    row_idx: int,
    shape,
    config: RaggedEdgeConfig,
    row_spacing: float,
) -> RaggedCurvedSegment:
    """Perturb a clipped curved LineString along endpoint tangents and compute inset anchors."""
    coords = [(float(c[0]), float(c[1])) for c in line.coords]
    if len(coords) < 2 or line.length < 1e-6:
        p0 = coords[0] if coords else (0.0, 0.0)
        p1 = coords[-1] if coords else (0.0, 0.0)
        return RaggedCurvedSegment(row_idx, line, p0, p1, False, False)

    ragged_start = is_endpoint_eligible(coords[0], True, shape, config, row_spacing)
    ragged_end = is_endpoint_eligible(coords[-1], False, shape, config, row_spacing)

    delta_start = compute_ragged_offset(row_idx, 0, config, row_spacing) if ragged_start else 0.0
    delta_end = compute_ragged_offset(row_idx, 1, config, row_spacing) if ragged_end else 0.0

    orig_len = line.length
    min_len = min(orig_len, max(0.4 * PIXELS_PER_MM, row_spacing))
    delta_start, delta_end = _clamp_retractions(orig_len, min_len, delta_start, delta_end)

    trim_start = max(0.0, -delta_start)
    trim_end = max(0.0, -delta_end)

    if trim_start > 1e-6 or trim_end > 1e-6:
        sub = substring(line, trim_start, max(trim_start + 1e-6, orig_len - trim_end))
        if isinstance(sub, LineString) and len(sub.coords) >= 2 and sub.length > 1e-6:
            trimmed = sub
        else:
            trimmed = line
    else:
        trimmed = line

    new_coords = [(float(c[0]), float(c[1])) for c in trimmed.coords]

    if delta_start > 0.0:
        tx, ty = _endpoint_unit_tangent(trimmed, at_start=True)
        new_coords.insert(0, (new_coords[0][0] - delta_start * tx, new_coords[0][1] - delta_start * ty))

    if delta_end > 0.0:
        tx, ty = _endpoint_unit_tangent(trimmed, at_start=False)
        new_coords.append((new_coords[-1][0] + delta_end * tx, new_coords[-1][1] + delta_end * ty))

    perturbed_line = LineString(new_coords)
    new_len = perturbed_line.length

    core_inset = config.core_inset_px()

    if ragged_start:
        inset_start = min(new_len * 0.45, max(0.0, delta_start + core_inset))
        p_anc = perturbed_line.interpolate(inset_start)
        anchor_start = (float(p_anc.x), float(p_anc.y))
    else:
        anchor_start = new_coords[0]

    if ragged_end:
        inset_end = min(new_len * 0.45, max(0.0, delta_end + core_inset))
        p_anc = perturbed_line.interpolate(max(0.0, new_len - inset_end))
        anchor_end = (float(p_anc.x), float(p_anc.y))
    else:
        anchor_end = new_coords[-1]

    return RaggedCurvedSegment(row_idx, perturbed_line, anchor_start, anchor_end, ragged_start, ragged_end)


def _fill_param(fill, name: str, default):
    val = getattr(fill, name, None)
    return default if val is None else val


def _pick_next_segment(
    remaining: list[tuple],
    current_pos: Stitch,
    current_row: int,
    last_interval: tuple[float, float],
    sweep_dir: int,
    margin: float,
) -> tuple[int, int]:
    """Select the next segment index in clean row-sweep order without cross-shape jumps."""
    cx, cy = current_pos.x, current_pos.y
    last_min, last_max = last_interval

    dir_best_i = None
    dir_best_key = None
    opp_best_i = None
    opp_best_key = None

    for idx, entry in enumerate(remaining):
        r, pt_a, pt_b, min_p, max_p = entry[0], entry[1], entry[2], entry[3], entry[4]
        dr = abs(r - current_row)
        if dr > 18:
            continue
        if min_p > last_max + margin or last_min > max_p + margin:
            continue
        d_end = min(hypot(pt_a[0] - cx, pt_a[1] - cy), hypot(pt_b[0] - cx, pt_b[1] - cy))
        key = (dr, d_end)
        in_sweep = (r >= current_row) if sweep_dir > 0 else (r <= current_row)
        if in_sweep:
            if dir_best_key is None or key < dir_best_key:
                dir_best_key = key
                dir_best_i = idx
        else:
            if opp_best_key is None or key < opp_best_key:
                opp_best_key = key
                opp_best_i = idx

    if dir_best_i is not None:
        return dir_best_i, sweep_dir
    if opp_best_i is not None:
        return opp_best_i, -sweep_dir

    global_best_i = 0
    global_best_dist = float("inf")
    for idx, entry in enumerate(remaining):
        pt_a, pt_b = entry[1], entry[2]
        d_end = min(hypot(pt_a[0] - cx, pt_a[1] - cy), hypot(pt_b[0] - cx, pt_b[1] - cy))
        if d_end < global_best_dist:
            global_best_dist = d_end
            global_best_i = idx
    return global_best_i, sweep_dir


def _build_travel_core_layers(shape, core_inset: float) -> list[list[Polygon]]:
    """Precompute nested inset polygon layers for routing internal travel inside the solid core."""
    if shape is None or shape.is_empty:
        return []

    base_polys = [p for p in _iter_polygons(shape) if not p.is_empty and p.area > 1e-6]
    if not base_polys:
        base_polys = [p for p in _iter_polygons(shape) if not p.is_empty]
    if not base_polys:
        return []

    if core_inset <= 0.0:
        return [base_polys]

    raw_insets = [core_inset, core_inset * 0.65, core_inset * 0.35, 0.5 * PIXELS_PER_MM]
    candidate_insets: list[float] = []
    for val in sorted(raw_insets, reverse=True):
        if val <= 1e-4 or val > core_inset + 1e-6:
            continue
        if not candidate_insets or abs(candidate_insets[-1] - val) > 1e-3:
            candidate_insets.append(val)

    layers: list[list[Polygon]] = []
    for inset in candidate_insets:
        try:
            shrunk = shape.buffer(-inset)
            if shrunk is None or shrunk.is_empty:
                continue
            if not shrunk.is_valid:
                shrunk = shrunk.buffer(0)
        except Exception:
            continue
        polys = [p for p in _iter_polygons(shrunk) if not p.is_empty and p.area > 1e-6]
        if polys:
            layers.append(polys)

    layers.append(base_polys)
    return layers


def _select_clamp_polygon(
    cur_pt: ShapelyPoint,
    tgt_pt: ShapelyPoint,
    shape,
    core_layers: Optional[list[list[Polygon]]],
    core_inset: float,
):
    """Select the deepest inset core polygon containing or closest to both endpoints."""
    if core_layers:
        max_dist = max(core_inset * 1.5, 4.0)
        tight_detour = 1.2 * PIXELS_PER_MM
        chord_dist = cur_pt.distance(tgt_pt)
        for layer in core_layers:
            if not layer:
                continue
            p_cur = min(layer, key=lambda p: p.distance(cur_pt))
            p_tgt = min(layer, key=lambda p: p.distance(tgt_pt))
            if p_cur is not p_tgt:
                continue
            d_cur = p_cur.distance(cur_pt)
            d_tgt = p_tgt.distance(tgt_pt)
            if d_cur > max_dist or d_tgt > max_dist:
                continue
            if d_cur > tight_detour or d_tgt > tight_detour:
                if chord_dist <= 1e-4 or d_cur + d_tgt > max(chord_dist * 1.15, core_inset * 2.2):
                    continue
                in_start = cur_pt if d_cur <= 1e-6 else nearest_points(cur_pt, p_cur)[1]
                in_end = tgt_pt if d_tgt <= 1e-6 else nearest_points(tgt_pt, p_cur)[1]
                if in_start.distance(in_end) < max(0.35 * chord_dist, 1.0):
                    continue
            elif d_cur > 0.2 and d_tgt > 0.2 and chord_dist > 1e-4:
                in_start = nearest_points(cur_pt, p_cur)[1]
                in_end = nearest_points(tgt_pt, p_cur)[1]
                if in_start.distance(in_end) < max(0.35 * chord_dist, 1.0):
                    continue
            return p_cur

    shape_polys = [p for p in _iter_polygons(shape) if not p.is_empty]
    if shape_polys:
        return min(shape_polys, key=lambda p: p.distance(cur_pt))
    return shape


def _select_clean_clamp_polygon(cur_pt: ShapelyPoint, tgt_pt: ShapelyPoint, shape):
    """Select a shallow boundary-inset polygon for clean-edge grazing travel."""
    if shape is not None and not shape.is_empty:
        try:
            shrunk = shape.buffer(-0.4 * PIXELS_PER_MM)
            if shrunk is not None and not shrunk.is_empty:
                if not shrunk.is_valid:
                    shrunk = shrunk.buffer(0)
                clean_polys = [p for p in _iter_polygons(shrunk) if not p.is_empty and p.area > 1e-6]
                if clean_polys:
                    p_cur = min(clean_polys, key=lambda p: p.distance(cur_pt))
                    p_tgt = min(clean_polys, key=lambda p: p.distance(tgt_pt))
                    if (
                        p_cur is p_tgt
                        and p_cur.distance(cur_pt) <= 1.2 * PIXELS_PER_MM
                        and p_cur.distance(tgt_pt) <= 1.2 * PIXELS_PER_MM
                    ):
                        return p_cur
        except Exception:
            pass

    shape_polys = [p for p in _iter_polygons(shape) if not p.is_empty]
    if shape_polys:
        return min(shape_polys, key=lambda p: p.distance(cur_pt))
    return shape


def _step_straight_travel(
    stitches: list[Stitch],
    current_pos: Stitch,
    target: tuple[float, float],
    dist: float,
    running_stitch_length: float,
    running_stitch_tolerance: float,
) -> None:
    """Emit straight internal travel if distance exceeds running stitch threshold."""
    if dist <= running_stitch_length * 1.25:
        return
    _append_travel_path(
        stitches,
        [(current_pos.x, current_pos.y), target],
        running_stitch_length,
        running_stitch_tolerance,
        include_last=False,
    )


def _can_step_straight_safely(
    direct_line: LineString,
    cur_pt: ShapelyPoint,
    tgt_pt: ShapelyPoint,
    shape,
) -> bool:
    """Return True if direct_line stays inside shape without approaching exteriors closer than endpoints."""
    try:
        if not direct_line.within(shape.buffer(0.25)):
            return False
    except Exception:
        return False
    min_end_ext = min(
        _min_distance_to_exteriors(cur_pt, shape),
        _min_distance_to_exteriors(tgt_pt, shape),
    )
    return _min_distance_to_exteriors(direct_line, shape) >= min_end_ext - 0.5


def _add_internal_travel(
    stitches: list[Stitch],
    current_pos: Stitch,
    target: tuple[float, float],
    shape,
    running_stitch_length: float,
    running_stitch_tolerance: float,
    core_layers: Optional[list[list[Polygon]]] = None,
    core_inset: float = 0.0,
    allow_shape_direct: bool = False,
    is_clean_bridge: bool = False,
) -> None:
    """Append clamped running-stitch travel inside the solid core from current_pos toward target."""
    dist = hypot(target[0] - current_pos.x, target[1] - current_pos.y)
    if dist <= 0.1 * PIXELS_PER_MM:
        return

    direct_line = LineString([(current_pos.x, current_pos.y), target])
    cur_pt = ShapelyPoint(current_pos.x, current_pos.y)
    tgt_pt = ShapelyPoint(target[0], target[1])
    has_shape = shape is not None and not shape.is_empty

    if (is_clean_bridge or allow_shape_direct) and has_shape:
        try:
            in_shape = bool(direct_line.within(shape.buffer(0.5)))
        except Exception:
            in_shape = False
        if in_shape:
            _step_straight_travel(
                stitches,
                current_pos,
                target,
                dist,
                running_stitch_length,
                running_stitch_tolerance,
            )
            return

    if not is_clean_bridge and has_shape and dist <= running_stitch_length * 1.25:
        if _can_step_straight_safely(direct_line, cur_pt, tgt_pt, shape):
            return

    if is_clean_bridge:
        clamp_poly = _select_clean_clamp_polygon(cur_pt, tgt_pt, shape)
    else:
        clamp_poly = _select_clamp_polygon(cur_pt, tgt_pt, shape, core_layers, core_inset)

    used_deepest_core = (
        not is_clean_bridge
        and core_layers
        and core_inset > 0.0
        and any(clamp_poly is p for p in core_layers[0])
    )
    if (
        not is_clean_bridge
        and not used_deepest_core
        and has_shape
        and dist <= max(core_inset * 1.8, running_stitch_length * 2.5)
        and _can_step_straight_safely(direct_line, cur_pt, tgt_pt, shape)
    ):
        _step_straight_travel(
            stitches,
            current_pos,
            target,
            dist,
            running_stitch_length,
            running_stitch_tolerance,
        )
        return

    if (
        clamp_poly is not None
        and not clamp_poly.is_empty
        and dist <= running_stitch_length * 1.25
        and direct_line.within(clamp_poly.buffer(0.25))
    ):
        return

    raw_path = [InkstitchPoint(current_pos.x, current_pos.y), InkstitchPoint(*target)]
    if clamp_poly is not None and not clamp_poly.is_empty:
        try:
            poly_tol = clamp_poly.buffer(1e-6)
            cur_inside = bool(poly_tol.contains(cur_pt))
            tgt_inside = bool(poly_tol.contains(tgt_pt))
            in_start_pt = cur_pt if cur_inside else nearest_points(cur_pt, clamp_poly)[1]
            in_end_pt = tgt_pt if tgt_inside else nearest_points(tgt_pt, clamp_poly)[1]

            if in_start_pt.distance(in_end_pt) <= 1e-4:
                clamped_pts = [InkstitchPoint(in_start_pt.x, in_start_pt.y)]
            else:
                inner_raw = [
                    InkstitchPoint(in_start_pt.x, in_start_pt.y),
                    InkstitchPoint(in_end_pt.x, in_end_pt.y),
                ]
                clamped = clamp_path_to_polygon(inner_raw, clamp_poly)
                if isinstance(clamped, LineString):
                    clamped_pts = [InkstitchPoint(c[0], c[1]) for c in clamped.coords]
                else:
                    clamped_pts = [InkstitchPoint(*_to_xy(p)) for p in clamped]
                if (
                    len(clamped_pts) >= 2
                    and in_start_pt.distance(in_end_pt) > 0.1
                    and hypot(clamped_pts[0].x - in_end_pt.x, clamped_pts[0].y - in_end_pt.y)
                    < hypot(clamped_pts[0].x - in_start_pt.x, clamped_pts[0].y - in_start_pt.y)
                ):
                    clamped_pts.reverse()

            travel_pts = []
            if not cur_inside:
                travel_pts.append(InkstitchPoint(current_pos.x, current_pos.y))
            travel_pts.extend(clamped_pts)
            if not tgt_inside:
                travel_pts.append(InkstitchPoint(*target))
        except Exception:
            travel_pts = raw_path
    else:
        travel_pts = raw_path

    if len(travel_pts) < 2:
        return

    even_pts = even_running_stitch(travel_pts, [running_stitch_length], running_stitch_tolerance)
    if not even_pts:
        even_pts = travel_pts

    for pt in even_pts:
        if hypot(pt.x - current_pos.x, pt.y - current_pos.y) < 1e-4:
            continue
        if hypot(pt.x - target[0], pt.y - target[1]) < 1e-4:
            continue
        if stitches and hypot(pt.x - stitches[-1].x, pt.y - stitches[-1].y) < 1e-4:
            continue
        stitches.append(Stitch(pt.x, pt.y, tags=("travel",)))


def _append_travel_path(
    stitches: list[Stitch],
    path_coords: list[tuple[float, float]],
    running_stitch_length: float,
    running_stitch_tolerance: float,
    include_last: bool,
) -> None:
    """Emit running-stitch travel along path_coords, skipping the start and optionally the end."""
    if len(path_coords) < 2:
        return

    total_len = sum(
        hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(path_coords[:-1], path_coords[1:])
    )
    if total_len <= 1e-4:
        return

    if total_len > running_stitch_length:
        pts = even_running_stitch(
            [InkstitchPoint(x, y) for x, y in path_coords],
            [running_stitch_length],
            running_stitch_tolerance,
        )
        emit_coords = [(float(p.x), float(p.y)) for p in pts] if pts else list(path_coords)
    else:
        emit_coords = list(path_coords)

    start_xy = path_coords[0]
    end_xy = path_coords[-1]
    for x, y in emit_coords:
        if hypot(x - start_xy[0], y - start_xy[1]) < 1e-4:
            continue
        if not include_last and hypot(x - end_xy[0], y - end_xy[1]) < 1e-4:
            continue
        if stitches and hypot(x - stitches[-1].x, y - stitches[-1].y) < 1e-4:
            continue
        stitches.append(Stitch(x, y, tags=("travel",)))

    if include_last and (not stitches or hypot(end_xy[0] - stitches[-1].x, end_xy[1] - stitches[-1].y) > 1e-4):
        stitches.append(Stitch(end_xy[0], end_xy[1], tags=("travel",)))


def _dedupe_consecutive_stitches(stitches: list[Stitch]) -> list[Stitch]:
    """Merge consecutive identical stitches while preserving all tags."""
    deduped: list[Stitch] = []
    for stitch in stitches:
        if deduped and hypot(stitch.x - deduped[-1].x, stitch.y - deduped[-1].y) < 1e-4:
            for tag in stitch.tags:
                deduped[-1].add_tag(tag)
        else:
            deduped.append(stitch)
    return deduped


def _trim_outer_travel(
    fill,
    stitches: list[Stitch],
    color_idx: int,
    active_colors: Optional[list],
) -> list[Stitch]:
    """Remove unnecessary leading/trailing travel stitches matching gradient fill rules."""
    if len(stitches) <= 1 or not active_colors:
        return stitches

    fill_underlay = bool(_fill_param(fill, "fill_underlay", False))
    stop_at_ending_point = bool(_fill_param(fill, "stop_at_ending_point", False))

    remove_before = 0
    if color_idx > 0 or not fill_underlay:
        for idx in range(len(stitches) - 1):
            if "travel" not in stitches[idx].tags:
                remove_before = idx
                break
        stitches = stitches[remove_before:]

    remove_after = len(stitches)
    if color_idx < len(active_colors) - 1 or not stop_at_ending_point:
        for idx in range(len(stitches) - 1, 0, -1):
            if "travel" not in stitches[idx].tags:
                remove_after = idx + 1
                break
        stitches = stitches[:remove_after]

    return stitches


def _bridge_between_segments(
    stitches: list[Stitch],
    shape,
    running_stitch_length: float,
    running_stitch_tolerance: float,
    exit_backtrack_coords: Optional[list[tuple[float, float]]],
    exit_anchor: tuple[float, float],
    end_is_ragged: bool,
    entry_anchor: tuple[float, float],
    beg: tuple[float, float],
    entry_stepout_coords: Optional[list[tuple[float, float]]],
    beg_is_ragged: bool,
    core_layers: Optional[list[list[Polygon]]] = None,
    core_inset: float = 0.0,
) -> None:
    """Backtrack into solid core, travel internally between anchors, and step out to next tip."""
    if not end_is_ragged and not beg_is_ragged:
        _add_internal_travel(
            stitches,
            stitches[-1],
            beg,
            shape,
            running_stitch_length,
            running_stitch_tolerance,
            core_layers=core_layers,
            core_inset=core_inset,
            allow_shape_direct=True,
            is_clean_bridge=True,
        )
        return

    if end_is_ragged and exit_backtrack_coords:
        _append_travel_path(
            stitches,
            exit_backtrack_coords,
            running_stitch_length,
            running_stitch_tolerance,
            include_last=True,
        )

    travel_target = entry_anchor if beg_is_ragged else beg
    _add_internal_travel(
        stitches,
        stitches[-1],
        travel_target,
        shape,
        running_stitch_length,
        running_stitch_tolerance,
        core_layers=core_layers,
        core_inset=core_inset,
        allow_shape_direct=False,
    )

    if beg_is_ragged:
        if hypot(entry_anchor[0] - stitches[-1].x, entry_anchor[1] - stitches[-1].y) > 1e-4:
            stitches.append(Stitch(entry_anchor[0], entry_anchor[1], tags=("travel",)))
        if entry_stepout_coords:
            _append_travel_path(
                stitches,
                entry_stepout_coords,
                running_stitch_length,
                running_stitch_tolerance,
                include_last=False,
            )


def _iter_geom_coords(geom) -> Iterable[tuple[float, float]]:
    """Yield (x, y) coordinates from any Shapely geometry or collection."""
    stack = [geom]
    while stack:
        g = stack.pop()
        if g is None or g.is_empty:
            continue
        if hasattr(g, "geoms"):
            stack.extend(g.geoms)
        elif hasattr(g, "coords"):
            for c in g.coords:
                yield (float(c[0]), float(c[1]))


def _clip_proj_range(
    p0: tuple[float, float],
    p1: tuple[float, float],
    shape,
    ux: float,
    uy: float,
) -> Optional[tuple[float, float]]:
    """Return (min_proj, max_proj) along (ux, uy) of the segment clipped to shape."""
    if shape is None or shape.is_empty:
        return None
    try:
        inter = LineString([p0, p1]).intersection(shape)
    except Exception:
        return None
    if inter is None or inter.is_empty:
        return None
    projs = [x * ux + y * uy for x, y in _iter_geom_coords(inter)]
    if not projs:
        return None
    return min(projs), max(projs)


def _emit_adjacent_cross_and_stepout(
    stitches: list[Stitch],
    join_nxt: tuple[float, float],
    next_beg: tuple[float, float],
    stepout_coords: list[tuple[float, float]],
    running_stitch_length: float,
    running_stitch_tolerance: float,
) -> None:
    """Emit cross-row travel to join_nxt and minimal stepout toward next_beg."""
    stepout_needed = hypot(next_beg[0] - join_nxt[0], next_beg[1] - join_nxt[1]) > 0.1 * PIXELS_PER_MM
    if hypot(join_nxt[0] - stitches[-1].x, join_nxt[1] - stitches[-1].y) > 0.1 * PIXELS_PER_MM:
        _append_travel_path(
            stitches,
            [(stitches[-1].x, stitches[-1].y), join_nxt],
            running_stitch_length,
            running_stitch_tolerance,
            include_last=stepout_needed,
        )
    elif stepout_needed and hypot(join_nxt[0] - stitches[-1].x, join_nxt[1] - stitches[-1].y) > 1e-4:
        stitches.append(Stitch(join_nxt[0], join_nxt[1], tags=("travel",)))

    if stepout_needed:
        _append_travel_path(
            stitches,
            stepout_coords,
            running_stitch_length,
            running_stitch_tolerance,
            include_last=False,
        )


def _try_adjacent_straight_bridge(
    stitches: list[Stitch],
    cur_pos: Stitch,
    beg: tuple[float, float],
    end: tuple[float, float],
    next_beg: tuple[float, float],
    next_end: tuple[float, float],
    shape,
    row_spacing: float,
    running_stitch_length: float,
    running_stitch_tolerance: float,
) -> bool:
    """Bridge an adjacent ragged straight row turn using minimal overhang-only travel."""
    if hypot(next_beg[0] - cur_pos.x, next_beg[1] - cur_pos.y) > 24.0:
        return False

    seg_dx = end[0] - beg[0]
    seg_dy = end[1] - beg[1]
    seg_len = hypot(seg_dx, seg_dy)
    if seg_len <= 1e-4:
        return False

    ux, uy = seg_dx / seg_len, seg_dy / seg_len
    if (next_end[0] - next_beg[0]) * ux + (next_end[1] - next_beg[1]) * uy >= 0.0:
        return False

    perp_dist = abs((next_beg[0] - end[0]) * (-uy) + (next_beg[1] - end[1]) * ux)
    if perp_dist > max(row_spacing * 2.5, 2.0 * PIXELS_PER_MM):
        return False

    p_beg = beg[0] * ux + beg[1] * uy
    p_cur = end[0] * ux + end[1] * uy
    p_nxt = next_beg[0] * ux + next_beg[1] * uy
    p_nxt_end = next_end[0] * ux + next_end[1] * uy

    p_min_seg = max(p_beg, p_nxt_end) + 0.1 * PIXELS_PER_MM
    p_max_seg = min(p_cur, p_nxt)
    if p_min_seg > p_max_seg:
        return False

    p_turn = p_max_seg
    join_cur = (end[0] + (p_turn - p_cur) * ux, end[1] + (p_turn - p_cur) * uy)
    join_nxt = (next_beg[0] + (p_turn - p_nxt) * ux, next_beg[1] + (p_turn - p_nxt) * uy)

    if shape is not None and not shape.is_empty:
        try:
            cur_inside = bool(shape.contains(ShapelyPoint(join_cur)))
            nxt_inside = bool(shape.contains(ShapelyPoint(join_nxt)))
        except Exception:
            return False

        if not cur_inside or not nxt_inside:
            cur_range = _clip_proj_range(beg, end, shape, ux, uy)
            nxt_range = _clip_proj_range(next_beg, next_end, shape, ux, uy)
            if cur_range is None or nxt_range is None:
                return False
            cur_mid = 0.5 * (cur_range[0] + cur_range[1])
            nxt_mid = 0.5 * (nxt_range[0] + nxt_range[1])
            p_cur_in = max(cur_mid, cur_range[1] - 0.5 * PIXELS_PER_MM)
            p_nxt_in = max(nxt_mid, nxt_range[1] - 0.5 * PIXELS_PER_MM)
            p_turn = min(p_turn, p_cur_in, p_nxt_in)

        p_turn = max(p_turn, p_min_seg)
        join_cur = (end[0] + (p_turn - p_cur) * ux, end[1] + (p_turn - p_cur) * uy)
        join_nxt = (next_beg[0] + (p_turn - p_nxt) * ux, next_beg[1] + (p_turn - p_nxt) * uy)

        try:
            shape_pt_tol = shape.buffer(0.1)
            if not (
                shape_pt_tol.contains(ShapelyPoint(join_cur))
                and shape_pt_tol.contains(ShapelyPoint(join_nxt))
                and LineString([join_cur, join_nxt]).within(shape.buffer(0.5))
            ):
                return False
        except Exception:
            return False
    else:
        p_turn = max(p_turn, p_min_seg)
        join_cur = (end[0] + (p_turn - p_cur) * ux, end[1] + (p_turn - p_cur) * uy)
        join_nxt = (next_beg[0] + (p_turn - p_nxt) * ux, next_beg[1] + (p_turn - p_nxt) * uy)

    if hypot(join_nxt[0] - join_cur[0], join_nxt[1] - join_cur[1]) > max(row_spacing * 3.0, 2.5 * PIXELS_PER_MM):
        return False

    if hypot(join_cur[0] - cur_pos.x, join_cur[1] - cur_pos.y) > 0.1 * PIXELS_PER_MM:
        _append_travel_path(
            stitches,
            [(cur_pos.x, cur_pos.y), join_cur],
            running_stitch_length,
            running_stitch_tolerance,
            include_last=True,
        )

    _emit_adjacent_cross_and_stepout(
        stitches,
        join_nxt,
        next_beg,
        [join_nxt, next_beg],
        running_stitch_length,
        running_stitch_tolerance,
    )
    return True


def route_ragged_straight_segments(
    segments: list[RaggedSegment],
    shape,
    fill,
    starting_point=None,
    color_idx: int = 0,
    active_colors: Optional[list] = None,
    angle: Optional[float] = None,
    ragged_config: Optional[RaggedEdgeConfig] = None,
) -> list[Stitch]:
    """Route straight RaggedSegments in row-sweep order with inset-anchor internal travel."""
    if not segments:
        return []

    cfg = ragged_config if ragged_config is not None else RaggedEdgeConfig.from_fill(fill)
    core_inset = cfg.core_inset_px()
    core_layers = _build_travel_core_layers(shape, core_inset)

    angle = float(_fill_param(fill, "angle", 0.0) if angle is None else angle)
    row_spacing = float(_fill_param(fill, "row_spacing", 0.25 * PIXELS_PER_MM))
    max_stitch_length = float(_fill_param(fill, "max_stitch_length", 3.0 * PIXELS_PER_MM))
    staggers = int(_fill_param(fill, "staggers", 4))
    skip_last = bool(_fill_param(fill, "skip_last", False))
    enable_random = bool(_fill_param(fill, "enable_random_stitch_length", False))
    random_jitter = float(_fill_param(fill, "random_stitch_length_jitter", 0.1))
    random_seed = str(_fill_param(fill, "random_seed", ""))
    running_stitch_length = float(_fill_param(fill, "running_stitch_length", 2.5 * PIXELS_PER_MM))
    running_stitch_tolerance = float(_fill_param(fill, "running_stitch_tolerance", 0.2 * PIXELS_PER_MM))

    east_vec = east(angle)
    ex, ey = float(east_vec.x), float(east_vec.y)
    margin = max_stitch_length * 2.0

    remaining = []
    for seg in segments:
        pa = seg.pt_a[0] * ex + seg.pt_a[1] * ey
        pb = seg.pt_b[0] * ex + seg.pt_b[1] * ey
        remaining.append((seg.row_idx, seg.pt_a, seg.pt_b, min(pa, pb), max(pa, pb), seg))

    if starting_point is not None and color_idx == 0:
        sx, sy = _to_xy(starting_point)
        start_i = min(
            range(len(remaining)),
            key=lambda idx: min(
                hypot(remaining[idx][1][0] - sx, remaining[idx][1][1] - sy),
                hypot(remaining[idx][2][0] - sx, remaining[idx][2][1] - sy),
            ),
        )
        r, _, _, min_p, max_p, seg = remaining.pop(start_i)
        enter_a = hypot(seg.pt_a[0] - sx, seg.pt_a[1] - sy) <= hypot(seg.pt_b[0] - sx, seg.pt_b[1] - sy)
    else:
        start_i = min(range(len(remaining)), key=lambda idx: (remaining[idx][0], remaining[idx][3]))
        r, _, _, min_p, max_p, seg = remaining.pop(start_i)
        pa = seg.pt_a[0] * ex + seg.pt_a[1] * ey
        pb = seg.pt_b[0] * ex + seg.pt_b[1] * ey
        enter_a = pa <= pb

    def _orient(s: RaggedSegment, from_a: bool):
        if from_a:
            return s.pt_a, s.pt_b, s.anchor_a, s.anchor_b, s.ragged_a, s.ragged_b
        return s.pt_b, s.pt_a, s.anchor_b, s.anchor_a, s.ragged_b, s.ragged_a

    beg, end, entry_anchor, exit_anchor, beg_is_ragged, end_is_ragged = _orient(seg, enter_a)

    stitches: list[Stitch] = []
    sweep_dir = 1
    current_row = r
    last_interval = (min_p, max_p)

    while True:
        check_stop_flag()
        stitch_row(
            stitches,
            InkstitchPoint(*beg),
            InkstitchPoint(*end),
            angle,
            row_spacing,
            max_stitch_length,
            staggers,
            skip_last and not end_is_ragged,
            enable_random,
            random_jitter,
            prng.join_args(random_seed, current_row),
        )

        if not remaining:
            break

        cur_pos = stitches[-1]
        anchor_ref = Stitch(exit_anchor[0], exit_anchor[1]) if end_is_ragged else cur_pos
        next_i, sweep_dir = _pick_next_segment(
            remaining,
            anchor_ref,
            current_row,
            last_interval,
            sweep_dir,
            margin,
        )
        r, _, _, min_p, max_p, next_seg = remaining.pop(next_i)

        dist_a = hypot(next_seg.anchor_a[0] - anchor_ref.x, next_seg.anchor_a[1] - anchor_ref.y)
        dist_b = hypot(next_seg.anchor_b[0] - anchor_ref.x, next_seg.anchor_b[1] - anchor_ref.y)
        next_beg, next_end, next_entry_anchor, next_exit_anchor, next_beg_ragged, next_end_ragged = _orient(
            next_seg, dist_a <= dist_b
        )

        bridged = False
        if (end_is_ragged or next_beg_ragged) and abs(r - current_row) <= 1:
            bridged = _try_adjacent_straight_bridge(
                stitches,
                cur_pos,
                beg,
                end,
                next_beg,
                next_end,
                shape,
                row_spacing,
                running_stitch_length,
                running_stitch_tolerance,
            )

        if not bridged:
            exit_backtrack = [(cur_pos.x, cur_pos.y), exit_anchor] if end_is_ragged else None
            entry_stepout = [next_entry_anchor, next_beg] if next_beg_ragged else None

            _bridge_between_segments(
                stitches,
                shape,
                running_stitch_length,
                running_stitch_tolerance,
                exit_backtrack,
                exit_anchor,
                end_is_ragged,
                next_entry_anchor,
                next_beg,
                entry_stepout,
                next_beg_ragged,
                core_layers=core_layers,
                core_inset=core_inset,
            )

        beg, end = next_beg, next_end
        entry_anchor, exit_anchor = next_entry_anchor, next_exit_anchor
        beg_is_ragged, end_is_ragged = next_beg_ragged, next_end_ragged
        current_row = r
        last_interval = (min_p, max_p)

    stitches = _dedupe_consecutive_stitches(stitches)
    stitches = _trim_outer_travel(fill, stitches, color_idx, active_colors)
    return stitches


def _stagger_curved_line(
    line: LineString,
    row_idx: int,
    row_spacing: float,
    max_stitch_length: float,
    staggers: int,
    enable_random: bool,
    random_jitter: float,
    running_stitch_tolerance: float,
    random_seed: str,
) -> list[tuple[float, float]]:
    if line.length < 1e-6:
        coords = list(line.coords)
        return [(float(coords[0][0]), float(coords[0][1]))] if coords else []

    if enable_random:
        points = [InkstitchPoint(*c) for c in line.coords]
        stitched_pts = random_running_stitch(
            points,
            [max_stitch_length],
            running_stitch_tolerance,
            random_jitter,
            prng.join_args(random_seed, row_idx),
        )
        if stitched_pts and len(stitched_pts) >= 2:
            return [(float(p.x), float(p.y)) for p in stitched_pts]

    staggered = apply_stitches(line, [max_stitch_length], staggers, row_spacing, row_idx)
    return [(float(c[0]), float(c[1])) for c in staggered.coords]


def _subpath_coords(line: LineString, start_dist: float, end_dist: float) -> list[tuple[float, float]]:
    """Extract ordered coordinates along line from start_dist to end_dist (supports reverse)."""
    if abs(end_dist - start_dist) <= 1e-6:
        return []
    lo = min(start_dist, end_dist)
    hi = max(start_dist, end_dist)
    sub = substring(line, lo, hi)
    if not isinstance(sub, LineString) or len(sub.coords) < 2:
        p0 = line.interpolate(start_dist)
        p1 = line.interpolate(end_dist)
        return [(float(p0.x), float(p0.y)), (float(p1.x), float(p1.y))]
    coords = [(float(c[0]), float(c[1])) for c in sub.coords]
    if end_dist < start_dist:
        coords.reverse()
    return coords


def _clip_line_dist_range(line: LineString, shape) -> Optional[tuple[float, float]]:
    """Return (min_dist, max_dist) along line that lies inside shape, or None."""
    if shape is None or shape.is_empty:
        return None
    try:
        inter = line.intersection(shape)
    except Exception:
        return None
    if inter is None or inter.is_empty:
        return None
    dists = [float(line.project(ShapelyPoint(x, y))) for x, y in _iter_geom_coords(inter)]
    if not dists:
        return None
    return min(dists), max(dists)


def _try_adjacent_curved_bridge(
    stitches: list[Stitch],
    cur_pos: Stitch,
    cur_line: LineString,
    nxt_line: LineString,
    end: tuple[float, float],
    next_beg: tuple[float, float],
    shape,
    row_spacing: float,
    running_stitch_length: float,
    running_stitch_tolerance: float,
) -> bool:
    """Bridge an adjacent ragged curved row turn using minimal overhang-only travel."""
    if cur_line.length <= 1e-4 or nxt_line.length <= 1e-4:
        return False
    if hypot(next_beg[0] - cur_pos.x, next_beg[1] - cur_pos.y) > 24.0:
        return False

    u_cur = _endpoint_unit_tangent(cur_line, at_start=False)
    u_nxt = _endpoint_unit_tangent(nxt_line, at_start=True)
    if u_cur[0] * u_nxt[0] + u_cur[1] * u_nxt[1] >= 0.0:
        return False

    max_bridge_dist = max(row_spacing * 3.0, 2.5 * PIXELS_PER_MM)
    cur_len = cur_line.length
    nxt_len = nxt_line.length

    has_shape = shape is not None and not shape.is_empty
    if has_shape:
        try:
            end_inside = bool(shape.contains(ShapelyPoint(end)))
            nxt_beg_inside = bool(shape.contains(ShapelyPoint(next_beg)))
        except Exception:
            return False

        if end_inside:
            cur_inside_max = cur_len
        else:
            cur_range = _clip_line_dist_range(cur_line, shape)
            if cur_range is None:
                return False
            cur_mid = 0.5 * (cur_range[0] + cur_range[1])
            cur_inside_max = max(cur_mid, cur_range[1] - 0.5 * PIXELS_PER_MM)

        if nxt_beg_inside:
            nxt_inside_min = 0.0
        else:
            nxt_range = _clip_line_dist_range(nxt_line, shape)
            if nxt_range is None:
                return False
            nxt_mid = 0.5 * (nxt_range[0] + nxt_range[1])
            nxt_inside_min = min(nxt_mid, nxt_range[0] + 0.5 * PIXELS_PER_MM)
    else:
        cur_inside_max = cur_len
        nxt_inside_min = 0.0

    d_on_cur = float(cur_line.project(ShapelyPoint(next_beg)))
    d_on_nxt = float(nxt_line.project(ShapelyPoint(end)))

    candidates: list[tuple[float, float, float, tuple[float, float], tuple[float, float]]] = []

    def _eval_candidate(d_cur: float, d_nxt: float) -> None:
        if d_cur < 0.1 * PIXELS_PER_MM or d_nxt > nxt_len - 0.1 * PIXELS_PER_MM:
            return
        p_cur = cur_line.interpolate(d_cur)
        p_nxt = nxt_line.interpolate(d_nxt)
        j_cur = (float(p_cur.x), float(p_cur.y))
        j_nxt = (float(p_nxt.x), float(p_nxt.y))
        bridge_dist = hypot(j_nxt[0] - j_cur[0], j_nxt[1] - j_cur[1])
        if bridge_dist > max_bridge_dist:
            return
        if has_shape:
            try:
                if not (
                    shape.buffer(0.1).contains(p_cur)
                    and shape.buffer(0.1).contains(p_nxt)
                    and LineString([j_cur, j_nxt]).within(shape.buffer(0.5))
                ):
                    return
            except Exception:
                return
        cost = (cur_len - d_cur) + d_nxt + bridge_dist
        candidates.append((cost, d_cur, d_nxt, j_cur, j_nxt))

    # Candidate A: anchor on cur_line
    d_cur_a = min(d_on_cur, cur_inside_max)
    p_cur_a = cur_line.interpolate(d_cur_a)
    d_proj_nxt_a = float(nxt_line.project(p_cur_a))
    d_nxt_a = max(d_proj_nxt_a, nxt_inside_min)
    if d_nxt_a > d_proj_nxt_a + 1e-4:
        p_nxt_a = nxt_line.interpolate(d_nxt_a)
        d_cur_a = min(cur_inside_max, float(cur_line.project(p_nxt_a)))
    _eval_candidate(d_cur_a, d_nxt_a)

    # Candidate B: anchor on nxt_line
    d_nxt_b = max(d_on_nxt, nxt_inside_min)
    p_nxt_b = nxt_line.interpolate(d_nxt_b)
    d_proj_cur_b = float(cur_line.project(p_nxt_b))
    d_cur_b = min(d_proj_cur_b, cur_inside_max)
    if d_cur_b < d_proj_cur_b - 1e-4:
        p_cur_b = cur_line.interpolate(d_cur_b)
        d_nxt_b = max(nxt_inside_min, float(nxt_line.project(p_cur_b)))
    _eval_candidate(d_cur_b, d_nxt_b)

    if not candidates:
        return False

    _, d_join_cur, d_join_nxt, join_cur, join_nxt = min(candidates, key=lambda c: c[0])

    cur_dist = float(cur_line.project(ShapelyPoint(cur_pos.x, cur_pos.y)))
    if hypot(join_cur[0] - cur_pos.x, join_cur[1] - cur_pos.y) > 0.1 * PIXELS_PER_MM:
        backtrack = _subpath_coords(cur_line, cur_dist, d_join_cur)
        if not backtrack:
            backtrack = [(cur_pos.x, cur_pos.y), join_cur]
        _append_travel_path(
            stitches,
            backtrack,
            running_stitch_length,
            running_stitch_tolerance,
            include_last=True,
        )

    stepout = _subpath_coords(nxt_line, d_join_nxt, 0.0)
    if not stepout:
        stepout = [join_nxt, next_beg]
    _emit_adjacent_cross_and_stepout(
        stitches,
        join_nxt,
        next_beg,
        stepout,
        running_stitch_length,
        running_stitch_tolerance,
    )
    return True


def route_ragged_curved_segments(
    segments: list[RaggedCurvedSegment],
    shape,
    fill,
    starting_point=None,
    color_idx: int = 0,
    active_colors: Optional[list] = None,
    ragged_config: Optional[RaggedEdgeConfig] = None,
) -> list[Stitch]:
    """Route curved RaggedCurvedSegments in row-sweep order with inset-anchor internal travel."""
    if not segments:
        return []

    cfg = ragged_config if ragged_config is not None else RaggedEdgeConfig.from_fill(fill)
    core_inset = cfg.core_inset_px()
    core_layers = _build_travel_core_layers(shape, core_inset)

    angle = float(_fill_param(fill, "angle", 0.0))
    row_spacing = float(_fill_param(fill, "row_spacing", 0.25 * PIXELS_PER_MM))
    max_stitch_length = float(_fill_param(fill, "max_stitch_length", 3.0 * PIXELS_PER_MM))
    staggers = int(_fill_param(fill, "staggers", 4))
    skip_last = bool(_fill_param(fill, "skip_last", False))
    enable_random = bool(_fill_param(fill, "enable_random_stitch_length", False))
    random_jitter = float(_fill_param(fill, "random_stitch_length_jitter", 0.1))
    random_seed = str(_fill_param(fill, "random_seed", ""))
    running_stitch_length = float(_fill_param(fill, "running_stitch_length", 2.5 * PIXELS_PER_MM))
    running_stitch_tolerance = float(_fill_param(fill, "running_stitch_tolerance", 0.2 * PIXELS_PER_MM))

    # Compute a dominant chord axis for interval overlap checks across curved rows.
    sum_dx = sum(seg.line.coords[-1][0] - seg.line.coords[0][0] for seg in segments if len(seg.line.coords) >= 2)
    sum_dy = sum(seg.line.coords[-1][1] - seg.line.coords[0][1] for seg in segments if len(seg.line.coords) >= 2)
    chord_len = hypot(sum_dx, sum_dy)
    if chord_len > 1e-6:
        ax, ay = sum_dx / chord_len, sum_dy / chord_len
    else:
        e = east(angle)
        ax, ay = float(e.x), float(e.y)

    margin = max_stitch_length * 2.0

    remaining = []
    for seg in segments:
        coords = seg.line.coords
        if len(coords) < 2:
            continue
        pt_a = (float(coords[0][0]), float(coords[0][1]))
        pt_b = (float(coords[-1][0]), float(coords[-1][1]))
        pa = pt_a[0] * ax + pt_a[1] * ay
        pb = pt_b[0] * ax + pt_b[1] * ay
        remaining.append((seg.row_idx, pt_a, pt_b, min(pa, pb), max(pa, pb), seg))

    if not remaining:
        return []

    if starting_point is not None and color_idx == 0:
        sx, sy = _to_xy(starting_point)
        start_i = min(
            range(len(remaining)),
            key=lambda idx: min(
                hypot(remaining[idx][1][0] - sx, remaining[idx][1][1] - sy),
                hypot(remaining[idx][2][0] - sx, remaining[idx][2][1] - sy),
            ),
        )
        r, pt_a, pt_b, min_p, max_p, seg = remaining.pop(start_i)
        enter_start = hypot(pt_a[0] - sx, pt_a[1] - sy) <= hypot(pt_b[0] - sx, pt_b[1] - sy)
    else:
        start_i = min(range(len(remaining)), key=lambda idx: (remaining[idx][0], remaining[idx][3]))
        r, pt_a, pt_b, min_p, max_p, seg = remaining.pop(start_i)
        pa = pt_a[0] * ax + pt_a[1] * ay
        pb = pt_b[0] * ax + pt_b[1] * ay
        enter_start = pa <= pb

    def _orient(s: RaggedCurvedSegment, from_start: bool):
        c0 = (float(s.line.coords[0][0]), float(s.line.coords[0][1]))
        c1 = (float(s.line.coords[-1][0]), float(s.line.coords[-1][1]))
        if from_start:
            return s.line, c0, c1, s.anchor_start, s.anchor_end, s.ragged_start, s.ragged_end
        rev = LineString(s.line.coords[::-1])
        return rev, c1, c0, s.anchor_end, s.anchor_start, s.ragged_end, s.ragged_start

    directed_line, beg, end, entry_anchor, exit_anchor, beg_is_ragged, end_is_ragged = _orient(seg, enter_start)
    current_from_start = enter_start

    stitches: list[Stitch] = []
    sweep_dir = 1
    current_row = r
    last_interval = (min_p, max_p)

    while True:
        check_stop_flag()
        row_coords = _stagger_curved_line(
            seg.line,
            current_row,
            row_spacing,
            max_stitch_length,
            staggers,
            enable_random,
            random_jitter,
            running_stitch_tolerance,
            random_seed,
        )
        if not current_from_start:
            row_coords = list(reversed(row_coords))

        if skip_last and not end_is_ragged and len(row_coords) > 2:
            row_coords = row_coords[:-1]

        if len(row_coords) == 1:
            stitches.append(Stitch(row_coords[0][0], row_coords[0][1], tags=("fill_row_start", "fill_row_end")))
        elif len(row_coords) >= 2:
            stitches.append(Stitch(row_coords[0][0], row_coords[0][1], tags=("fill_row_start",)))
            for x, y in row_coords[1:-1]:
                stitches.append(Stitch(x, y, tags=("fill_row",)))
            stitches.append(Stitch(row_coords[-1][0], row_coords[-1][1], tags=("fill_row_end",)))

        if not remaining:
            break

        cur_pos = stitches[-1]
        anchor_ref = Stitch(exit_anchor[0], exit_anchor[1]) if end_is_ragged else cur_pos
        next_i, sweep_dir = _pick_next_segment(
            remaining,
            anchor_ref,
            current_row,
            last_interval,
            sweep_dir,
            margin,
        )
        r, _, _, min_p, max_p, next_seg = remaining.pop(next_i)

        dist_start = hypot(next_seg.anchor_start[0] - anchor_ref.x, next_seg.anchor_start[1] - anchor_ref.y)
        dist_end = hypot(next_seg.anchor_end[0] - anchor_ref.x, next_seg.anchor_end[1] - anchor_ref.y)
        next_from_start = dist_start <= dist_end

        (
            next_directed_line,
            next_beg,
            next_end,
            next_entry_anchor,
            next_exit_anchor,
            next_beg_ragged,
            next_end_ragged,
        ) = _orient(next_seg, next_from_start)

        bridged = False
        if (end_is_ragged or next_beg_ragged) and abs(r - current_row) <= 1:
            bridged = _try_adjacent_curved_bridge(
                stitches,
                cur_pos,
                directed_line,
                next_directed_line,
                end,
                next_beg,
                shape,
                row_spacing,
                running_stitch_length,
                running_stitch_tolerance,
            )

        if not bridged:
            exit_backtrack = None
            if end_is_ragged:
                exit_dist = directed_line.project(ShapelyPoint(exit_anchor))
                cur_dist = directed_line.project(ShapelyPoint(cur_pos.x, cur_pos.y))
                exit_backtrack = _subpath_coords(directed_line, cur_dist, exit_dist)
                if not exit_backtrack:
                    exit_backtrack = [(cur_pos.x, cur_pos.y), exit_anchor]

            entry_stepout = None
            if next_beg_ragged:
                entry_dist = next_directed_line.project(ShapelyPoint(next_entry_anchor))
                entry_stepout = _subpath_coords(next_directed_line, entry_dist, 0.0)
                if not entry_stepout:
                    entry_stepout = [next_entry_anchor, next_beg]

            _bridge_between_segments(
                stitches,
                shape,
                running_stitch_length,
                running_stitch_tolerance,
                exit_backtrack,
                exit_anchor,
                end_is_ragged,
                next_entry_anchor,
                next_beg,
                entry_stepout,
                next_beg_ragged,
                core_layers=core_layers,
                core_inset=core_inset,
            )

        seg = next_seg
        directed_line = next_directed_line
        current_from_start = next_from_start
        beg, end = next_beg, next_end
        entry_anchor, exit_anchor = next_entry_anchor, next_exit_anchor
        beg_is_ragged, end_is_ragged = next_beg_ragged, next_end_ragged
        current_row = r
        last_interval = (min_p, max_p)

    stitches = _dedupe_consecutive_stitches(stitches)
    stitches = _trim_outer_travel(fill, stitches, color_idx, active_colors)
    return stitches
