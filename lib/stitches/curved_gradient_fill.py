"""Module for Curved Gradient Fill."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from collections import defaultdict
from math import ceil, floor, sqrt
from random import random

import numpy as np
from inkex import Color
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, split, unary_union

from lib.utils import prng
from ..utils.geometry import Point as InkstitchPoint, ensure_multi_polygon
from ..utils.threading import check_stop_flag
from .linear_gradient_fill import (
    _add_lines,
    _get_stitch_groups,
    fixed_angle_gradient_fill,
    linear_gradient_fill,
)
from .running_stitch import random_running_stitch
from .utils.ragged_edge import RaggedEdgeConfig, preprocess_shape_for_ragged_edge
from .utils.stitches import apply_stitches


def _fallback_fill(fill, shape, starting_point, ending_point):
    if fill.gradient is not None:
        return linear_gradient_fill(fill, shape, starting_point, ending_point)
    return fill.do_tatami_fill(shape, starting_point, ending_point)


def curved_gradient_fill(fill, shape, starting_point, ending_point):
    """
    Main entry point for curved gradient fill.
    Dispatches to Follow Curves or Fixed Angle based on curved_gradient_strategy.
    """
    guides = fill.get_curved_gradient_guides()
    if not guides:
        return _fallback_fill(fill, shape, starting_point, ending_point)

    strategy = getattr(fill, 'curved_gradient_strategy', 0)
    if strategy in (1, 2):
        return curved_gradient_fixed_angle(fill, shape, guides, starting_point, ending_point)
    else:
        return curved_gradient_follow_curves(fill, shape, guides, starting_point, ending_point)


def _sort_and_reverse_prepared_guides(fill, prepared):
    """Sort >=3 guide curves spatially along their progression axis, then apply reverse flag."""
    if len(prepared) >= 3:
        c_first = prepared[0][0].centroid
        c_last = prepared[-1][0].centroid
        v = np.array([c_last.x - c_first.x, c_last.y - c_first.y])
        if np.linalg.norm(v) < 1e-6:
            centroids = np.array([[p[0].centroid.x, p[0].centroid.y] for p in prepared])
            mean_c = np.mean(centroids, axis=0)
            centered = centroids - mean_c
            _, _, vt = np.linalg.svd(centered)
            v = vt[0]
        if np.linalg.norm(v) > 1e-6:
            v = v / np.linalg.norm(v)
            projs = [float(np.dot(np.array([p[0].centroid.x, p[0].centroid.y]), v)) for p in prepared]
            if not all(projs[i] <= projs[i + 1] for i in range(len(projs) - 1)):
                prepared.sort(key=lambda item: float(np.dot(np.array([item[0].centroid.x, item[0].centroid.y]), v)))

    if getattr(fill, 'curved_gradient_reverse', False):
        prepared = list(reversed(prepared))
    return prepared


def _signed_distances_to_polyline(pts: np.ndarray, poly_coords: np.ndarray, normal_sign: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute unsigned distance `d` and signed distance `sd` from points `pts` (M, 2)
    to polyline `poly_coords` (N, 2) using oriented segment unit normals.
    """
    A = poly_coords[:-1]
    B = poly_coords[1:]
    AB = B - A
    AB_len_sq = np.sum(AB ** 2, axis=1)
    safe_len_sq = np.maximum(AB_len_sq, 1e-12)

    AP = pts[:, None, :] - A[None, :, :]
    u = np.sum(AP * AB[None, :, :], axis=2) / safe_len_sq[None, :]
    u = np.clip(u, 0.0, 1.0)
    Q = A[None, :, :] + u[:, :, None] * AB[None, :, :]
    diff = pts[:, None, :] - Q
    dist_sq = np.sum(diff ** 2, axis=2)

    best_seg = np.argmin(dist_sq, axis=1)
    row_idx = np.arange(len(pts))
    d = np.sqrt(np.maximum(dist_sq[row_idx, best_seg], 0.0))

    AB_len = np.sqrt(safe_len_sq)
    normals = normal_sign * np.column_stack([-AB[:, 1], AB[:, 0]]) / AB_len[:, None]
    sd = np.sum(diff[row_idx, best_seg] * normals[best_seg], axis=1)
    return d, sd


def curved_gradient_fixed_angle(fill, shape, guides, starting_point, ending_point):
    """
    Fixed Angle strategy:
    Straight stitch rows at fill.angle across the shape, with colors transitioning
    smoothly along the curved distance field defined by the guide curves.
    """
    prepared = []
    for geom, color in guides:
        curve = prepare_guide_curve(geom, shape)
        if len(curve.coords) >= 2:
            prepared.append((curve, color))

    if not prepared:
        return _fallback_fill(fill, shape, starting_point, ending_point)

    prepared = _sort_and_reverse_prepared_guides(fill, prepared)

    resampled = [resample_curve(prepared[0][0], 64)]
    for j in range(1, len(prepared)):
        resampled.append(align_curve_directions(resampled[j - 1], resample_curve(prepared[j][0], 64)))

    coords_list = [np.asarray(c.coords, dtype=float)[:, :2] for c in resampled]
    guide_colors = [p[1] for p in prepared]
    K = len(coords_list)

    normal_signs = []
    if K == 1:
        normal_signs.append(1.0)
    else:
        for j in range(K):
            AB = coords_list[j][1:] - coords_list[j][:-1]
            seg_lens = np.maximum(np.linalg.norm(AB, axis=1, keepdims=True), 1e-9)
            n_raw = np.column_stack([-AB[:, 1], AB[:, 0]]) / seg_lens
            if j < K - 1:
                diff = 0.5 * (
                    (coords_list[j + 1][:-1] - coords_list[j][:-1])
                    + (coords_list[j + 1][1:] - coords_list[j][1:])
                )
            else:
                diff = 0.5 * (
                    (coords_list[K - 1][:-1] - coords_list[K - 2][:-1])
                    + (coords_list[K - 1][1:] - coords_list[K - 2][1:])
                )
            avg_dot = float(np.mean(np.sum(diff * n_raw, axis=1)))
            normal_signs.append(1.0 if avg_dot >= 0.0 else -1.0)

    shape_polys = list(shape.geoms) if hasattr(shape, 'geoms') else [shape]
    ext_pts = [
        np.asarray(poly.exterior.coords, dtype=float)[:, :2]
        for poly in shape_polys
        if isinstance(poly, Polygon) and not poly.is_empty
    ]
    shape_pts = np.vstack(ext_pts) if ext_pts else np.zeros((1, 2), dtype=float)

    if K == 1:
        if fill.color == guide_colors[0]:
            active_colors = [guide_colors[0]]

            def eval_field_fn(pts):
                n = len(pts)
                return np.zeros(n, dtype=int), np.zeros(n, dtype=float)
        else:
            d_shape, _ = _signed_distances_to_polyline(shape_pts, coords_list[0], normal_signs[0])
            max_shape_d = max(1e-9, float(np.max(d_shape)))
            active_colors = [guide_colors[0], fill.color]

            def eval_field_fn(pts):
                d_0, _ = _signed_distances_to_polyline(pts, coords_list[0], normal_signs[0])
                stop_indices = np.zeros(len(pts), dtype=int)
                t_vals = np.clip(d_0 / max_shape_d, 0.0, 1.0)
                return stop_indices, t_vals

        return fixed_angle_gradient_fill(fill, shape, active_colors, eval_field_fn, starting_point, ending_point)

    ends_mode = getattr(fill, 'curved_gradient_ends', 0)
    prepend_fill = False
    append_fill = False
    max_neg_d = 0.0
    max_pos_d = 0.0
    if ends_mode == 1:
        d_s0, sd_s0 = _signed_distances_to_polyline(shape_pts, coords_list[0], normal_signs[0])
        neg_mask = sd_s0 < 0
        if np.any(neg_mask):
            max_neg_d = float(np.max(d_s0[neg_mask]))
        d_sl, sd_sl = _signed_distances_to_polyline(shape_pts, coords_list[-1], normal_signs[-1])
        pos_mask = sd_sl > 0
        if np.any(pos_mask):
            max_pos_d = float(np.max(d_sl[pos_mask]))
        prepend_fill = max_neg_d > 1e-4 and fill.color != guide_colors[0]
        append_fill = max_pos_d > 1e-4 and fill.color != guide_colors[-1]

    active_colors = list(guide_colors)
    shift = 0
    if prepend_fill:
        active_colors.insert(0, fill.color)
        shift = 1
    if append_fill:
        active_colors.append(fill.color)

    def eval_field_fn(pts):
        m = len(pts)
        d_all = np.empty((K, m), dtype=float)
        sd_all = np.empty((K, m), dtype=float)
        for j in range(K):
            d_all[j], sd_all[j] = _signed_distances_to_polyline(pts, coords_list[j], normal_signs[j])

        stop_indices = np.zeros(m, dtype=int)
        t_vals = np.zeros(m, dtype=float)
        assigned = np.zeros(m, dtype=bool)

        before_mask = sd_all[0] <= 0.0
        if np.any(before_mask):
            if prepend_fill:
                stop_indices[before_mask] = 0
                t_vals[before_mask] = np.clip(1.0 - d_all[0, before_mask] / max(1e-9, max_neg_d), 0.0, 1.0)
            else:
                stop_indices[before_mask] = 0
                t_vals[before_mask] = 0.0
            assigned[before_mask] = True

        after_mask = (~assigned) & (sd_all[K - 1] >= 0.0)
        if np.any(after_mask):
            if append_fill:
                stop_indices[after_mask] = shift + K - 1
                t_vals[after_mask] = np.clip(d_all[K - 1, after_mask] / max(1e-9, max_pos_d), 0.0, 1.0)
            else:
                stop_indices[after_mask] = shift + K - 2
                t_vals[after_mask] = 1.0
            assigned[after_mask] = True

        for k in range(K - 1):
            between_mask = (~assigned) & (sd_all[k] >= 0.0) & (sd_all[k + 1] <= 0.0)
            if np.any(between_mask):
                dk = d_all[k, between_mask]
                dk1 = d_all[k + 1, between_mask]
                stop_indices[between_mask] = shift + k
                t_vals[between_mask] = dk / np.maximum(1e-9, dk + dk1)
                assigned[between_mask] = True

        ambig_idx = np.flatnonzero(~assigned)
        for pt_i in ambig_idx:
            pos_ks = [k for k in range(K - 1) if sd_all[k, pt_i] >= 0.0]
            if pos_ks:
                k = pos_ks[-1]
            else:
                nearest_j = int(np.argmin(d_all[:, pt_i]))
                k = min(nearest_j, K - 2)
            dk = d_all[k, pt_i]
            dk1 = d_all[k + 1, pt_i]
            stop_indices[pt_i] = shift + k
            t_vals[pt_i] = dk / max(1e-9, dk + dk1)

        return stop_indices, t_vals

    return fixed_angle_gradient_fill(fill, shape, active_colors, eval_field_fn, starting_point, ending_point)


def curved_gradient_follow_curves(fill, shape, guides, starting_point, ending_point):
    """
    Follow Curves strategy:
    Stitch rows morph and curve between guide curves and extrapolate across the shape.
    """
    ragged_cfg = RaggedEdgeConfig.from_fill(fill)
    if ragged_cfg.enabled:
        shape = preprocess_shape_for_ragged_edge(shape, ragged_cfg)

    prepared = []
    for geom, color in guides:
        curve = prepare_guide_curve(geom, shape)
        if len(curve.coords) >= 2:
            prepared.append((curve, color))

    if not prepared:
        return _fallback_fill(fill, shape, starting_point, ending_point)

    prepared = _sort_and_reverse_prepared_guides(fill, prepared)

    prep_curves = [p[0] for p in prepared]
    raw_colors = [p[1] for p in prepared]

    lines, stop_color_line_indices = generate_follow_curves_rows(fill, shape, prep_curves)

    if not lines:
        return _fallback_fill(fill, shape, starting_point, ending_point)

    colors = list(raw_colors)

    # Handle end blending if requested
    if getattr(fill, 'curved_gradient_ends', 0) == 1:
        if stop_color_line_indices[0] > 0 and fill.color != colors[0]:
            stop_color_line_indices.insert(0, 0)
            colors.insert(0, fill.color)
        if stop_color_line_indices[-1] < len(lines) - 1 and fill.color != colors[-1]:
            stop_color_line_indices.append(len(lines) - 1)
            colors.append(fill.color)
    elif len(colors) == 1:
        # Single guide curve: blend with fill color
        if fill.color != colors[0]:
            if stop_color_line_indices[0] > 0:
                stop_color_line_indices.insert(0, 0)
                colors.insert(0, fill.color)
            else:
                stop_color_line_indices.append(len(lines) - 1)
                colors.append(fill.color)

    staggered_lines = stagger_lines(fill, lines)
    color_lines, active_colors = get_curved_color_lines(staggered_lines, colors, stop_color_line_indices)
    line_row_indices = {id(ln): idx for idx, ln in enumerate(staggered_lines)}
    return _get_stitch_groups(
        fill,
        shape,
        active_colors,
        color_lines,
        starting_point,
        ending_point,
        line_row_indices=line_row_indices,
    )


def extend_line_to_shape(line: LineString, shape, margin: float = 3.0) -> LineString:
    """Extend the line endpoints outward just enough to cross the shape boundary."""
    coords = list(line.coords)
    if len(coords) < 2:
        return line

    envelope = shape.envelope
    minx, miny, maxx, maxy = envelope.bounds
    diag = ((maxx - minx)**2 + (maxy - miny)**2)**0.5 + 10.0

    new_coords = list(coords)

    # Check start point
    p_start = InkstitchPoint(*coords[0])
    p_next = InkstitchPoint(*coords[1])
    dir_start = (p_start - p_next).unit()

    if Point(p_start).within(shape) or Point(p_start).distance(shape) < margin:
        ray = LineString([p_start, p_start + dir_start * diag])
        inter = ray.intersection(shape.boundary)
        if not inter.is_empty:
            pts = [p for p in getattr(inter, 'geoms', [inter]) if isinstance(p, Point)]
            if pts:
                farthest = max(pts, key=lambda p: Point(p_start).distance(p))
                ext_dist = Point(p_start).distance(farthest) + margin
                new_start = p_start + dir_start * ext_dist
                new_coords.insert(0, (new_start.x, new_start.y))
            else:
                new_start = p_start + dir_start * margin
                new_coords.insert(0, (new_start.x, new_start.y))
        else:
            new_start = p_start + dir_start * margin
            new_coords.insert(0, (new_start.x, new_start.y))

    # Check end point
    p_end = InkstitchPoint(*new_coords[-1])
    p_prev = InkstitchPoint(*new_coords[-2])
    dir_end = (p_end - p_prev).unit()

    if Point(p_end).within(shape) or Point(p_end).distance(shape) < margin:
        ray = LineString([p_end, p_end + dir_end * diag])
        inter = ray.intersection(shape.boundary)
        if not inter.is_empty:
            pts = [p for p in getattr(inter, 'geoms', [inter]) if isinstance(p, Point)]
            if pts:
                farthest = max(pts, key=lambda p: Point(p_end).distance(p))
                ext_dist = Point(p_end).distance(farthest) + margin
                new_end = p_end + dir_end * ext_dist
                new_coords.append((new_end.x, new_end.y))
            else:
                new_end = p_end + dir_end * margin
                new_coords.append((new_end.x, new_end.y))
        else:
            new_end = p_end + dir_end * margin
            new_coords.append((new_end.x, new_end.y))

    return LineString(new_coords)


def prepare_guide_curve(geom: LineString | MultiLineString, shape) -> LineString:
    """Ensure guide curve is a clean LineString extending through the shape."""
    if isinstance(geom, MultiLineString):
        lines = [g for g in geom.geoms if isinstance(g, LineString) and len(g.coords) >= 2]
        if not lines:
            return LineString()
        line = max(lines, key=lambda g: g.length)
    else:
        line = geom

    if len(line.coords) < 2:
        return line

    # If the curve is a closed ring or loop (e.g. circle edge)
    if line.is_ring or line.coords[0] == line.coords[-1]:
        inter = line.intersection(shape)
        if not inter.is_empty:
            if isinstance(inter, LineString):
                line = inter
            elif isinstance(inter, MultiLineString):
                line = max(inter.geoms, key=lambda g: g.length)
            elif hasattr(inter, 'geoms'):
                lines = [g for g in inter.geoms if isinstance(g, LineString)]
                if lines:
                    line = max(lines, key=lambda g: g.length)

    line = extend_line_to_shape(line, shape)
    return line


def resample_curve(line: LineString, num_points: int = 100) -> LineString:
    """Resample a curve to a uniform number of points by arc length."""
    fractions = np.linspace(0.0, 1.0, num_points)
    coords = [line.interpolate(f, normalized=True).coords[0] for f in fractions]
    return LineString(coords)


def align_curve_directions(c1: LineString, c2: LineString) -> LineString:
    """Ensure c2 runs in the same direction as c1."""
    d_direct = Point(c1.coords[0]).distance(Point(c2.coords[0])) + Point(c1.coords[-1]).distance(Point(c2.coords[-1]))
    d_reversed = Point(c1.coords[0]).distance(Point(c2.coords[-1])) + Point(c1.coords[-1]).distance(Point(c2.coords[0]))
    if d_reversed < d_direct:
        return LineString(c2.coords[::-1])
    return c2


def get_curved_gradient_underlay_zones(fill, shape) -> list[tuple[Polygon, Color]]:
    """
    Split the underlay shape into distinct color zones matching the curved gradient guide curves.
    Returns a list of (zone_polygon, color) tuples.
    """
    if shape is None or shape.is_empty:
        return []

    guides = fill.get_curved_gradient_guides()
    if not guides:
        return [(shape, fill.color)]

    prepared = []
    for geom, color in guides:
        curve = prepare_guide_curve(geom, shape)
        if len(curve.coords) >= 2:
            prepared.append((curve, color))

    if not prepared:
        return [(shape, guides[0][1] if guides else fill.color)]

    if len(prepared) >= 3:
        c_first = prepared[0][0].centroid
        c_last = prepared[-1][0].centroid
        v = np.array([c_last.x - c_first.x, c_last.y - c_first.y])
        if np.linalg.norm(v) < 1e-6:
            centroids = np.array([[p[0].centroid.x, p[0].centroid.y] for p in prepared])
            mean_c = np.mean(centroids, axis=0)
            centered = centroids - mean_c
            _, _, vt = np.linalg.svd(centered)
            v = vt[0]
        if np.linalg.norm(v) > 1e-6:
            v = v / np.linalg.norm(v)
            projs = [float(np.dot(np.array([p[0].centroid.x, p[0].centroid.y]), v)) for p in prepared]
            if not all(projs[i] <= projs[i + 1] for i in range(len(projs) - 1)):
                prepared.sort(key=lambda item: float(np.dot(np.array([item[0].centroid.x, item[0].centroid.y]), v)))

    if getattr(fill, 'curved_gradient_reverse', False):
        prepared = list(reversed(prepared))

    if len(prepared) == 1:
        return [(shape, prepared[0][1])]

    minx, miny, maxx, maxy = shape.bounds
    diag = sqrt((maxx - minx) ** 2 + (maxy - miny) ** 2) + 50.0

    mid_lines = []
    for k in range(len(prepared) - 1):
        curve_a = prepared[k][0]
        curve_b = prepared[k + 1][0]
        c1 = resample_curve(curve_a, 60)
        c2 = align_curve_directions(c1, resample_curve(curve_b, 60))
        mid_coords = (np.array(c1.coords) + np.array(c2.coords)) * 0.5

        p_start = mid_coords[0]
        p_next = mid_coords[1]
        v_start = p_start - p_next
        norm_start = np.linalg.norm(v_start)
        if norm_start > 1e-6:
            dir_start = v_start / norm_start
            ext_start = p_start + dir_start * (diag * 2.0)
        else:
            ext_start = p_start

        p_end = mid_coords[-1]
        p_prev = mid_coords[-2]
        v_end = p_end - p_prev
        norm_end = np.linalg.norm(v_end)
        if norm_end > 1e-6:
            dir_end = v_end / norm_end
            ext_end = p_end + dir_end * (diag * 2.0)
        else:
            ext_end = p_end

        full_coords = [ext_start] + list(mid_coords) + [ext_end]
        mid_line = LineString(full_coords)
        if not mid_line.is_simple:
            try:
                simplified = mid_line.simplify(1.0)
                if simplified.is_simple and len(simplified.coords) >= 2:
                    mid_line = simplified
                else:
                    mid_line = LineString([mid_line.coords[0], mid_line.coords[-1]])
            except Exception:
                mid_line = LineString([mid_line.coords[0], mid_line.coords[-1]])
        mid_lines.append(mid_line)

    initial_pieces = list(shape.geoms) if hasattr(shape, 'geoms') else [shape]
    current_pieces = [p for p in initial_pieces if isinstance(p, Polygon) and not p.is_empty]

    for mid_line in mid_lines:
        new_pieces = []
        for piece in current_pieces:
            try:
                res = split(piece, mid_line)
                polys = [g for g in getattr(res, 'geoms', [res]) if isinstance(g, Polygon) and not g.is_empty]
                if polys:
                    new_pieces.extend(polys)
                else:
                    new_pieces.append(piece)
            except Exception:
                new_pieces.append(piece)
        current_pieces = new_pieces

    fragments = [p for p in current_pieces if p.area >= 0.5]
    if not fragments:
        fragments = current_pieces

    zones_by_idx = defaultdict(list)
    for frag in fragments:
        rep_pt = frag.representative_point()
        best_idx = min(range(len(prepared)), key=lambda idx: rep_pt.distance(prepared[idx][0]))
        zones_by_idx[best_idx].append(frag)

    zones = []
    for idx in range(len(prepared)):
        frags = zones_by_idx.get(idx, [])
        if not frags:
            continue
        try:
            zone_geom = unary_union(frags)
        except Exception:
            zone_geom = frags[0]
        zone_color = prepared[idx][1]
        for poly in ensure_multi_polygon(zone_geom, min_size=0.5).geoms:
            if not poly.is_empty:
                zones.append((poly, zone_color))

    if not zones:
        return [(shape, prepared[0][1])]

    return zones


def _extract_best_offset_line(off, buffered_shape):
    """
    Given the result of an offset_curve operation, extract the best LineString.
    Handles MultiLineString by filtering pieces intersecting buffered_shape,
    or merging contiguous pieces via linemerge, before picking the longest valid line.
    """
    if off is None or off.is_empty:
        return None
    if hasattr(off, 'geoms'):
        try:
            merged = linemerge(off)
        except Exception:
            merged = off
        if isinstance(merged, LineString) and len(merged.coords) >= 2:
            return merged
        geoms = [g for g in getattr(merged, 'geoms', [merged]) if isinstance(g, LineString) and len(g.coords) >= 2]
        if not geoms:
            return None
        intersecting = [g for g in geoms if g.intersects(buffered_shape)]
        candidates = intersecting if intersecting else geoms
        return max(candidates, key=lambda g: g.length)
    if isinstance(off, LineString) and len(off.coords) >= 2:
        return off
    return None


def generate_follow_curves_rows(fill, shape, prepared_curves: list[LineString]) -> tuple[list[LineString], list[int]]:
    """
    Generates morphing curves between guide curves and extrapolates to cover the shape.
    Returns (lines, stop_color_line_indices).
    """
    row_spacing = fill.row_spacing
    shape_buf = shape.buffer(5.0)
    buffered_shape = shape_buf

    # Use adequate resolution for morphing to avoid chord-flattening around bends
    max_len = max(c.length for c in prepared_curves)
    num_points = max(200, int(max_len / max(0.2, row_spacing / 2)))

    resampled = [resample_curve(c, num_points) for c in prepared_curves]

    aligned = [resampled[0]]
    for i in range(1, len(resampled)):
        aligned.append(align_curve_directions(aligned[-1], resampled[i]))

    if len(aligned) == 1:
        base_curve = aligned[0]
        max_dim = max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1])
        max_rows = max(10, int(max_dim / row_spacing) * 2)

        # Offset in positive direction
        r = 1
        pos_rows = []
        while r < max_rows:
            check_stop_flag()
            off_line = base_curve.offset_curve(r * row_spacing, quad_segs=16)
            off_line = _extract_best_offset_line(off_line, buffered_shape)
            if off_line is None:
                break
            if off_line.intersects(shape):
                pos_rows.append(off_line)
            else:
                if pos_rows:
                    break
            r += 1

        # Offset in negative direction
        r = 1
        neg_rows = []
        while r < max_rows:
            check_stop_flag()
            off_line = base_curve.offset_curve(-r * row_spacing, quad_segs=16)
            off_line = _extract_best_offset_line(off_line, buffered_shape)
            if off_line is None:
                break
            if off_line.intersects(shape):
                neg_rows.append(off_line)
            else:
                if neg_rows:
                    break
            r += 1

        all_rows = list(reversed(neg_rows)) + [base_curve] + pos_rows
        guide_index = len(neg_rows)
        return all_rows, [guide_index]

    # Multiple guide curves (>= 2):
    mid_rows = [aligned[0]]
    guide_indices = [0]

    for k in range(len(aligned) - 1):
        check_stop_flag()
        c_a = aligned[k]
        c_b = aligned[k + 1]

        coords_a = np.array(c_a.coords)
        coords_b = np.array(c_b.coords)
        v_morph = coords_b - coords_a

        # Unit normals along curve A and curve B
        tangents_a = np.gradient(coords_a, axis=0)
        norms_a = np.linalg.norm(tangents_a, axis=1, keepdims=True)
        unit_normals_a = np.column_stack([-tangents_a[:, 1], tangents_a[:, 0]]) / np.maximum(norms_a, 1e-6)

        tangents_b = np.gradient(coords_b, axis=0)
        norms_b = np.linalg.norm(tangents_b, axis=1, keepdims=True)
        unit_normals_b = np.column_stack([-tangents_b[:, 1], tangents_b[:, 0]]) / np.maximum(norms_b, 1e-6)

        # Perpendicular component of morphing vector relative to curve normals
        perp_a = np.abs(np.sum(v_morph * unit_normals_a, axis=1))
        perp_b = np.abs(np.sum(v_morph * unit_normals_b, axis=1))

        # True geometric distance
        pts_a = [Point(p) for p in coords_a if shape_buf.contains(Point(p))]
        pts_b = [Point(p) for p in coords_b if shape_buf.contains(Point(p))]
        dists_a = [p.distance(c_b) for p in pts_a] if pts_a else [c_a.distance(c_b)]
        dists_b = [p.distance(c_a) for p in pts_b] if pts_b else [c_b.distance(c_a)]
        true_geom_min = min(min(dists_a), min(dists_b))

        mask_a = [shape_buf.contains(Point(p)) for p in coords_a]
        mask_b = [shape_buf.contains(Point(p)) for p in coords_b]

        active_perp = list(perp_a[mask_a]) + list(perp_b[mask_b])
        if not active_perp:
            active_perp = list(perp_a) + list(perp_b)

        min_perp = min(float(np.min(active_perp)), float(true_geom_min))

        # Guarantee that row spacing at the closest point is at least row_spacing
        steps = max(1, round(min_perp / row_spacing))

        for s in range(1, steps + 1):
            u = s / steps
            inter_coords = (1.0 - u) * coords_a + u * coords_b
            mid_rows.append(LineString(inter_coords))

        guide_indices.append(len(mid_rows) - 1)

    max_dim = max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1])
    max_extra = max(20, int(max_dim / row_spacing) * 2)

    # Extrapolate before first curve using parallel offset
    c_first = aligned[0]
    c_next = aligned[1]
    try:
        test_pos = c_first.offset_curve(row_spacing, quad_segs=16)
        test_neg = c_first.offset_curve(-row_spacing, quad_segs=16)
        sign_before = 1 if test_pos.distance(c_next) > test_neg.distance(c_next) else -1
    except Exception:
        sign_before = -1

    before_rows = []
    misses = 0
    for r in range(1, max_extra):
        check_stop_flag()
        try:
            off = c_first.offset_curve(sign_before * r * row_spacing, quad_segs=16)
            off = _extract_best_offset_line(off, buffered_shape)
        except Exception:
            break
        if off is None:
            break
        if off.intersects(shape):
            before_rows.append(off)
            misses = 0
        else:
            misses += 1
            if before_rows or misses >= 5:
                break

    # Extrapolate after last curve using parallel offset
    c_last = aligned[-1]
    c_prev = aligned[-2]
    try:
        test_pos = c_last.offset_curve(row_spacing, quad_segs=16)
        test_neg = c_last.offset_curve(-row_spacing, quad_segs=16)
        sign_after = 1 if test_pos.distance(c_prev) > test_neg.distance(c_prev) else -1
    except Exception:
        sign_after = 1

    after_rows = []
    misses = 0
    for r in range(1, max_extra):
        check_stop_flag()
        try:
            off = c_last.offset_curve(sign_after * r * row_spacing, quad_segs=16)
            off = _extract_best_offset_line(off, buffered_shape)
        except Exception:
            break
        if off is None:
            break
        if off.intersects(shape):
            after_rows.append(off)
            misses = 0
        else:
            misses += 1
            if after_rows or misses >= 5:
                break

    all_rows = list(reversed(before_rows)) + mid_rows + after_rows
    offset_shift = len(before_rows)
    stop_color_line_indices = [idx + offset_shift for idx in guide_indices]

    return all_rows, stop_color_line_indices


def stagger_lines(fill, lines: list[LineString]) -> list[LineString]:
    """Stagger stitches along generated curves."""
    staggered_lines = []
    for i, line in enumerate(lines):
        check_stop_flag()
        if fill.enable_random_stitch_length:
            points = [InkstitchPoint(*x) for x in line.coords]
            staggered_line = LineString(random_running_stitch(
                points,
                [fill.max_stitch_length],
                fill.running_stitch_tolerance,
                fill.random_stitch_length_jitter,
                prng.join_args(fill.random_seed, i)
            ))
        else:
            staggered_line = apply_stitches(line, [fill.max_stitch_length], fill.staggers, fill.row_spacing, i)
        staggered_lines.append(staggered_line)
    return staggered_lines


def get_curved_color_lines(lines, colors, stop_color_line_indices):
    """
    Assigns lines to colors using Ink/Stitch interleaving algorithm.
    Ensures all lines are accounted for and no rows are skipped.
    """
    color_lines = {c: [] for c in colors}
    if not lines or not colors:
        return color_lines, colors

    if len(colors) == 1:
        color_lines[colors[0]] = list(lines)
        return color_lines, colors

    prev_color = colors[0]
    prev = None

    for line_index, color in zip(stop_color_line_indices, colors):
        if prev is None:
            if line_index >= 0:
                color_lines[color].extend(lines[0:line_index + 1])
            prev = line_index
            prev_color = color
            continue

        if prev < 0 and line_index < 0:
            prev = line_index
            prev_color = color
            continue

        prev += 1
        line_index += 1
        total_lines = line_index - prev

        if total_lines <= 0:
            prev = line_index - 1
            prev_color = color
            continue

        if total_lines == 1:
            if 0 <= prev < len(lines):
                color_lines[color].append(lines[prev])
            prev = line_index - 1
            prev_color = color
            continue

        if total_lines == 2:
            if 0 <= prev < len(lines):
                color_lines[prev_color].append(lines[prev])
            if 0 <= prev + 1 < len(lines):
                color_lines[color].append(lines[prev + 1])
            prev = line_index - 1
            prev_color = color
            continue

        sections = floor(sqrt(max(total_lines, 0)))
        if sections <= 0:
            sections = 1

        color1 = []
        color2 = []
        c2_count = 0
        c1_count = 0
        max_count = 1000
        current_line = 0
        line_count_diff = floor((total_lines - sections**2) / 2)

        stop = False
        for i in range(sections):
            if stop:
                break
            c2_count += 1
            c1_count = sections - c2_count
            rest = c1_count % c2_count
            c1_count = ceil(c1_count / c2_count)

            current_line, line_count_diff, color1, color2, max_count, stop = _add_lines(
                current_line,
                total_lines,
                line_count_diff,
                color1,
                color2,
                stop,
                rest,
                c1_count,
                c2_count,
                max_count
            )

        if not color1 or not color2:
            mid = total_lines // 2
            for x in range(mid):
                idx = prev + x
                if 0 <= idx < len(lines):
                    color_lines[prev_color].append(lines[idx])
            for x in range(mid, total_lines):
                idx = prev + x
                if 0 <= idx < len(lines):
                    color_lines[color].append(lines[idx])
            prev = line_index - 1
            prev_color = color
            continue

        second_half = color2[-1] * 2 + 1
        color1 = np.array(color1)
        color2 = np.array(color2)

        c1 = np.append(color1, second_half - color2)
        color2 = np.append(color2, second_half - color1)
        color1 = c1

        color1 += prev
        color2 += prev

        color_lines[prev_color].extend([lines[x] for x in color1 if 0 <= x < len(lines)])
        color_lines[color].extend([lines[x] for x in color2 if 0 <= x < len(lines)])

        prev = int(np.max(color2))
        prev_color = color
        check_stop_flag()

    # add leftover lines to last color
    if prev is not None and prev + 1 < len(lines):
        color_lines[color].extend(lines[prev + 1:])

    color_lines.pop('none', None)
    color_lines = {c: l for c, l in color_lines.items() if l}
    active_colors = list(color_lines.keys())
    return color_lines, active_colors
