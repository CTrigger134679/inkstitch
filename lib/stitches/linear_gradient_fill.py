# Authors: see git history
#
# Copyright (c) 2023 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from collections import defaultdict
from math import ceil, floor, hypot, sqrt

import numpy as np
from inkex import Color, ColorError, DirectedLineSegment, Transform
from networkx import is_empty
from shapely import segmentize
from shapely.affinity import rotate
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import split, unary_union

from lib.utils import prng

from ..stitch_plan import Stitch, StitchGroup
from ..svg import PIXELS_PER_MM, get_node_transform
from ..utils.clamp_path import clamp_path_to_polygon
from ..utils.geometry import Point as InkstitchPoint
from ..utils.geometry import ensure_multi_line_string, ensure_multi_polygon
from ..utils.threading import check_stop_flag
from .circular_fill import path_to_stitches
from .fill import east, intersect_region_with_grating, stitch_row
from .running_stitch import even_running_stitch, random_running_stitch
from .tatami_fill import (build_fill_stitch_graph, build_travel_graph,
                          find_stitch_path, graph_make_valid)
from .utils.ragged_edge import (RaggedEdgeConfig,
                                filter_parallel_rows_for_ragged_edge,
                                perturb_curved_segment,
                                perturb_straight_segment,
                                preprocess_shape_for_ragged_edge,
                                route_ragged_curved_segments,
                                route_ragged_straight_segments)
from .utils.stitches import apply_stitches


_VAN_DER_CORPUT_16 = [
    (int(f"{i:04b}"[::-1], 2) + 0.5) / 16.0 for i in range(16)
]


def _row_interleave_threshold(row_idx: int) -> float:
    """Return a deterministic progressive threshold in (0, 1) for row interleaving."""
    return _VAN_DER_CORPUT_16[row_idx % 16]


def linear_gradient_fill(fill, shape, starting_point, ending_point):
    if fill.gradient is None:
        ragged_cfg = RaggedEdgeConfig.from_fill(fill)
        if ragged_cfg.enabled:
            shape = preprocess_shape_for_ragged_edge(shape, ragged_cfg)
        lines, colors, stop_color_line_indices = _get_lines_and_colors_without_gradient(shape, fill)
    elif getattr(fill, 'curved_gradient_strategy', 0) in (1, 2):
        return _linear_gradient_fixed_angle(fill, shape, starting_point, ending_point)
    else:
        ragged_cfg = RaggedEdgeConfig.from_fill(fill)
        if ragged_cfg.enabled:
            shape = preprocess_shape_for_ragged_edge(shape, ragged_cfg)
        lines, colors, stop_color_line_indices = _get_lines_and_colors(shape, fill)
    color_lines, colors = _get_color_lines(lines, colors, stop_color_line_indices)
    line_row_indices = {id(ln): idx for idx, ln in enumerate(lines)}
    stitch_groups = _get_stitch_groups(
        fill,
        shape,
        colors,
        color_lines,
        starting_point,
        ending_point,
        line_row_indices=line_row_indices,
    )
    return stitch_groups


def _get_lines_and_colors_without_gradient(shape, fill):
    # there is no linear gradient, let's simply space out one single color
    lines, _ = _get_lines(fill, shape, shape.bounds, fill.angle)
    colors = [fill.color, 'none']
    stop_color_line_indices = [0, len(lines)]
    return lines, colors, stop_color_line_indices


def _get_lines_and_colors(shape, fill):
    '''
    Returns lines and color gradient information
    lines:  a list of lines which cover the whole shape in a 90° angle to the gradient line
    colors: a list of color values
    stop_color_line_indices: line indices indicating where color changes are positioned at
    '''
    orig_bbox = shape.bounds

    # get angle, colors, as well as start and stop position of the gradient
    angle, colors, offsets, gradient_start, gradient_end = _get_gradient_info(fill, orig_bbox)

    # get lines
    lines, bottom_line = _get_lines(fill, shape, orig_bbox, angle)

    gradient_start_line_index = round(bottom_line.project(gradient_start) / fill.row_spacing)
    if gradient_start_line_index == 0:
        gradient_start_line_index = -round(LineString([gradient_start, gradient_end]).project(Point(bottom_line.coords[0])) / fill.row_spacing)
    stop_color_line_indices = []
    gradient_line = LineString([gradient_start, gradient_end])
    for offset in offsets:
        stop_color_line_indices.append(round((gradient_line.length * offset) / fill.row_spacing) + gradient_start_line_index)

    return lines, colors, stop_color_line_indices


def _get_gradient_info(fill, bbox):
    grad = fill.gradient
    offsets = grad.stop_offsets
    colors = []
    for i, stop in enumerate(grad.stops):
        try:
            color_str = stop.get_computed_style('stop-color') or stop.get('stop-color') or 'black'
            color = Color(color_str)
        except (ColorError, ValueError, TypeError):
            color = Color('black')
        opacity = stop.get_computed_style('stop-opacity') or stop.get('stop-opacity', '1')
        try:
            if float(opacity) == 0:
                color = 'none'
        except (ValueError, TypeError):
            pass
        colors.append(color)
    gradient_start, gradient_end = gradient_start_end(fill.node, grad, bbox)
    angle = gradient_angle(fill.node, grad, bbox)
    return angle, colors, offsets, Point(list(gradient_start)), Point(list(gradient_end))


def _get_lines(fill, shape, bounding_box, angle):
    '''
    To generate the lines we rotate the bounding box to bring the angle in vertical position.
    From bounds we create a Polygon which we then rotate back, so we receive a rotated bounding box
    which aligns well to the stitch angle. Combining the points of the subdivided top and bottom line
    will finally deliver to our stitch rows
    '''

    # get the rotated bounding box for the shape
    rotated_shape = rotate(shape, -angle, origin=(bounding_box[0], bounding_box[3]), use_radians=True)
    bounds = rotated_shape.bounds

    # Generate a Polygon from the rotated bounding box which we then rotate back into original position
    # extend bounding box for lines just a little to make sure we cover the whole area with lines
    # this avoids rounding errors due to the rotation later on
    rot_bbox = Polygon([
        (bounds[0] - fill.max_stitch_length, bounds[1] - fill.row_spacing),
        (bounds[2] + fill.max_stitch_length, bounds[1] - fill.row_spacing),
        (bounds[2] + fill.max_stitch_length, bounds[3] + fill.row_spacing),
        (bounds[0] - fill.max_stitch_length, bounds[3] + fill.row_spacing)
    ])
    # and rotate it back into original position
    rot_bbox = list(rotate(rot_bbox, angle, origin=(bounding_box[0], bounding_box[3]), use_radians=True).exterior.coords)

    # segmentize top and bottom line to finally be ableto generate the stitch lines
    top_line = LineString([rot_bbox[0], rot_bbox[1]])
    top = segmentize(top_line, max_segment_length=fill.row_spacing)

    bottom_line = LineString([rot_bbox[3], rot_bbox[2]])
    bottom = segmentize(bottom_line, max_segment_length=fill.row_spacing)

    lines = list(zip(top.coords, bottom.coords))

    # stagger stitched lines according to user settings
    staggered_lines = []
    for i, line in enumerate(lines):
        if fill.enable_random_stitch_length:
            points = [InkstitchPoint(*x) for x in line]
            staggered_line = LineString(random_running_stitch(
                points,
                [fill.max_stitch_length], fill.running_stitch_tolerance, fill.random_stitch_length_jitter, prng.join_args(fill.random_seed, i))
            )
        else:
            staggered_line = apply_stitches(LineString(line), [fill.max_stitch_length], fill.staggers, fill.row_spacing, i)
        staggered_lines.append(staggered_line)
    return staggered_lines, bottom_line


def _get_color_lines(lines, colors, stop_color_line_indices):
    '''
    To define which line will be stitched in which color, we will loop through the color sections
    defined by the stop positions of the gradient (stop_color_line_indices).
    Each section will then be subdivided into smaller sections using the square root of the total line number
    of the whole section. Lines left over from this operation will be added step by step to the smaller sub-sections.
    Since we do this symmetrically we may end one line short, which we an add at the end.

    Now we define the line colors of the first half of our color section, we will later mirror this on the second half.
    Therefor we use one additional line of color2 in each sub-section and position them as evenly as possible between the color1 lines.
    Doing this we take care, that the number of consecutive lines of color1 is always decreasing.

    For example let's take a 12 lines sub-section, with 5 lines of color2.
    12 / 5 = 2.4
    12 % 5 = 2
    This results into the following pattern:
    xx|xx|x|x|x| (while x = color1 and | = color2).
    Note that the first two parts have an additional line (as defined by the modulo operation)

    Method returns
    color_lines: A dictionary with lines grouped by color
    colors:      An updated list of color values.
                 Colors which are positioned outside the shape will be removed.
    '''

    # create dictionary with a key for each color
    color_lines = {}
    for color in colors:
        color_lines[color] = []

    prev_color = colors[0]
    prev = None
    for line_index, color in zip(stop_color_line_indices, colors):
        if prev is None:
            if line_index > 0:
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
        sections = floor(sqrt(max(total_lines, 0)))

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
            continue

        # mirror the first half of the color section to receive the full section
        second_half = color2[-1] * 2 + 1

        color1 = np.array(color1)
        color2 = np.array(color2)

        c1 = np.append(color1, second_half - color2)
        color2 = np.append(color2, second_half - color1)
        color1 = c1

        # until now we only cared about the length of the section
        # now we need to move it to the correct position
        color1 += prev
        color2 += prev

        # add lines to their color key in the dictionary
        # as sections can start before or after the actual shape we need to make sure,
        # that we only try to add existing lines
        color_lines[prev_color].extend([lines[x] for x in color1 if 0 < x < len(lines)])
        color_lines[color].extend([lines[x] for x in color2 if 0 < x < len(lines)])

        prev = np.max(color2)
        prev_color = color

        check_stop_flag()

    # add left over lines to last color
    color_lines[color].extend(lines[prev+1:])

    # remove transparent colors (we just want a gap)
    color_lines.pop('none', None)

    # remove empty line lists and update colors
    color_lines = {color: lines for color, lines in color_lines.items() if lines}
    colors = list(color_lines.keys())

    return color_lines, colors


def _add_lines(current_line, total_lines, line_count_diff, color1, color2, stop, rest, c1_count, c2_count, max_count):
    for j in range(c2_count):
        if stop:
            break

        if rest == 0 or j < rest:
            count = c1_count
        else:
            count = c1_count - 1
        if line_count_diff > 0:
            count += 1
            line_count_diff -= 1
        count = min(count, max_count)

        for k in range(count):
            color1.append(current_line)
            current_line += 1
            if total_lines / 2 <= current_line + 1:
                stop = True
                break
        color2.append(current_line)
        current_line += 1
    max_count = count
    return current_line, line_count_diff, color1, color2, max_count, stop


def _get_stitch_groups(fill, shape, colors, color_lines, starting_point, ending_point, line_row_indices=None):
    ragged_cfg = RaggedEdgeConfig.from_fill(fill)
    stitch_groups = []
    for i, color in enumerate(colors):
        lines = color_lines[color]

        if ragged_cfg.enabled:
            ragged_segs = []
            for fallback_idx, line in enumerate(lines):
                row_idx = line_row_indices.get(id(line), fallback_idx) if line_row_indices is not None else fallback_idx
                clipped = ensure_multi_line_string(line.intersection(shape))
                if clipped.is_empty:
                    continue
                for piece in clipped.geoms:
                    if len(piece.coords) >= 2:
                        ragged_segs.append(
                            perturb_curved_segment(piece, row_idx, shape, ragged_cfg, fill.row_spacing)
                        )
            if not ragged_segs:
                continue

            stitches = route_ragged_curved_segments(
                ragged_segs,
                shape,
                fill,
                starting_point=starting_point,
                color_idx=i,
                active_colors=colors,
            )
            if len(stitches) > 1:
                stitches = remove_start_end_travel(fill, stitches, colors, i)
            if not stitches:
                continue
        else:
            multiline = ensure_multi_line_string(MultiLineString(lines).intersection(shape))
            if multiline.is_empty:
                continue

            segments = [list(line.coords) for line in multiline.geoms if len(line.coords) > 1]
            fill_stitch_graph = build_fill_stitch_graph(shape, segments, starting_point, ending_point)

            if is_empty(fill_stitch_graph):
                continue
            graph_make_valid(fill_stitch_graph)

            travel_graph = build_travel_graph(fill_stitch_graph, shape, fill.angle, False)
            path = find_stitch_path(fill_stitch_graph, travel_graph, starting_point, ending_point, False)
            stitches = path_to_stitches(
                shape,
                path,
                travel_graph,
                fill_stitch_graph,
                fill.running_stitch_length,
                fill.running_stitch_tolerance,
                fill.skip_last,
                False  # no underpath
            )

            stitches = remove_start_end_travel(fill, stitches, colors, i)

        stitch_groups.append(StitchGroup(
            color=color,
            tags=("linear_gradient_fill", "fill_top"),
            stitches=stitches,
            force_lock_stitches=fill.force_lock_stitches,
            lock_stitches=fill.lock_stitches,
            trim_after=fill.has_command("trim") or fill.trim_after
        ))

    return stitch_groups


def remove_start_end_travel(fill, stitches, colors, color_section):
    # We can savely remove travel stitches at start since we are changing color all the time
    # but we do care for the first starting point, it is important when they use an underlay of the same color
    remove_before = 0
    if color_section > 0 or not fill.fill_underlay:
        for stitch in range(len(stitches)-1):
            if 'travel' not in stitches[stitch].tags:
                remove_before = stitch
                break
        stitches = stitches[remove_before:]
    remove_after = len(stitches) - 1
    # We also remove travel stitches at the end. It is optional to the user if the last color block travels
    # to the defined ending point
    if color_section < len(colors) - 2 or not fill.stop_at_ending_point:
        for stitch in range(remove_after, 0, -1):
            if 'travel' not in stitches[stitch].tags:
                remove_after = stitch + 1
                break
        stitches = stitches[:remove_after]
    return stitches


def gradient_start_end(node, gradient, bbox=None):
    units = gradient.get('gradientUnits', 'objectBoundingBox')
    try:
        gx1 = float(gradient.x1())
        gy1 = float(gradient.y1())
        gx2 = float(gradient.x2())
        gy2 = float(gradient.y2())
    except (ValueError, TypeError):
        gx1, gy1, gx2, gy2 = 0.0, 0.0, 1.0, 0.0

    grad_trans = gradient.get('gradientTransform')
    if grad_trans:
        gt = Transform(grad_trans)
        gx1, gy1 = gt.apply_to_point((gx1, gy1))
        gx2, gy2 = gt.apply_to_point((gx2, gy2))

    if units == 'objectBoundingBox':
        if bbox is not None:
            minx, miny, maxx, maxy = bbox
            w = maxx - minx
            h = maxy - miny
            gradient_start = (minx + gx1 * w, miny + gy1 * h)
            gradient_end = (minx + gx2 * w, miny + gy2 * h)
        else:
            gradient_start = (gx1, gy1)
            gradient_end = (gx2, gy2)
        return gradient_start, gradient_end

    # userSpaceOnUse: coordinates are in user space, so transform to stitch space
    node_trans = Transform(get_node_transform(node))
    gradient_start = node_trans.apply_to_point((gx1, gy1))
    gradient_end = node_trans.apply_to_point((gx2, gy2))
    return gradient_start, gradient_end


def gradient_angle(node, gradient, bbox=None):
    if gradient is None:
        return
    gradient_start, gradient_end = gradient_start_end(node, gradient, bbox)
    gradient_line = DirectedLineSegment(gradient_start, gradient_end)
    return gradient_line.angle


def _point_xy(pt) -> tuple[float, float]:
    """Extract (x, y) coordinates from a point-like object or tuple."""
    if hasattr(pt, 'x') and hasattr(pt, 'y'):
        return float(pt.x), float(pt.y)
    return float(pt[0]), float(pt[1])


def _merge_micro_runs(runs: list[list], seg_len: float, min_len: float) -> list[tuple[int, float, float]]:
    """Merge sub-threshold runs into longer adjacent neighbors, then coalesce matching colors."""
    while len(runs) > 1:
        tiny_idx = None
        tiny_len = min_len
        for idx, (_, s_a, s_b) in enumerate(runs):
            phys_len = (s_b - s_a) * seg_len
            if phys_len < tiny_len:
                tiny_len = phys_len
                tiny_idx = idx
        if tiny_idx is None:
            break

        if tiny_idx == 0:
            runs[1][1] = runs[0][1]
        elif tiny_idx == len(runs) - 1:
            runs[-2][2] = runs[-1][2]
        else:
            left_len = runs[tiny_idx - 1][2] - runs[tiny_idx - 1][1]
            right_len = runs[tiny_idx + 1][2] - runs[tiny_idx + 1][1]
            if left_len >= right_len:
                runs[tiny_idx - 1][2] = runs[tiny_idx][2]
            else:
                runs[tiny_idx + 1][1] = runs[tiny_idx][1]
        runs.pop(tiny_idx)

    merged: list[list] = []
    for c_i, s_a, s_b in runs:
        if s_b - s_a <= 1e-9:
            continue
        if merged and merged[-1][0] == c_i:
            merged[-1][2] = s_b
        else:
            merged.append([c_i, s_a, s_b])
    return [(int(c_i), float(s_a), float(s_b)) for c_i, s_a, s_b in merged]


def _split_segment_runs(p0: np.ndarray, p1: np.ndarray, seg_len: float, colors, eval_field_fn, tau: float, step: float):
    """Sample a grating segment against eval_field_fn and split into colored sub-segments."""
    dp = p1 - p0
    n_pts = max(2, int(ceil(seg_len / max(0.5, step))) + 1)
    s_vals = np.linspace(0.0, 1.0, n_pts)
    pts = p0 + s_vals[:, None] * dp

    stop_indices, t_vals = eval_field_fn(pts)
    stop_indices = np.asarray(stop_indices, dtype=int)
    t_vals = np.clip(np.asarray(t_vals, dtype=float), 0.0, 1.0)

    if len(colors) == 1:
        c_idx = np.zeros(n_pts, dtype=int)
    else:
        stop_indices = np.clip(stop_indices, 0, len(colors) - 2)
        c_idx = np.where(t_vals < tau, stop_indices, stop_indices + 1)

    runs: list[list] = []
    cur_c = int(c_idx[0])
    s_start = 0.0
    for m in range(1, n_pts):
        next_c = int(c_idx[m])
        if next_c != cur_c:
            if stop_indices[m - 1] == stop_indices[m] and t_vals[m] != t_vals[m - 1]:
                alpha = float(np.clip((tau - t_vals[m - 1]) / (t_vals[m] - t_vals[m - 1]), 0.0, 1.0))
                s_cross = float(s_vals[m - 1] + alpha * (s_vals[m] - s_vals[m - 1]))
            else:
                s_cross = float(0.5 * (s_vals[m - 1] + s_vals[m]))
            runs.append([cur_c, s_start, s_cross])
            cur_c = next_c
            s_start = s_cross
    runs.append([cur_c, s_start, 1.0])

    min_len = 0.25 * PIXELS_PER_MM
    final_runs = _merge_micro_runs(runs, seg_len, min_len)

    out = []
    for c_i, s_a, s_b in final_runs:
        col = colors[c_i]
        if col == 'none':
            continue
        pt_a = (float(p0[0] + s_a * dp[0]), float(p0[1] + s_a * dp[1]))
        pt_b = (float(p0[0] + s_b * dp[0]), float(p0[1] + s_b * dp[1]))
        out.append((col, pt_a, pt_b))
    return out


def _pick_next_segment(remaining, current_pos, current_row: int, last_interval: tuple[float, float], sweep_dir: int, margin: float):
    """Select the next segment index in clean row-sweep order without long cross-shape jumps."""
    cx, cy = current_pos.x, current_pos.y
    last_min, last_max = last_interval

    dir_best_i = None
    dir_best_key = None
    opp_best_i = None
    opp_best_key = None

    for idx, (r, pt_a, pt_b, min_p, max_p) in enumerate(remaining):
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
    global_best_dist = float('inf')
    for idx, (_, pt_a, pt_b, _, _) in enumerate(remaining):
        d_end = min(hypot(pt_a[0] - cx, pt_a[1] - cy), hypot(pt_b[0] - cx, pt_b[1] - cy))
        if d_end < global_best_dist:
            global_best_dist = d_end
            global_best_i = idx
    return global_best_i, sweep_dir


def _add_internal_travel(stitches: list[Stitch], current_pos: Stitch, beg: tuple[float, float], shape, fill) -> None:
    """Append clamped running-stitch travel inside shape from current_pos to beg when needed."""
    dist = hypot(beg[0] - current_pos.x, beg[1] - current_pos.y)
    if dist <= 0.1 * PIXELS_PER_MM:
        return

    direct_line = LineString([(current_pos.x, current_pos.y), beg])
    if dist <= fill.running_stitch_length * 1.25 and direct_line.within(shape.buffer(0.5)):
        return

    clamp_poly = shape
    if hasattr(shape, 'geoms'):
        polys = [g for g in shape.geoms if isinstance(g, Polygon) and not g.is_empty]
        if polys:
            cur_pt = Point(current_pos.x, current_pos.y)
            clamp_poly = min(polys, key=lambda p: p.distance(cur_pt))

    raw_path = [InkstitchPoint(current_pos.x, current_pos.y), InkstitchPoint(*beg)]
    try:
        clamped = clamp_path_to_polygon(raw_path, clamp_poly)
        if isinstance(clamped, LineString):
            travel_pts = [InkstitchPoint(c[0], c[1]) for c in clamped.coords]
        else:
            travel_pts = [
                InkstitchPoint(p.x, p.y) if hasattr(p, 'x') else InkstitchPoint(p[0], p[1])
                for p in clamped
            ]
    except Exception:
        travel_pts = raw_path

    if len(travel_pts) < 2:
        return

    even_pts = even_running_stitch(travel_pts, [fill.running_stitch_length], fill.running_stitch_tolerance)
    if not even_pts:
        even_pts = travel_pts

    for pt in even_pts:
        if hypot(pt.x - current_pos.x, pt.y - current_pos.y) < 1e-4:
            continue
        if hypot(pt.x - beg[0], pt.y - beg[1]) < 1e-4:
            continue
        if stitches and hypot(pt.x - stitches[-1].x, pt.y - stitches[-1].y) < 1e-4:
            continue
        stitches.append(Stitch(pt.x, pt.y, tags=('travel',)))


def _dedupe_consecutive_stitches(stitches: list[Stitch]) -> list[Stitch]:
    """Merge consecutive identical stitches while preserving all tags."""
    deduped: list[Stitch] = []
    for s in stitches:
        if deduped and hypot(s.x - deduped[-1].x, s.y - deduped[-1].y) < 1e-4:
            for tag in s.tags:
                deduped[-1].add_tag(tag)
        else:
            deduped.append(s)
    return deduped


def fixed_angle_gradient_fill(fill, shape, colors, eval_field_fn, starting_point, ending_point):
    """
    Generate parallel straight stitch rows at the resolved fixed stitch angle across shape,
    transitioning smoothly between colors according to eval_field_fn(points_xy).
    """
    if shape is None or shape.is_empty or not colors:
        return []

    stitch_angle = getattr(fill, 'fixed_gradient_stitch_angle', fill.angle)

    ragged_cfg = RaggedEdgeConfig.from_fill(fill)
    shape = preprocess_shape_for_ragged_edge(shape, ragged_cfg)
    if shape is None or shape.is_empty:
        return []

    rows = intersect_region_with_grating(shape, stitch_angle, fill.row_spacing)
    rows = filter_parallel_rows_for_ragged_edge(rows, shape, ragged_cfg)
    if not rows:
        return []

    unique_ordered_colors = []
    seen_colors = set()
    for c in colors:
        if c == 'none':
            continue
        if c not in seen_colors:
            seen_colors.add(c)
            unique_ordered_colors.append(c)

    if not unique_ordered_colors:
        return []

    color_segments = defaultdict(list)
    step = min(fill.row_spacing, 2.0)

    for row_idx, row_segments in enumerate(rows):
        check_stop_flag()
        tau = _row_interleave_threshold(row_idx)
        for seg in row_segments:
            if len(seg) < 2:
                continue
            p0 = np.array(seg[0][:2], dtype=float)
            p1 = np.array(seg[-1][:2], dtype=float)
            seg_len = hypot(p1[0] - p0[0], p1[1] - p0[1])
            if seg_len < 1e-4:
                continue
            for col, pt_a, pt_b in _split_segment_runs(p0, p1, seg_len, colors, eval_field_fn, tau, step):
                if ragged_cfg.enabled:
                    color_segments[col].append(
                        perturb_straight_segment(pt_a, pt_b, row_idx, stitch_angle, shape, ragged_cfg, fill.row_spacing)
                    )
                else:
                    color_segments[col].append((row_idx, pt_a, pt_b))

    active_colors = [c for c in unique_ordered_colors if color_segments.get(c)]
    if not active_colors:
        return []

    if ragged_cfg.enabled:
        stitch_groups = []
        for color_idx, color in enumerate(active_colors):
            check_stop_flag()
            stitches = route_ragged_straight_segments(
                color_segments[color],
                shape,
                fill,
                starting_point=starting_point,
                color_idx=color_idx,
                active_colors=active_colors,
                angle=stitch_angle,
            )
            if len(stitches) > 1:
                stitches = remove_start_end_travel(fill, stitches, active_colors, color_idx)
            if not stitches:
                continue

            stitch_groups.append(StitchGroup(
                color=color,
                tags=("linear_gradient_fill", "fill_top"),
                stitches=stitches,
                force_lock_stitches=fill.force_lock_stitches,
                lock_stitches=fill.lock_stitches,
                trim_after=fill.has_command("trim") or fill.trim_after,
            ))
        return stitch_groups

    east_vec = east(stitch_angle)
    ex, ey = east_vec.x, east_vec.y
    margin = fill.max_stitch_length * 2.0

    stitch_groups = []
    for color_idx, color in enumerate(active_colors):
        check_stop_flag()
        segs = color_segments[color]
        remaining = []
        for row_idx, pt_a, pt_b in segs:
            pa = pt_a[0] * ex + pt_a[1] * ey
            pb = pt_b[0] * ex + pt_b[1] * ey
            remaining.append((row_idx, pt_a, pt_b, min(pa, pb), max(pa, pb)))

        if starting_point is not None and color_idx == 0:
            sx, sy = _point_xy(starting_point)
            start_i = min(
                range(len(remaining)),
                key=lambda idx: min(
                    hypot(remaining[idx][1][0] - sx, remaining[idx][1][1] - sy),
                    hypot(remaining[idx][2][0] - sx, remaining[idx][2][1] - sy),
                ),
            )
            r, pt_a, pt_b, min_p, max_p = remaining.pop(start_i)
            da = hypot(pt_a[0] - sx, pt_a[1] - sy)
            db = hypot(pt_b[0] - sx, pt_b[1] - sy)
            beg, end = (pt_a, pt_b) if da <= db else (pt_b, pt_a)
        else:
            start_i = min(range(len(remaining)), key=lambda idx: (remaining[idx][0], remaining[idx][3]))
            r, pt_a, pt_b, min_p, max_p = remaining.pop(start_i)
            pa = pt_a[0] * ex + pt_a[1] * ey
            pb = pt_b[0] * ex + pt_b[1] * ey
            beg, end = (pt_a, pt_b) if pa <= pb else (pt_b, pt_a)

        stitches: list[Stitch] = []
        sweep_dir = 1
        current_row = r
        last_interval = (min_p, max_p)

        while True:
            if stitches:
                _add_internal_travel(stitches, stitches[-1], beg, shape, fill)

            stitch_row(
                stitches,
                InkstitchPoint(*beg),
                InkstitchPoint(*end),
                stitch_angle,
                fill.row_spacing,
                fill.max_stitch_length,
                fill.staggers,
                fill.skip_last,
                fill.enable_random_stitch_length,
                fill.random_stitch_length_jitter,
                prng.join_args(fill.random_seed, current_row),
            )

            if not remaining:
                break

            current_pos = stitches[-1]
            next_i, sweep_dir = _pick_next_segment(remaining, current_pos, current_row, last_interval, sweep_dir, margin)
            r, pt_a, pt_b, min_p, max_p = remaining.pop(next_i)
            da = hypot(pt_a[0] - current_pos.x, pt_a[1] - current_pos.y)
            db = hypot(pt_b[0] - current_pos.x, pt_b[1] - current_pos.y)
            beg, end = (pt_a, pt_b) if da <= db else (pt_b, pt_a)
            current_row = r
            last_interval = (min_p, max_p)

        stitches = _dedupe_consecutive_stitches(stitches)
        if len(stitches) > 1:
            stitches = remove_start_end_travel(fill, stitches, active_colors, color_idx)
        if not stitches:
            continue

        stitch_groups.append(StitchGroup(
            color=color,
            tags=("linear_gradient_fill", "fill_top"),
            stitches=stitches,
            force_lock_stitches=fill.force_lock_stitches,
            lock_stitches=fill.lock_stitches,
            trim_after=fill.has_command("trim") or fill.trim_after,
        ))

    return stitch_groups


def _linear_gradient_fixed_angle(fill, shape, starting_point, ending_point):
    """Render an SVG linear gradient using fixed-angle stitch rows at fill.angle."""
    _, colors, offsets, gradient_start, gradient_end = _get_gradient_info(fill, shape.bounds)
    if not colors:
        return []

    if len(colors) == 1 or len(offsets) == 1:
        def eval_single(pts):
            n = len(pts)
            return np.zeros(n, dtype=int), np.zeros(n, dtype=float)

        return fixed_angle_gradient_fill(fill, shape, [colors[0]], eval_single, starting_point, ending_point)

    stops = sorted(zip(offsets, colors), key=lambda item: item[0])
    sorted_offsets = np.array([s[0] for s in stops], dtype=float)
    sorted_colors = [s[1] for s in stops]

    dx = gradient_end.x - gradient_start.x
    dy = gradient_end.y - gradient_start.y
    g_len_sq = dx * dx + dy * dy

    if g_len_sq < 1e-12:
        def eval_degenerate(pts):
            n = len(pts)
            return np.zeros(n, dtype=int), np.zeros(n, dtype=float)

        return fixed_angle_gradient_fill(fill, shape, [sorted_colors[0]], eval_degenerate, starting_point, ending_point)

    ox = gradient_start.x
    oy = gradient_start.y
    n_stops = len(sorted_offsets)

    def eval_field_fn(pts):
        u = ((pts[:, 0] - ox) * dx + (pts[:, 1] - oy) * dy) / g_len_sq
        u_clipped = np.clip(u, sorted_offsets[0], sorted_offsets[-1])
        k = np.searchsorted(sorted_offsets, u_clipped, side='right') - 1
        k = np.clip(k, 0, n_stops - 2)
        o_lo = sorted_offsets[k]
        o_hi = sorted_offsets[k + 1]
        span = o_hi - o_lo
        t = np.where(
            span > 1e-9,
            (u_clipped - o_lo) / np.maximum(span, 1e-9),
            np.where(u >= o_hi, 1.0, 0.0),
        )
        t = np.clip(t, 0.0, 1.0)
        return k, t

    return fixed_angle_gradient_fill(fill, shape, sorted_colors, eval_field_fn, starting_point, ending_point)


def get_linear_gradient_underlay_zones(fill, shape) -> list[tuple[Polygon, Color]]:
    """
    Split the underlay shape into distinct color zones matching the SVG linear gradient stops.
    Returns a list of (zone_polygon, color) tuples.
    """
    if shape is None or shape.is_empty:
        return []

    if fill.gradient is None:
        return [(shape, fill.color)]

    _, colors, offsets, gradient_start, gradient_end = _get_gradient_info(fill, shape.bounds)
    valid_stops = [(float(off), col) for off, col in zip(offsets, colors) if col != 'none']
    if not valid_stops:
        return [(shape, fill.color)]
    if len(valid_stops) == 1:
        return [(shape, valid_stops[0][1])]

    valid_stops.sort(key=lambda item: item[0])

    dx = gradient_end.x - gradient_start.x
    dy = gradient_end.y - gradient_start.y
    g_len = hypot(dx, dy)
    if g_len < 1e-6:
        return [(shape, valid_stops[0][1])]

    px, py = -dy / g_len, dx / g_len
    minx, miny, maxx, maxy = shape.bounds
    diag = hypot(maxx - minx, maxy - miny) + 50.0

    split_lines = []
    for k in range(len(valid_stops) - 1):
        mid_off = 0.5 * (valid_stops[k][0] + valid_stops[k + 1][0])
        mx = gradient_start.x + dx * mid_off
        my = gradient_start.y + dy * mid_off
        split_lines.append(LineString([
            (mx - px * diag * 2.0, my - py * diag * 2.0),
            (mx + px * diag * 2.0, my + py * diag * 2.0),
        ]))

    initial_pieces = list(shape.geoms) if hasattr(shape, 'geoms') else [shape]
    current_pieces = [p for p in initial_pieces if isinstance(p, Polygon) and not p.is_empty]

    for split_line in split_lines:
        new_pieces = []
        for piece in current_pieces:
            try:
                res = split(piece, split_line)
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

    g_len_sq = g_len * g_len
    zones_by_idx = defaultdict(list)
    for frag in fragments:
        rep_pt = frag.representative_point()
        u = ((rep_pt.x - gradient_start.x) * dx + (rep_pt.y - gradient_start.y) * dy) / g_len_sq
        best_idx = min(range(len(valid_stops)), key=lambda idx: abs(u - valid_stops[idx][0]))
        zones_by_idx[best_idx].append(frag)

    zones = []
    for idx in range(len(valid_stops)):
        frags = zones_by_idx.get(idx, [])
        if not frags:
            continue
        try:
            zone_geom = unary_union(frags)
        except Exception:
            zone_geom = frags[0]
        zone_color = valid_stops[idx][1]
        for poly in ensure_multi_polygon(zone_geom, min_size=0.5).geoms:
            if not poly.is_empty:
                zones.append((poly, zone_color))

    if not zones:
        return [(shape, valid_stops[0][1])]

    return zones
