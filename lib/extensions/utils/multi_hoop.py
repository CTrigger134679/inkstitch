"""Multi-Hooping geometry and layout utilities.

Handles hoop dimension presets, multi-hoop 1D and 2D grid layout calculations,
organic wavy/jigsaw cut line generation, polygon splitting with pull-compensation
overlap, stroke splitting, registration crosshairs, and curved gradient preservation.
"""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import math
from typing import Dict, List, Optional, Tuple, Union

import inkex
from inkex import bezier
import shapely.geometry as sg
import shapely.ops as so
from shapely import make_valid, unary_union
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPolygon, Point, Polygon, box

from ...utils.geometry import ensure_multi_polygon


HOOP_PRESETS: Dict[str, Dict[str, Union[str, float]]] = {
    "brother_100x100": {
        "name": "Brother 4x4 (100 x 100 mm / ~3.9 x 3.9 in)",
        "width": 100.0,
        "height": 100.0,
    },
    "brother_75x100": {
        "name": "Brother 3x4 in (75 x 100 mm)",
        "width": 75.0,
        "height": 100.0,
    },
    "brother_130x180": {
        "name": "Brother / Baby Lock 5x7 (130 x 180 mm)",
        "width": 130.0,
        "height": 180.0,
    },
    "hoop_150x150": {
        "name": "Square 150 x 150 mm (6 x 6 in)",
        "width": 150.0,
        "height": 150.0,
    },
    "hoop_160x260": {
        "name": "Large 160 x 260 mm (6 x 10 in)",
        "width": 160.0,
        "height": 260.0,
    },
    "hoop_200x200": {
        "name": "Large Square 200 x 200 mm (8 x 8 in)",
        "width": 200.0,
        "height": 200.0,
    },
    "hoop_200x300": {
        "name": "Extra Large 200 x 300 mm (8 x 12 in)",
        "width": 200.0,
        "height": 300.0,
    },
    "custom": {
        "name": "Custom Size",
        "width": 100.0,
        "height": 100.0,
    },
}


def get_hoop_dimensions(
    preset: str = "brother_100x100",
    custom_width: float = 100.0,
    custom_height: float = 100.0,
    units: str = "mm",
) -> Tuple[float, float]:
    """Return (width_mm, height_mm) for the given preset or custom dimensions."""
    if preset in HOOP_PRESETS and preset != "custom":
        w = float(HOOP_PRESETS[preset]["width"])
        h = float(HOOP_PRESETS[preset]["height"])
        return w, h

    scale = 25.4 if units.lower() in ("in", "inch", "inches") else 1.0
    w = max(10.0, float(custom_width) * scale)
    h = max(10.0, float(custom_height) * scale)
    return w, h


def _compute_axis_intervals(
    min_v: float,
    max_v: float,
    hoop_size: float,
    count: int,
    eff_overlap: float,
) -> List[Tuple[float, float]]:
    """Compute 1D intervals [(v0, v1), ...] for `count` hoops covering [min_v, max_v]."""
    span = max_v - min_v
    if count <= 1:
        center = (min_v + max_v) / 2.0
        return [(center - hoop_size / 2.0, center + hoop_size / 2.0)]

    if span > hoop_size:
        # Check spare room across count hoops with eff_overlap
        max_total_span = count * hoop_size - (count - 1) * eff_overlap
        if max_total_span > span:
            spare = max_total_span - span
            outer_margin = min(spare * 0.4, eff_overlap * 0.8)
            padded_min = min_v - outer_margin
            padded_max = max_v + outer_margin
            padded_span = padded_max - padded_min
            actual_step = (padded_span - hoop_size) / (count - 1)
            return [(padded_min + i * actual_step, padded_min + i * actual_step + hoop_size) for i in range(count)]
        actual_step = (span - hoop_size) / (count - 1)
        return [(min_v + i * actual_step, min_v + i * actual_step + hoop_size) for i in range(count)]

    # Forced multi-hoop split when span <= hoop_size: center ordered hoops across [min_v, max_v]
    actual_step = max(min(eff_overlap, hoop_size * 0.4), hoop_size * 0.5)
    total_span = (count - 1) * actual_step + hoop_size
    start_v = (min_v + max_v - total_span) / 2.0
    return [(start_v + i * actual_step, start_v + i * actual_step + hoop_size) for i in range(count)]


def calculate_hoop_layout(
    bounds: Tuple[float, float, float, float],
    hoop_w: float,
    hoop_h: float,
    direction: str = "auto",
    overlap_margin: float = 15.0,
) -> Dict:
    """
    Calculate multi-hoop placement (1D horizontal, 1D vertical, or 2D cols x rows grid)
    covering the design bounding box.

    Args:
        bounds: (minx, miny, maxx, maxy) of design
        hoop_w: hoop workable width (in same units as bounds)
        hoop_h: hoop workable height (in same units as bounds)
        direction: 'auto', 'grid', 'horizontal' (side-by-side), or 'vertical' (stacked)
        overlap_margin: minimum overlap margin between hoops (in same units as bounds)

    Returns:
        dict containing:
            'direction': 'horizontal', 'vertical', or 'grid'
            'cols': number of hoop columns along X
            'rows': number of hoop rows along Y
            'hoops': list of dicts with 'index', 'row', 'col', 'bounds', 'center', 'label'
            'seams': list of dicts with 'index', 'orientation', 'axis_index', 'bounds', 'hoop_a', 'hoop_b'
            'pair_overlaps': list of dicts for every adjacent hoop pair sharing a seam
    """
    minx, miny, maxx, maxy = bounds
    w = maxx - minx
    h = maxy - miny

    eff_overlap_x = min(overlap_margin, hoop_w * 0.45)
    eff_overlap_y = min(overlap_margin, hoop_h * 0.45)
    step_x = max(5.0, hoop_w - eff_overlap_x)
    step_y = max(5.0, hoop_h - eff_overlap_y)

    req_cols = 1 if w <= hoop_w else (1 + int(math.ceil((w - hoop_w) / step_x)))
    req_rows = 1 if h <= hoop_h else (1 + int(math.ceil((h - hoop_h) / step_y)))

    if direction == "grid":
        cols = max(2, req_cols)
        rows = max(2, req_rows)
    elif direction == "horizontal":
        cols = max(2, req_cols)
        rows = 1
    elif direction == "vertical":
        cols = 1
        rows = max(2, req_rows)
    else:
        # 'auto': use exact 1D or 2D grid needed to fit the design
        if req_cols > 1 or req_rows > 1:
            cols = req_cols
            rows = req_rows
        else:
            # Design fits in 1 hoop, split into 2 along dominant relative dimension
            ratio_x = w / max(1.0, hoop_w)
            ratio_y = h / max(1.0, hoop_h)
            if ratio_x >= ratio_y:
                cols, rows = 2, 1
            else:
                cols, rows = 1, 2

    if cols > 1 and rows > 1:
        chosen_dir = "grid"
    elif cols > 1:
        chosen_dir = "horizontal"
    else:
        chosen_dir = "vertical"

    col_intervals = _compute_axis_intervals(minx, maxx, hoop_w, cols, eff_overlap_x)
    row_intervals = _compute_axis_intervals(miny, maxy, hoop_h, rows, eff_overlap_y)

    hoops = []
    for r in range(rows):
        hy0, hy1 = row_intervals[r]
        for c in range(cols):
            hx0, hx1 = col_intervals[c]
            idx = r * cols + c + 1
            hoops.append({
                "index": idx,
                "row": r,
                "col": c,
                "bounds": (hx0, hy0, hx1, hy1),
                "center": ((hx0 + hx1) / 2.0, (hy0 + hy1) / 2.0),
                "label": f"Hoop {idx}",
            })

    seams = []
    # Vertical cut lines separating column c from column c + 1
    for c in range(cols - 1):
        seam_x0 = col_intervals[c + 1][0]
        seam_x1 = col_intervals[c][1]
        if seam_x1 <= seam_x0:
            mid_x = (seam_x0 + seam_x1) / 2.0
            seam_x0 = mid_x - eff_overlap_x / 2.0
            seam_x1 = mid_x + eff_overlap_x / 2.0

        seams.append({
            "index": len(seams) + 1,
            "orientation": "vertical",
            "axis_index": c,
            "hoop_a": c + 1,
            "hoop_b": c + 2,
            "bounds": (seam_x0, miny, seam_x1, maxy),
        })

    # Horizontal cut lines separating row r from row r + 1
    for r in range(rows - 1):
        seam_y0 = row_intervals[r + 1][0]
        seam_y1 = row_intervals[r][1]
        if seam_y1 <= seam_y0:
            mid_y = (seam_y0 + seam_y1) / 2.0
            seam_y0 = mid_y - eff_overlap_y / 2.0
            seam_y1 = mid_y + eff_overlap_y / 2.0

        seams.append({
            "index": len(seams) + 1,
            "orientation": "horizontal",
            "axis_index": r,
            "hoop_a": r * cols + 1,
            "hoop_b": (r + 1) * cols + 1,
            "bounds": (minx, seam_y0, maxx, seam_y1),
        })

    # Pairwise overlaps between every pair of adjacent hoops in the grid
    pair_overlaps = compute_grid_pair_overlaps(hoops, cols, rows, design_bounds=bounds)

    return {
        "direction": chosen_dir,
        "cols": cols,
        "rows": rows,
        "hoops": hoops,
        "seams": seams,
        "pair_overlaps": pair_overlaps,
    }


def compute_grid_pair_overlaps(
    hoops: List[Dict],
    cols: int,
    rows: int,
    design_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> List[Dict]:
    """Compute the shared overlap rectangle for every horizontally or vertically adjacent hoop pair."""
    grid: Dict[Tuple[int, int], Dict] = {}
    for idx, h in enumerate(hoops):
        r = h.get("row", idx // max(1, cols))
        c = h.get("col", idx % max(1, cols))
        grid[(r, c)] = h

    pair_overlaps: List[Dict] = []

    # Horizontal neighbors: (r, c) and (r, c + 1) share a vertical overlap strip
    for r in range(rows):
        for c in range(cols - 1):
            ha = grid.get((r, c))
            hb = grid.get((r, c + 1))
            if not ha or not hb:
                continue
            ba = ha["bounds"]
            bb = hb["bounds"]
            ox0 = max(ba[0], bb[0])
            ox1 = min(ba[2], bb[2])
            oy0 = max(ba[1], bb[1])
            oy1 = min(ba[3], bb[3])
            if ox1 <= ox0:
                mid = (ba[2] + bb[0]) / 2.0
                ox0, ox1 = mid - 1.0, mid + 1.0
            pair_overlaps.append({
                "hoop_a": ha["index"],
                "hoop_b": hb["index"],
                "row_a": r,
                "col_a": c,
                "row_b": r,
                "col_b": c + 1,
                "orientation": "vertical",
                "bounds": (ox0, oy0, ox1, oy1),
                "design_bounds": design_bounds,
            })

    # Vertical neighbors: (r, c) and (r + 1, c) share a horizontal overlap strip
    for r in range(rows - 1):
        for c in range(cols):
            ha = grid.get((r, c))
            hb = grid.get((r + 1, c))
            if not ha or not hb:
                continue
            ba = ha["bounds"]
            bb = hb["bounds"]
            ox0 = max(ba[0], bb[0])
            ox1 = min(ba[2], bb[2])
            oy0 = max(ba[1], bb[1])
            oy1 = min(ba[3], bb[3])
            if oy1 <= oy0:
                mid = (ba[3] + bb[1]) / 2.0
                oy0, oy1 = mid - 1.0, mid + 1.0
            pair_overlaps.append({
                "hoop_a": ha["index"],
                "hoop_b": hb["index"],
                "row_a": r,
                "col_a": c,
                "row_b": r + 1,
                "col_b": c,
                "orientation": "horizontal",
                "bounds": (ox0, oy0, ox1, oy1),
                "design_bounds": design_bounds,
            })

    return pair_overlaps


def generate_wavy_cut_line(
    seam_bounds: Tuple[float, float, float, float],
    orientation: str = "vertical",
    style: str = "wavy",
    amplitude: float = 6.0,
    wavelength: float = 25.0,
    margin: float = 12.0,
) -> Tuple[LineString, str]:
    """
    Generate an organic wavy, jigsaw, or straight cut line across the seam overlap zone.

    Args:
        seam_bounds: (x0, y0, x1, y1) of the overlap zone
        orientation: 'vertical' (seam runs in Y direction) or 'horizontal' (runs in X)
        style: 'wavy', 'jigsaw', or 'straight'
        amplitude: wave peak deviation
        wavelength: wave cycle length
        margin: extension beyond seam bounds (ensures shapes are sliced completely)

    Returns:
        (LineString, svg_path_d_string)
    """
    x0, y0, x1, y1 = seam_bounds

    if orientation == "vertical":
        seam_width = abs(x1 - x0)
        if seam_width > 0:
            amplitude = min(amplitude, seam_width * 0.42)

        x_center = (x0 + x1) / 2.0
        y_start = min(y0, y1) - margin
        y_end = max(y0, y1) + margin
        length = y_end - y_start

        if style == "straight":
            d = f"M {x_center:.2f} {y_start:.2f} L {x_center:.2f} {y_end:.2f}"
            line = LineString([(x_center, y_start), (x_center, y_end)])
            return line, d

        if style == "jigsaw":
            # Interlocking puzzle tabs
            num_periods = max(1, int(round(length / max(10.0, wavelength))))
            period_len = length / num_periods
            d_parts = [f"M {x_center:.2f} {y_start:.2f}"]

            for i in range(num_periods):
                p_start = y_start + i * period_len
                sign = 1.0 if (i % 2 == 0) else -1.0
                tab_peak = x_center + amplitude * sign

                # Flat segment (25%)
                y_a = p_start + period_len * 0.25
                d_parts.append(f"L {x_center:.2f} {y_a:.2f}")

                # Tab bulge out and back (50%)
                y_mid = p_start + period_len * 0.5
                y_b = p_start + period_len * 0.75
                cp1x = x_center + amplitude * 0.3 * sign
                cp1y = y_a + period_len * 0.05
                cp2x = tab_peak
                cp2y = y_mid - period_len * 0.1
                d_parts.append(f"C {cp1x:.2f} {cp1y:.2f} {cp2x:.2f} {cp2y:.2f} {tab_peak:.2f} {y_mid:.2f}")

                cp3x = tab_peak
                cp3y = y_mid + period_len * 0.1
                cp4x = x_center + amplitude * 0.3 * sign
                cp4y = y_b - period_len * 0.05
                d_parts.append(f"C {cp3x:.2f} {cp3y:.2f} {cp4x:.2f} {cp4y:.2f} {x_center:.2f} {y_b:.2f}")

                # Flat segment to end of period (25%)
                y_next = p_start + period_len
                d_parts.append(f"L {x_center:.2f} {y_next:.2f}")

            d = " ".join(d_parts)
            line = path_d_to_linestring(d)
            return line, d

        # Wavy sine wave with smooth cubic beziers
        half_wave = max(5.0, wavelength / 2.0)
        num_half = max(2, int(round(length / half_wave)))
        half_len = length / num_half

        d_parts = [f"M {x_center:.2f} {y_start:.2f}"]
        for i in range(num_half):
            wy0 = y_start + i * half_len
            wy1 = wy0 + half_len
            wymid = (wy0 + wy1) / 2.0
            h_q = half_len / 4.0

            sign = 1.0 if (i % 2 == 0) else -1.0
            x_peak = x_center + amplitude * sign

            # Segment 1: wy0 to wymid (peak)
            cp1x = x_center
            cp1y = wy0 + h_q
            cp2x = x_peak
            cp2y = wymid - h_q
            d_parts.append(f"C {cp1x:.2f} {cp1y:.2f} {cp2x:.2f} {cp2y:.2f} {x_peak:.2f} {wymid:.2f}")

            # Segment 2: wymid to wy1 (zero crossing)
            cp3x = x_peak
            cp3y = wymid + h_q
            cp4x = x_center
            cp4y = wy1 - h_q
            d_parts.append(f"C {cp3x:.2f} {cp3y:.2f} {cp4x:.2f} {cp4y:.2f} {x_center:.2f} {wy1:.2f}")

        d = " ".join(d_parts)
        line = path_d_to_linestring(d)
        return line, d

    else:
        # Horizontal seam (runs in X direction)
        seam_height = abs(y1 - y0)
        if seam_height > 0:
            amplitude = min(amplitude, seam_height * 0.42)

        y_center = (y0 + y1) / 2.0
        x_start = min(x0, x1) - margin
        x_end = max(x0, x1) + margin
        length = x_end - x_start

        if style == "straight":
            d = f"M {x_start:.2f} {y_center:.2f} L {x_end:.2f} {y_center:.2f}"
            line = LineString([(x_start, y_center), (x_end, y_center)])
            return line, d

        if style == "jigsaw":
            num_periods = max(1, int(round(length / max(10.0, wavelength))))
            period_len = length / num_periods
            d_parts = [f"M {x_start:.2f} {y_center:.2f}"]

            for i in range(num_periods):
                p_start = x_start + i * period_len
                sign = 1.0 if (i % 2 == 0) else -1.0
                tab_peak = y_center + amplitude * sign

                x_a = p_start + period_len * 0.25
                d_parts.append(f"L {x_a:.2f} {y_center:.2f}")

                x_mid = p_start + period_len * 0.5
                x_b = p_start + period_len * 0.75
                cp1y = y_center + amplitude * 0.3 * sign
                cp1x = x_a + period_len * 0.05
                cp2y = tab_peak
                cp2x = x_mid - period_len * 0.1
                d_parts.append(f"C {cp1x:.2f} {cp1y:.2f} {cp2x:.2f} {cp2y:.2f} {x_mid:.2f} {tab_peak:.2f}")

                cp3y = tab_peak
                cp3x = x_mid + period_len * 0.1
                cp4y = y_center + amplitude * 0.3 * sign
                cp4x = x_b - period_len * 0.05
                d_parts.append(f"C {cp3x:.2f} {cp3y:.2f} {cp4x:.2f} {cp4y:.2f} {x_b:.2f} {y_center:.2f}")

                x_next = p_start + period_len
                d_parts.append(f"L {x_next:.2f} {y_center:.2f}")

            d = " ".join(d_parts)
            line = path_d_to_linestring(d)
            return line, d

        # Wavy horizontal
        half_wave = max(5.0, wavelength / 2.0)
        num_half = max(2, int(round(length / half_wave)))
        half_len = length / num_half

        d_parts = [f"M {x_start:.2f} {y_center:.2f}"]
        for i in range(num_half):
            wx0 = x_start + i * half_len
            wx1 = wx0 + half_len
            wxmid = (wx0 + wx1) / 2.0
            w_q = half_len / 4.0

            sign = 1.0 if (i % 2 == 0) else -1.0
            y_peak = y_center + amplitude * sign

            cp1y = y_center
            cp1x = wx0 + w_q
            cp2y = y_peak
            cp2x = wxmid - w_q
            d_parts.append(f"C {cp1x:.2f} {cp1y:.2f} {cp2x:.2f} {cp2y:.2f} {wxmid:.2f} {y_peak:.2f}")

            cp3y = y_peak
            cp3x = wxmid + w_q
            cp4y = y_center
            cp4x = wx1 - w_q
            d_parts.append(f"C {cp3x:.2f} {cp3y:.2f} {cp4x:.2f} {cp4y:.2f} {wx1:.2f} {y_center:.2f}")

        d = " ".join(d_parts)
        line = path_d_to_linestring(d)
        return line, d


def path_d_to_linestring(d_str: str, tolerance: float = 0.5) -> LineString:
    """Convert an SVG path string into a smooth shapely LineString."""
    p = inkex.Path(d_str)
    sp = p.to_superpath()
    bezier.cspsubdiv(sp, tolerance)
    pts = []
    for sub in sp:
        for pt in sub:
            coords = (float(pt[1][0]), float(pt[1][1]))
            if not pts or math.hypot(coords[0] - pts[-1][0], coords[1] - pts[-1][1]) > 0.01:
                pts.append(coords)
    if len(pts) < 2:
        pts.append((pts[0][0] + 0.1, pts[0][1] + 0.1))
    return LineString(pts)


def extend_cut_line(line: LineString, margin: float = 20.0) -> LineString:
    """Extend the endpoints of a cut line outward along tangent vectors."""
    coords = list(line.coords)
    if len(coords) < 2:
        return line

    # Extend start
    p0, p1 = coords[0], coords[1]
    dx0 = p0[0] - p1[0]
    dy0 = p0[1] - p1[1]
    dist0 = math.hypot(dx0, dy0) or 1.0
    ext_start = (p0[0] + dx0 / dist0 * margin, p0[1] + dy0 / dist0 * margin)

    # Extend end
    pn, pn1 = coords[-1], coords[-2]
    dxn = pn[0] - pn1[0]
    dyn = pn[1] - pn1[1]
    distn = math.hypot(dxn, dyn) or 1.0
    ext_end = (pn[0] + dxn / distn * margin, pn[1] + dyn / distn * margin)

    return LineString([ext_start] + coords[1:-1] + [ext_end])


def _extract_multi_polygon(geom) -> Optional[MultiPolygon]:
    """Extract valid non-empty Polygon geometries from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return None
    geom = make_valid(geom)
    if geom.is_empty:
        return None

    polys: List[Polygon] = []

    def _collect(g):
        if g.is_empty:
            return
        if isinstance(g, Polygon):
            if g.area > 1e-4:
                polys.append(g)
        elif isinstance(g, (MultiPolygon, GeometryCollection)):
            for sub in g.geoms:
                _collect(sub)

    _collect(geom)
    if not polys:
        return None
    merged = unary_union(polys)
    if merged.is_empty:
        return None
    if isinstance(merged, Polygon):
        return MultiPolygon([merged]) if merged.area > 1e-4 else None
    if isinstance(merged, MultiPolygon):
        kept = [p for p in merged.geoms if p.area > 1e-4]
        return MultiPolygon(kept) if kept else None
    return ensure_multi_polygon(merged)


def _build_cut_half_planes(
    cut_line: LineString,
    target_bounds: Tuple[float, float, float, float],
    hoop_a_bounds: Tuple[float, float, float, float],
    hoop_b_bounds: Tuple[float, float, float, float],
) -> Tuple[LineString, Optional[Polygon], Optional[Polygon], Tuple[float, float]]:
    """
    Construct extended cut line and exact half-plane polygons (half_a, half_b)
    across a padded bounding box containing target_bounds, cut_line, and hoops.
    """
    box_a = sg.box(*hoop_a_bounds)
    box_b = sg.box(*hoop_b_bounds)
    c1 = box_a.centroid
    c2 = box_b.centroid
    vx = c2.x - c1.x
    vy = c2.y - c1.y
    v_len = math.hypot(vx, vy)

    coords = list(cut_line.coords)
    if v_len < 1e-6:
        # Infer normal from cut_line start->end
        lx = coords[-1][0] - coords[0][0]
        ly = coords[-1][1] - coords[0][1]
        if abs(ly) >= abs(lx):
            nx, ny = 1.0, 0.0
        else:
            nx, ny = 0.0, 1.0
    else:
        nx, ny = vx / v_len, vy / v_len

    cb = cut_line.bounds
    min_x = min(target_bounds[0], cb[0], hoop_a_bounds[0], hoop_b_bounds[0])
    min_y = min(target_bounds[1], cb[1], hoop_a_bounds[1], hoop_b_bounds[1])
    max_x = max(target_bounds[2], cb[2], hoop_a_bounds[2], hoop_b_bounds[2])
    max_y = max(target_bounds[3], cb[3], hoop_a_bounds[3], hoop_b_bounds[3])

    pad = max(100.0, (max_x - min_x) * 0.25, (max_y - min_y) * 0.25)
    b_minx, b_miny, b_maxx, b_maxy = min_x - pad, min_y - pad, max_x + pad, max_y + pad
    big_box = sg.box(b_minx, b_miny, b_maxx, b_maxy)

    # Extend straight outward along the seam's primary axis so the cut cleanly bisects big_box
    if abs(nx) >= abs(ny):
        # Vertical cut line separating left (A) and right (B)
        ordered = coords if coords[0][1] <= coords[-1][1] else list(reversed(coords))
        ext_coords = [(ordered[0][0], b_miny - 50.0)] + ordered + [(ordered[-1][0], b_maxy + 50.0)]
    else:
        # Horizontal cut line separating top (A) and bottom (B)
        ordered = coords if coords[0][0] <= coords[-1][0] else list(reversed(coords))
        ext_coords = [(b_minx - 50.0, ordered[0][1])] + ordered + [(b_maxx + 50.0, ordered[-1][1])]

    full_cut = LineString(ext_coords)
    seam_c = cut_line.centroid

    try:
        halves = so.split(big_box, full_cut)
        geoms = [g for g in halves.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 1e-3]
        if len(geoms) >= 2:
            side_a = []
            side_b = []
            for g in geoms:
                proj = (g.centroid.x - seam_c.x) * nx + (g.centroid.y - seam_c.y) * ny
                if proj <= 0:
                    side_a.append(g)
                else:
                    side_b.append(g)
            if side_a and side_b:
                return full_cut, unary_union(side_a), unary_union(side_b), (nx, ny)
    except Exception:
        pass

    return full_cut, None, None, (nx, ny)


def split_polygon_with_overlap(
    polygon: Union[Polygon, MultiPolygon],
    cut_line: LineString,
    hoop_a_bounds: Tuple[float, float, float, float],
    hoop_b_bounds: Tuple[float, float, float, float],
    overlap_mm: float = 0.8,
) -> Tuple[Optional[MultiPolygon], Optional[MultiPolygon]]:
    """
    Split a polygon along cut_line and apply pull compensation overlap.

    Note: `overlap_mm` is in the same coordinate units as `polygon` and `cut_line`.

    Returns:
        (piece_hoop_a, piece_hoop_b) - MultiPolygon or None if no geometry on that side
    """
    if polygon is None or polygon.is_empty:
        return None, None

    polygon = make_valid(polygon)
    full_cut, half_a, half_b, (nx, ny) = _build_cut_half_planes(
        cut_line, polygon.bounds, hoop_a_bounds, hoop_b_bounds
    )
    seam_c = cut_line.centroid

    if half_a is not None and half_b is not None:
        if not polygon.intersects(full_cut):
            area_a = polygon.intersection(half_a).area
            area_b = polygon.intersection(half_b).area
            if area_a >= area_b:
                return _extract_multi_polygon(polygon), None
            else:
                return None, _extract_multi_polygon(polygon)

        raw_a = _extract_multi_polygon(polygon.intersection(half_a))
        raw_b = _extract_multi_polygon(polygon.intersection(half_b))

        if raw_a is None and raw_b is None:
            return None, None
        if raw_a is None:
            return None, _extract_multi_polygon(polygon)
        if raw_b is None:
            return _extract_multi_polygon(polygon), None

        if overlap_mm > 0:
            half_buf = full_cut.buffer(overlap_mm / 2.0)
            ext_a = polygon.intersection(half_a.union(half_buf))
            ext_b = polygon.intersection(half_b.union(half_buf))
            return _extract_multi_polygon(ext_a), _extract_multi_polygon(ext_b)

        return raw_a, raw_b

    # Fallback if half-plane construction encountered a degenerate self-intersecting user curve
    if not polygon.intersects(full_cut):
        proj = (polygon.centroid.x - seam_c.x) * nx + (polygon.centroid.y - seam_c.y) * ny
        return (_extract_multi_polygon(polygon), None) if proj <= 0 else (None, _extract_multi_polygon(polygon))

    try:
        split_result = so.split(polygon, full_cut)
        geoms = list(split_result.geoms) if hasattr(split_result, "geoms") else [split_result]
    except Exception:
        proj = (polygon.centroid.x - seam_c.x) * nx + (polygon.centroid.y - seam_c.y) * ny
        return (_extract_multi_polygon(polygon), None) if proj <= 0 else (None, _extract_multi_polygon(polygon))

    geoms_a, geoms_b = [], []
    for geom in geoms:
        if geom.is_empty or geom.area < 0.001:
            continue
        proj = (geom.centroid.x - seam_c.x) * nx + (geom.centroid.y - seam_c.y) * ny
        if proj <= 0:
            geoms_a.append(geom)
        else:
            geoms_b.append(geom)

    poly_a = unary_union(geoms_a) if geoms_a else None
    poly_b = unary_union(geoms_b) if geoms_b else None
    if poly_a is None or poly_b is None:
        return _extract_multi_polygon(poly_a), _extract_multi_polygon(poly_b)

    if overlap_mm > 0:
        half_buf = full_cut.buffer(overlap_mm / 2.0)
        poly_a = poly_a.union(half_buf.intersection(poly_b))
        poly_b = poly_b.union(half_buf.intersection(poly_a))

    return _extract_multi_polygon(poly_a), _extract_multi_polygon(poly_b)


def split_linestring_with_overlap(
    line: LineString,
    cut_line: LineString,
    hoop_a_bounds: Tuple[float, float, float, float],
    hoop_b_bounds: Tuple[float, float, float, float],
    overlap_mm: float = 0.8,
) -> Tuple[List[LineString], List[LineString]]:
    """
    Split a stroke LineString along cut_line and apply overlap extension at cut points.

    Returns:
        (lines_hoop_a, lines_hoop_b)
    """
    full_cut, half_a, half_b, (nx, ny) = _build_cut_half_planes(
        cut_line, line.bounds, hoop_a_bounds, hoop_b_bounds
    )
    seam_c = cut_line.centroid

    def _is_side_a(seg: LineString) -> bool:
        if half_a is not None and half_b is not None:
            la = seg.intersection(half_a).length
            lb = seg.intersection(half_b).length
            if abs(la - lb) > 1e-5:
                return la >= lb
            return half_a.intersects(seg.representative_point())
        proj = (seg.centroid.x - seam_c.x) * nx + (seg.centroid.y - seam_c.y) * ny
        return proj <= 0

    if not line.intersects(full_cut):
        return ([line], []) if _is_side_a(line) else ([], [line])

    try:
        split_result = so.split(line, full_cut)
    except Exception:
        return ([line], []) if _is_side_a(line) else ([], [line])

    geoms = list(split_result.geoms) if hasattr(split_result, "geoms") else [split_result]

    lines_a = []
    lines_b = []

    for seg in geoms:
        if seg.is_empty or seg.length < 0.001:
            continue
        if isinstance(seg, LineString):
            sub_lines = [seg]
        elif isinstance(seg, MultiLineString):
            sub_lines = list(seg.geoms)
        else:
            continue
        for sl in sub_lines:
            if sl.length < 0.001:
                continue
            if _is_side_a(sl):
                lines_a.append(sl)
            else:
                lines_b.append(sl)

    if overlap_mm > 0 and lines_a and lines_b:
        lines_a = [extend_line_endpoints_near_cut(l, full_cut, overlap_mm / 2.0) for l in lines_a]
        lines_b = [extend_line_endpoints_near_cut(l, full_cut, overlap_mm / 2.0) for l in lines_b]

    return lines_a, lines_b


def extend_line_endpoints_near_cut(line: LineString, cut_line: LineString, delta: float) -> LineString:
    """Extend the endpoint of a line if it touches the cut line."""
    coords = list(line.coords)
    if len(coords) < 2:
        return line

    p_start = Point(coords[0])
    p_end = Point(coords[-1])

    if p_start.distance(cut_line) < 0.25:
        dx = coords[0][0] - coords[1][0]
        dy = coords[0][1] - coords[1][1]
        dist = math.hypot(dx, dy) or 1.0
        coords[0] = (coords[0][0] + dx / dist * delta, coords[0][1] + dy / dist * delta)

    if p_end.distance(cut_line) < 0.25:
        dx = coords[-1][0] - coords[-2][0]
        dy = coords[-1][1] - coords[-2][1]
        dist = math.hypot(dx, dy) or 1.0
        coords[-1] = (coords[-1][0] + dx / dist * delta, coords[-1][1] + dy / dist * delta)

    return LineString(coords)


def _column_union_bounds(grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]], col: int, rows: int):
    boxes = [grid_boxes[(r, col)] for r in range(rows) if (r, col) in grid_boxes]
    if not boxes:
        return (0.0, 0.0, 100.0, 100.0)
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _row_union_bounds(grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]], row: int, cols: int):
    boxes = [grid_boxes[(row, c)] for c in range(cols) if (row, c) in grid_boxes]
    if not boxes:
        return (0.0, 0.0, 100.0, 100.0)
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def split_polygon_grid(
    polygon: Union[Polygon, MultiPolygon],
    v_cuts: List[LineString],
    h_cuts: List[LineString],
    grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    overlap_dist: float = 0.8,
) -> Tuple[Dict[Tuple[int, int], MultiPolygon], bool]:
    """
    Split a polygon across a 2D grid of `cols = len(v_cuts) + 1` columns and
    `rows = len(h_cuts) + 1` rows with pull-compensation overlap at every seam.

    Returns:
        (cell_polygons_by_row_col, was_split)
    """
    cols = len(v_cuts) + 1
    rows = len(h_cuts) + 1
    was_split = False

    # 1. Split sequentially along vertical cut lines into column strips
    col_strips: List[Optional[MultiPolygon]] = [None] * cols
    rem = _extract_multi_polygon(polygon)
    for c, v_cut in enumerate(v_cuts):
        if rem is None or rem.is_empty:
            break
        box_left = _column_union_bounds(grid_boxes, c, rows)
        box_right = _column_union_bounds(grid_boxes, c + 1, rows)
        left_p, right_p = split_polygon_with_overlap(rem, v_cut, box_left, box_right, overlap_dist)
        if left_p is not None and right_p is not None:
            was_split = True
        col_strips[c] = left_p
        rem = right_p
    col_strips[cols - 1] = rem

    # 2. Split each non-empty column strip sequentially along horizontal cut lines into (r, c) cells
    result: Dict[Tuple[int, int], MultiPolygon] = {}
    for c in range(cols):
        rem_row = col_strips[c]
        if rem_row is None or rem_row.is_empty:
            continue
        for r, h_cut in enumerate(h_cuts):
            if rem_row is None or rem_row.is_empty:
                break
            box_top = grid_boxes.get((r, c)) or _row_union_bounds(grid_boxes, r, cols)
            box_bot = grid_boxes.get((r + 1, c)) or _row_union_bounds(grid_boxes, r + 1, cols)
            top_p, bot_p = split_polygon_with_overlap(rem_row, h_cut, box_top, box_bot, overlap_dist)
            if top_p is not None and bot_p is not None:
                was_split = True
            if top_p is not None and not top_p.is_empty:
                result[(r, c)] = top_p
            rem_row = bot_p
        if rem_row is not None and not rem_row.is_empty:
            result[(rows - 1, c)] = rem_row

    return result, was_split


def split_linestring_grid(
    lines: List[LineString],
    v_cuts: List[LineString],
    h_cuts: List[LineString],
    grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    overlap_dist: float = 0.8,
) -> Tuple[Dict[Tuple[int, int], List[LineString]], bool]:
    """
    Split a list of stroke LineStrings across a 2D grid of vertical and horizontal cut lines.

    Returns:
        (cell_lines_by_row_col, was_split)
    """
    cols = len(v_cuts) + 1
    rows = len(h_cuts) + 1
    was_split = False

    # 1. Split along vertical cuts into columns
    col_lines: List[List[LineString]] = [[] for _ in range(cols)]
    rem_lines = list(lines)
    for c, v_cut in enumerate(v_cuts):
        if not rem_lines:
            break
        box_left = _column_union_bounds(grid_boxes, c, rows)
        box_right = _column_union_bounds(grid_boxes, c + 1, rows)
        next_rem: List[LineString] = []
        for ls in rem_lines:
            l_left, l_right = split_linestring_with_overlap(ls, v_cut, box_left, box_right, overlap_dist)
            if l_left and l_right:
                was_split = True
            col_lines[c].extend(l_left)
            next_rem.extend(l_right)
        rem_lines = next_rem
    col_lines[cols - 1].extend(rem_lines)

    # 2. Split each column's lines along horizontal cuts into (r, c) cells
    result: Dict[Tuple[int, int], List[LineString]] = {}
    for c in range(cols):
        rem_row = col_lines[c]
        if not rem_row:
            continue
        for r, h_cut in enumerate(h_cuts):
            if not rem_row:
                break
            box_top = grid_boxes.get((r, c)) or _row_union_bounds(grid_boxes, r, cols)
            box_bot = grid_boxes.get((r + 1, c)) or _row_union_bounds(grid_boxes, r + 1, cols)
            top_acc: List[LineString] = []
            bot_acc: List[LineString] = []
            for ls in rem_row:
                l_top, l_bot = split_linestring_with_overlap(ls, h_cut, box_top, box_bot, overlap_dist)
                if l_top and l_bot:
                    was_split = True
                top_acc.extend(l_top)
                bot_acc.extend(l_bot)
            if top_acc:
                result[(r, c)] = top_acc
            rem_row = bot_acc
        if rem_row:
            result[(rows - 1, c)] = rem_row

    return result, was_split


def classify_point_in_grid(
    pt: Tuple[float, float],
    v_cuts: List[LineString],
    h_cuts: List[LineString],
    grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]],
) -> Tuple[int, int]:
    """Return the (row, col) grid cell containing point `pt`."""
    cols = len(v_cuts) + 1
    rows = len(h_cuts) + 1
    tiny_poly = Point(pt[0], pt[1]).buffer(0.1)
    cells, _ = split_polygon_grid(tiny_poly, v_cuts, h_cuts, grid_boxes, overlap_dist=0.0)
    if cells:
        return next(iter(cells.keys()))
    # Fallback to nearest hoop center
    best_rc = (0, 0)
    best_d = float("inf")
    for (r, c), b in grid_boxes.items():
        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        d = math.hypot(pt[0] - cx, pt[1] - cy)
        if d < best_d:
            best_d = d
            best_rc = (r, c)
    return best_rc


def create_registration_crosshairs(
    seam_bounds: Tuple[float, float, float, float],
    orientation: str = "vertical",
    size_mm: float = 5.0,
    avoid_geom=None,
    fallback_avoid_geom=None,
) -> List[Dict]:
    """
    Generate needle registration crosshair marks '+' safely inside the overlap zone.
    Positions marks outside stitched objects on bare fabric whenever possible (Tier 1),
    or outside the specific hoop's own stitching (Tier 2).

    Note: `size_mm` is in the same coordinate units as `seam_bounds`.

    Returns:
        List of dicts: [{'id': str, 'center': (cx, cy), 'path_d': str, 'label': str}, ...]
    """
    x0, y0, x1, y1 = seam_bounds
    min_x, max_x = min(x0, x1), max(x0, x1)
    min_y, max_y = min(y0, y1), max(y0, y1)
    r = size_mm / 2.0
    clearance = r * 0.35
    pad_req = r * 1.05

    pad_x = min(pad_req, (max_x - min_x) * 0.45) if (max_x - min_x) < 2.0 * pad_req else pad_req
    pad_y = min(pad_req, (max_y - min_y) * 0.45) if (max_y - min_y) < 2.0 * pad_req else pad_req

    cx_min, cx_max = min_x + pad_x, max_x - pad_x
    cy_min, cy_max = min_y + pad_y, max_y - pad_y

    if avoid_geom is not None and getattr(avoid_geom, "is_empty", False):
        avoid_geom = None
    if fallback_avoid_geom is not None and getattr(fallback_avoid_geom, "is_empty", False):
        fallback_avoid_geom = None

    if avoid_geom is None:
        if orientation == "vertical":
            cx = (min_x + max_x) / 2.0
            h = max_y - min_y
            inset = min(h * 0.4, max(h * 0.18, r * 1.5))
            cy1 = min_y + inset
            cy2 = max_y - inset
            points = [("Crosshair A (Top)", (cx, cy1)), ("Crosshair B (Bottom)", (cx, cy2))]
        else:
            cy = (min_y + max_y) / 2.0
            w = max_x - min_x
            inset = min(w * 0.4, max(w * 0.18, r * 1.5))
            cx1 = min_x + inset
            cx2 = max_x - inset
            points = [("Crosshair A (Left)", (cx1, cy)), ("Crosshair B (Right)", (cx2, cy))]
    else:
        num_prim = 35
        num_sec = 9
        if orientation == "vertical":
            mid_prim = (cy_min + cy_max) / 2.0
            mid_sec = (cx_min + cx_max) / 2.0
            label_a = "Crosshair A (Top)"
            label_b = "Crosshair B (Bottom)"
            prim_vals = [cy_min + i * (cy_max - cy_min) / max(1, num_prim - 1) for i in range(num_prim)]
            sec_vals = [cx_min + i * (cx_max - cx_min) / max(1, num_sec - 1) for i in range(num_sec)]
            cand_raw = [(cx, cy, cy <= mid_prim, abs(cx - mid_sec)) for cy in prim_vals for cx in sec_vals]
        else:
            mid_prim = (cx_min + cx_max) / 2.0
            mid_sec = (cy_min + cy_max) / 2.0
            label_a = "Crosshair A (Left)"
            label_b = "Crosshair B (Right)"
            prim_vals = [cx_min + i * (cx_max - cx_min) / max(1, num_prim - 1) for i in range(num_prim)]
            sec_vals = [cy_min + i * (cy_max - cy_min) / max(1, num_sec - 1) for i in range(num_sec)]
            cand_raw = [(cx, cy, cx <= mid_prim, abs(cy - mid_sec)) for cx in prim_vals for cy in sec_vals]

        candidates = []
        for cx, cy, is_h1, sec_offset in cand_raw:
            c_box = box(cx - r - clearance, cy - r - clearance, cx + r + clearance, cy + r + clearance)
            t1_ok = not c_box.intersects(avoid_geom)
            d_avoid = c_box.distance(avoid_geom) if t1_ok else 0.0
            candidates.append({
                "cx": cx,
                "cy": cy,
                "is_h1": is_h1,
                "sec_offset": sec_offset,
                "c_box": c_box,
                "t1_ok": t1_ok,
                "dist_avoid": d_avoid,
            })

        t1_h1 = [c for c in candidates if c["t1_ok"] and c["is_h1"]]
        t1_h2 = [c for c in candidates if c["t1_ok"] and not c["is_h1"]]

        cand_a = None
        cand_b = None

        if t1_h1 and t1_h2:
            cand_a = min(t1_h1, key=lambda c: (c["dist_avoid"], c["sec_offset"]))
            sep_req = size_mm * 2.0
            separated_h2 = [c for c in t1_h2 if math.hypot(c["cx"] - cand_a["cx"], c["cy"] - cand_a["cy"]) >= sep_req]
            if separated_h2:
                cand_b = min(separated_h2, key=lambda c: (c["dist_avoid"], c["sec_offset"]))
            else:
                cand_b = min(t1_h2, key=lambda c: (c["dist_avoid"], c["sec_offset"]))
        elif t1_h1 and not t1_h2:
            cand_a = min(t1_h1, key=lambda c: (c["dist_avoid"], c["sec_offset"]))
            cands_far = [c for c in candidates if c["t1_ok"] and math.hypot(c["cx"] - cand_a["cx"], c["cy"] - cand_a["cy"]) >= size_mm * 2.2]
            if cands_far:
                cand_b = max(cands_far, key=lambda c: math.hypot(c["cx"] - cand_a["cx"], c["cy"] - cand_a["cy"]))
        elif t1_h2 and not t1_h1:
            cand_b = min(t1_h2, key=lambda c: (c["dist_avoid"], c["sec_offset"]))
            cands_far = [c for c in candidates if c["t1_ok"] and math.hypot(c["cx"] - cand_b["cx"], c["cy"] - cand_b["cy"]) >= size_mm * 2.2]
            if cands_far:
                cand_a = max(cands_far, key=lambda c: math.hypot(c["cx"] - cand_b["cx"], c["cy"] - cand_b["cy"]))

        def pick_tier2(half_candidates):
            if fallback_avoid_geom is not None:
                t2_ok = [c for c in half_candidates if not c["c_box"].intersects(fallback_avoid_geom)]
                if t2_ok:
                    return max(t2_ok, key=lambda c: (c["c_box"].distance(fallback_avoid_geom), -c["sec_offset"]))
            return max(half_candidates, key=lambda c: (c["c_box"].distance(avoid_geom), -c["sec_offset"]))

        if cand_a is None:
            cand_a = pick_tier2([c for c in candidates if c["is_h1"]])
        if cand_b is None:
            cand_b = pick_tier2([c for c in candidates if not c["is_h1"]])

        # Sort along primary axis so A is first (Top / Left) and B is second (Bottom / Right)
        coord_a = cand_a["cy"] if orientation == "vertical" else cand_a["cx"]
        coord_b = cand_b["cy"] if orientation == "vertical" else cand_b["cx"]
        if coord_a > coord_b:
            cand_a, cand_b = cand_b, cand_a

        points = [(label_a, (cand_a["cx"], cand_a["cy"])), (label_b, (cand_b["cx"], cand_b["cy"]))]

    marks = []
    for i, (label, (c_x, c_y)) in enumerate(points):
        d = (
            f"M {c_x - r:.2f} {c_y:.2f} L {c_x + r:.2f} {c_y:.2f} "
            f"M {c_x:.2f} {c_y - r:.2f} L {c_x:.2f} {c_y + r:.2f}"
        )
        marks.append({
            "id": f"multi_hoop_reg_{i + 1}",
            "center": (c_x, c_y),
            "path_d": d,
            "label": label,
        })

    return marks


def create_basting_box(bounds: Tuple[float, float, float, float], margin: float = 2.0) -> str:
    """Generate SVG path 'd' for a basting rectangle around the hoop bounds."""
    x0, y0, x1, y1 = bounds
    bx0 = x0 + margin
    by0 = y0 + margin
    bx1 = x1 - margin
    by1 = y1 - margin
    return f"M {bx0:.2f} {by0:.2f} L {bx1:.2f} {by0:.2f} L {bx1:.2f} {by1:.2f} L {bx0:.2f} {by1:.2f} Z"
