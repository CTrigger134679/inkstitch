"""Curved Gradient Setup Extension."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from copy import deepcopy
import math
from inkex import Boolean, Color, ColorError, Group, LinearGradient, Path, PathElement, errormsg
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import linemerge, nearest_points

from ..elements import EmbroideryElement, FillStitch
from ..i18n import _
from ..stitches.linear_gradient_fill import gradient_start_end
from ..svg import get_node_transform
from ..svg.tags import INKSTITCH_ATTRIBS
from .base import InkstitchExtension
from .utils.gradient_blender import shapely_to_svg_path_d


def interpolate_color(c1: Color, c2: Color, t: float) -> str:
    """Linearly interpolate between two inkex.Color objects."""
    try:
        rgb1 = c1.to_rgb()
        rgb2 = c2.to_rgb()
        r = round(rgb1.red + (rgb2.red - rgb1.red) * t)
        g = round(rgb1.green + (rgb2.green - rgb1.green) * t)
        b = round(rgb1.blue + (rgb2.blue - rgb1.blue) * t)
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return str(c1) if t < 0.5 else str(c2)


def sample_stops_color(stops_info, t: float) -> str:
    """Sample color from a sorted list of (offset, inkex.Color) at offset t in [0.0, 1.0]."""
    if not stops_info:
        return "#000000"
    if t <= stops_info[0][0]:
        return str(stops_info[0][1])
    if t >= stops_info[-1][0]:
        return str(stops_info[-1][1])
    for idx in range(len(stops_info) - 1):
        off1, c1 = stops_info[idx]
        off2, c2 = stops_info[idx + 1]
        if off1 <= t <= off2:
            span = off2 - off1
            local_t = (t - off1) / span if span > 1e-6 else 0.0
            return interpolate_color(c1, c2, local_t)
    return str(stops_info[-1][1])


class CurvedGradientSetup(InkstitchExtension):
    """
    Sets up a curved gradient on a shape or between shapes, placing editable,
    colored guide curves directly in the image plane for interactive shaping
    and coloring in Inkscape.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arg_parser.add_argument("--notebook")
        self.arg_parser.add_argument(
            "-n", "--line-count", "--line_count", type=int, default=3, dest="line_count",
            help="Number of guide curves"
        )
        self.arg_parser.add_argument(
            "-d", "--direction", type=str, default="auto", dest="direction",
            help="Direction: auto, horizontal, vertical, or seam"
        )
        self.arg_parser.add_argument(
            "-s", "--curve-style", "--curve_style", type=str, default="arc", dest="curve_style",
            help="Initial curve style: arc (curved with handles) or straight"
        )
        self.arg_parser.add_argument(
            "--start-color", "--start_color", type=str, default="#ff0000", dest="start_color",
            help="Start color for gradient guide curves"
        )
        self.arg_parser.add_argument(
            "--end-color", "--end_color", type=str, default="#0000ff", dest="end_color",
            help="End color for gradient guide curves"
        )
        self.arg_parser.add_argument(
            "--stitch-strategy", "--stitch_strategy", type=str, default="follow_curves", dest="stitch_strategy",
            help="Stitch strategy: follow_curves, fixed_angle, or gradient_handle"
        )

    def effect(self):
        if not self.get_elements():
            return
        elements = self.elements
        if not elements:
            errormsg(_("Please select at least one shape to set up a curved gradient."))
            return

        if len(elements) == 1:
            self._setup_single_shape(elements[0])
        else:
            self._setup_two_shapes(elements[0], elements[1])

    def _setup_single_shape(self, element):
        node = element.node
        fill_stitch = FillStitch(node)
        shape = fill_stitch.shape
        bbox = shape.bounds
        minx, miny, maxx, maxy = bbox
        width = maxx - minx
        height = maxy - miny

        # Check if the node already has an SVG gradient
        fill_color = element.fill_color
        has_gradient = isinstance(fill_color, LinearGradient)

        parent = node.getparent()

        # 1. Colors & stops extraction
        if has_gradient:
            grad = fill_color
            start_pt, end_pt = gradient_start_end(node, grad, bbox)

            stops = list(grad.stops)
            if not stops:
                stops_info = [(0.0, Color(self.options.start_color)), (1.0, Color(self.options.end_color))]
            else:
                stops_info = []
                for s in stops:
                    c_str = s.get_computed_style('stop-color') or s.get('stop-color') or '#000000'
                    try:
                        c = Color(c_str)
                    except ColorError:
                        c = Color('#000000')
                    raw_off = s.get('offset', '0').strip()
                    try:
                        off = float(raw_off.replace('%', ''))
                        if '%' in raw_off:
                            off /= 100.0
                    except ValueError:
                        off = 0.0
                    stops_info.append((off, c))
                stops_info.sort(key=lambda item: item[0])
        else:
            try:
                c_start = Color(self.options.start_color)
            except ColorError:
                c_start = Color("#ff0000")
            try:
                c_end = Color(self.options.end_color)
            except ColorError:
                c_end = Color("#0000ff")
            stops_info = []

        # 2. Determine guide curve orientation: horizontal, vertical, or angled
        direction = str(self.options.direction).lower().strip() if self.options.direction else "auto"

        if direction == "horizontal":
            mode = "horizontal"
        elif direction == "vertical":
            mode = "vertical"
        else:  # "auto"
            if has_gradient:
                dx = end_pt[0] - start_pt[0]
                dy = end_pt[1] - start_pt[1]
                # Default untouched horizontal gradient on a tall shape
                if abs(dy) <= 0.05 * max(1.0, abs(dx)) and height > width * 1.1:
                    mode = "horizontal"
                elif abs(dx) > 1e-4 and abs(dy) > 1e-4:
                    mode = "angled"
                else:
                    grad_len = math.hypot(dx, dy)
                    if grad_len > 1e-4:
                        mode = "vertical" if abs(dx) >= abs(dy) else "horizontal"
                    else:
                        mode = "horizontal" if height >= width else "vertical"
            else:
                if height >= width:
                    mode = "horizontal"
                else:
                    mode = "vertical"

        # 3. Curve count and stop information
        if has_gradient:
            count = max(2, self.options.line_count)
            if len(stops_info) > count:
                count = len(stops_info)
        else:
            count = max(2, self.options.line_count)

        if has_gradient:
            if count == len(stops_info):
                curve_params = [(off, str(c)) for off, c in stops_info]
            else:
                curve_params = []
                for i in range(count):
                    t = i / (count - 1)
                    c_str = sample_stops_color(stops_info, t)
                    curve_params.append((t, c_str))
        else:
            curve_params = []
            for i in range(count):
                t = i / (count - 1)
                c_str = interpolate_color(c_start, c_end, t)
                curve_params.append((t, c_str))

        # 4. Generate curves fitted to cross-section
        guide_paths = []
        max_dim = max(width, height)
        min_allowed_span = max_dim * 0.15
        slice_buf = max_dim * 0.03

        if mode == "horizontal":
            for t, color_str in curve_params:
                if has_gradient and 'dy' in locals() and dy < -1e-4:
                    y_nom = maxy - height * t
                else:
                    y_nom = miny + height * t
                line = LineString([(minx - max_dim * 2, y_nom), (maxx + max_dim * 2, y_nom)])
                cross = shape.intersection(line.buffer(slice_buf))
                if not cross.is_empty:
                    cb = cross.bounds
                    s_min, s_max = cb[0], cb[2]
                    cur_span = s_max - s_min
                    if cur_span < min_allowed_span:
                        mid = (s_min + s_max) / 2.0
                        s_min = mid - min_allowed_span / 2.0
                        s_max = mid + min_allowed_span / 2.0
                        margin = min_allowed_span * 0.08
                    else:
                        margin = cur_span * 0.08
                    x1 = s_min - margin
                    x2 = s_max + margin
                else:
                    margin = width * 0.08
                    x1 = minx - margin
                    x2 = maxx + margin

                if self.options.curve_style == "arc":
                    mx = (x1 + x2) / 2.0
                    my = y_nom + height * 0.06
                    d = f"M {x1:.2f} {y_nom:.2f} Q {mx:.2f} {my:.2f} {x2:.2f} {y_nom:.2f}"
                else:
                    d = f"M {x1:.2f} {y_nom:.2f} L {x2:.2f} {y_nom:.2f}"
                guide_paths.append((d, color_str))

        elif mode == "vertical":
            for t, color_str in curve_params:
                if has_gradient and 'dx' in locals() and dx < -1e-4:
                    x_nom = maxx - width * t
                else:
                    x_nom = minx + width * t
                line = LineString([(x_nom, miny - max_dim * 2), (x_nom, maxy + max_dim * 2)])
                cross = shape.intersection(line.buffer(slice_buf))
                if not cross.is_empty:
                    cb = cross.bounds
                    s_min, s_max = cb[1], cb[3]
                    cur_span = s_max - s_min
                    if cur_span < min_allowed_span:
                        mid = (s_min + s_max) / 2.0
                        s_min = mid - min_allowed_span / 2.0
                        s_max = mid + min_allowed_span / 2.0
                        margin = min_allowed_span * 0.08
                    else:
                        margin = cur_span * 0.08
                    y1 = s_min - margin
                    y2 = s_max + margin
                else:
                    margin = height * 0.08
                    y1 = miny - margin
                    y2 = maxy + margin

                if self.options.curve_style == "arc":
                    mx = x_nom + width * 0.06
                    my = (y1 + y2) / 2.0
                    d = f"M {x_nom:.2f} {y1:.2f} Q {mx:.2f} {my:.2f} {x_nom:.2f} {y2:.2f}"
                else:
                    d = f"M {x_nom:.2f} {y1:.2f} L {x_nom:.2f} {y2:.2f}"
                guide_paths.append((d, color_str))

        else:  # "angled"
            dx = end_pt[0] - start_pt[0]
            dy = end_pt[1] - start_pt[1]
            grad_len = math.hypot(dx, dy) or 1.0
            ndx = dx / grad_len
            ndy = dy / grad_len
            px = -ndy
            py = ndx

            for t, color_str in curve_params:
                cx = start_pt[0] + dx * t
                cy = start_pt[1] + dy * t
                line = LineString([(cx - px * max_dim * 2, cy - py * max_dim * 2),
                                   (cx + px * max_dim * 2, cy + py * max_dim * 2)])
                cross = shape.intersection(line.buffer(slice_buf))
                coords = []
                if not cross.is_empty:
                    if hasattr(cross, 'geoms'):
                        for g in cross.geoms:
                            if hasattr(g, 'exterior'):
                                coords.extend(g.exterior.coords)
                            elif hasattr(g, 'coords'):
                                coords.extend(g.coords)
                    elif hasattr(cross, 'exterior'):
                        coords.extend(cross.exterior.coords)
                    elif hasattr(cross, 'coords'):
                        coords.extend(cross.coords)

                if coords:
                    projs = [(vx - cx) * px + (vy - cy) * py for vx, vy in coords]
                    s_min, s_max = min(projs), max(projs)
                    cur_span = s_max - s_min
                    if cur_span < min_allowed_span:
                        mid = (s_min + s_max) / 2.0
                        s_min = mid - min_allowed_span / 2.0
                        s_max = mid + min_allowed_span / 2.0
                        margin = min_allowed_span * 0.08
                    else:
                        margin = cur_span * 0.08
                    x1 = cx + px * (s_min - margin)
                    y1 = cy + py * (s_min - margin)
                    x2 = cx + px * (s_max + margin)
                    y2 = cy + py * (s_max + margin)
                else:
                    span = max_dim * 1.15
                    x1 = cx - px * (span / 2.0)
                    y1 = cy - py * (span / 2.0)
                    x2 = cx + px * (span / 2.0)
                    y2 = cy + py * (span / 2.0)

                if self.options.curve_style == "arc":
                    bow = math.hypot(x2 - x1, y2 - y1) * 0.08
                    mx = (x1 + x2) / 2.0 + ndx * bow
                    my = (y1 + y2) / 2.0 + ndy * bow
                    d = f"M {x1:.2f} {y1:.2f} Q {mx:.2f} {my:.2f} {x2:.2f} {y2:.2f}"
                else:
                    d = f"M {x1:.2f} {y1:.2f} L {x2:.2f} {y2:.2f}"
                guide_paths.append((d, color_str))

        self._create_group_with_guides(node, parent, guide_paths)

    def _setup_two_shapes(self, elem1, elem2):
        node1 = elem1.node
        node2 = elem2.node

        fs1 = FillStitch(node1)
        fs2 = FillStitch(node2)
        shape1 = fs1.shape
        shape2 = fs2.shape

        color1 = elem1.fill_color or Color("#ff0000")
        color2 = elem2.fill_color or Color("#0000ff")

        # Union shapes and update node1
        combined = shape1.union(shape2)
        inv_t1 = -get_node_transform(node1)
        combined_d = str(Path(shapely_to_svg_path_d(combined)).transform(inv_t1))
        node1.set('d', combined_d)
        node2.style['display'] = 'none'

        c1 = shape1.centroid
        c2 = shape2.centroid
        dx = c2.x - c1.x
        dy = c2.y - c1.y
        dist = math.hypot(dx, dy) or 1.0
        ndx = dx / dist
        ndy = dy / dist
        px = -ndy
        py = ndx

        guide_paths = []

        # Find intersection or shared boundary for midpoint curve
        overlap = shape1.intersection(shape2)
        parent = node1.getparent()

        if not overlap.is_empty and overlap.area > 0.01:
            overlap_boundary = overlap.boundary
            if isinstance(overlap_boundary, MultiLineString):
                seam_lines = list(overlap_boundary.geoms)
            elif isinstance(overlap_boundary, LineString):
                seam_lines = [overlap_boundary]
            else:
                seam_lines = []

            if seam_lines:
                longest_seam = max(seam_lines, key=lambda g: g.length)
                coords = list(longest_seam.coords)
                mid_color = interpolate_color(color1, color2, 0.5)

                d_seam = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in coords)
                guide_paths.append((d_seam, mid_color))

        def make_guide_across(shape_obj, center_pt, color_val):
            dim = max(shape_obj.bounds[2] - shape_obj.bounds[0], shape_obj.bounds[3] - shape_obj.bounds[1])
            line = LineString([(center_pt.x - px * dim * 2, center_pt.y - py * dim * 2),
                               (center_pt.x + px * dim * 2, center_pt.y + py * dim * 2)])
            cross = shape_obj.intersection(line.buffer(max(0.1, dim * 0.03)))
            coords = []
            if not cross.is_empty:
                if hasattr(cross, 'geoms'):
                    for g in cross.geoms:
                        if hasattr(g, 'exterior'):
                            coords.extend(g.exterior.coords)
                        elif hasattr(g, 'coords'):
                            coords.extend(g.coords)
                elif hasattr(cross, 'exterior'):
                    coords.extend(cross.exterior.coords)
                elif hasattr(cross, 'coords'):
                    coords.extend(cross.coords)

            if coords:
                projs = [(vx - center_pt.x) * px + (vy - center_pt.y) * py for vx, vy in coords]
                s_min, s_max = min(projs), max(projs)
                margin = (s_max - s_min) * 0.08
                x1 = center_pt.x + px * (s_min - margin)
                y1 = center_pt.y + py * (s_min - margin)
                x2 = center_pt.x + px * (s_max + margin)
                y2 = center_pt.y + py * (s_max + margin)
            else:
                span = dim * 1.0
                x1 = center_pt.x - px * (span / 2.0)
                y1 = center_pt.y - py * (span / 2.0)
                x2 = center_pt.x + px * (span / 2.0)
                y2 = center_pt.y + py * (span / 2.0)
            return f"M {x1:.2f} {y1:.2f} L {x2:.2f} {y2:.2f}"

        d1 = make_guide_across(shape1, c1, color1)
        guide_paths.insert(0, (d1, str(color1)))

        d2 = make_guide_across(shape2, c2, color2)
        guide_paths.append((d2, str(color2)))

        self._create_group_with_guides(node1, parent, guide_paths)

    def _create_group_with_guides(self, fill_node, parent, guide_paths):
        # Create a group to bundle the shape and guide curves
        group = Group()
        group.set("id", self.svg.get_unique_id("curved_gradient_group"))

        # Insert group where fill_node was
        if parent is not None:
            try:
                idx = list(parent).index(fill_node)
                parent.insert(idx, group)
            except (ValueError, IndexError):
                parent.append(group)
            group.append(fill_node)

        # Set fill stitching parameters on fill_node
        fill_node.set(INKSTITCH_ATTRIBS['fill'], 'true')
        fill_node.set(INKSTITCH_ATTRIBS['fill_method'], 'linear_gradient_fill')
        fill_node.set(INKSTITCH_ATTRIBS['gradient_type'], '1')
        strat_map = {
            'fixed_angle': '1',
            'gradient_handle': '2',
        }
        strat = strat_map.get(self.options.stitch_strategy, '0')
        fill_node.set(INKSTITCH_ATTRIBS['curved_gradient_strategy'], strat)
        fill_node.set(INKSTITCH_ATTRIBS['curved_gradient_reverse'], 'false')
        fill_node.set(INKSTITCH_ATTRIBS['curved_gradient_ends'], '0')

        inv_t = -get_node_transform(group)
        created_guides = []
        for i, (d, color) in enumerate(guide_paths):
            guide_path = PathElement()
            guide_path.set("id", self.svg.get_unique_id(f"gradient_guide_{i+1}"))
            transformed_d = str(Path(d).transform(inv_t))
            guide_path.set("d", transformed_d)
            guide_path.set("style", f"fill:none;stroke:{color};stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round")
            guide_path.set(INKSTITCH_ATTRIBS['ignore_object'], 'true')
            group.append(guide_path)
            created_guides.append(guide_path)

        # Select the newly created guide curves so the user can immediately edit them
        if created_guides:
            self.svg.selection.set(*created_guides)
