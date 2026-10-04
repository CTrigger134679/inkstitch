"""Curved Gradient Setup Extension."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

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
            help="Stitch strategy: follow_curves or fixed_angle"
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

        guide_paths = []
        parent = node.getparent()

        if has_gradient:
            grad = fill_color
            grad.apply_transform()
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

            # Direction vector of the gradient
            dx = end_pt[0] - start_pt[0]
            dy = end_pt[1] - start_pt[1]
            grad_len = math.hypot(dx, dy) or 1.0
            ndx = dx / grad_len
            ndy = dy / grad_len

            # Perpendicular vector
            px = -ndy
            py = ndx

            span = max(width, height) * 1.15

            for off, color in stops_info:
                cx = start_pt[0] + dx * off
                cy = start_pt[1] + dy * off

                x1 = cx - px * (span / 2.0)
                y1 = cy - py * (span / 2.0)
                x2 = cx + px * (span / 2.0)
                y2 = cy + py * (span / 2.0)

                if self.options.curve_style == "arc":
                    bow = span * 0.08
                    mx = cx + ndx * bow
                    my = cy + ndy * bow
                    d = f"M {x1:.2f} {y1:.2f} Q {mx:.2f} {my:.2f} {x2:.2f} {y2:.2f}"
                else:
                    d = f"M {x1:.2f} {y1:.2f} L {x2:.2f} {y2:.2f}"

                guide_paths.append((d, str(color)))

        else:
            # Generate lines across shape bounds
            count = max(2, self.options.line_count)
            try:
                c_start = Color(self.options.start_color)
            except ColorError:
                c_start = Color("#ff0000")
            try:
                c_end = Color(self.options.end_color)
            except ColorError:
                c_end = Color("#0000ff")

            is_vertical = self.options.direction == "vertical"

            for i in range(count):
                t = i / (count - 1)
                color_str = interpolate_color(c_start, c_end, t)

                if is_vertical:
                    x = minx + width * t
                    margin_y = height * 0.08
                    y1 = miny - margin_y
                    y2 = maxy + margin_y
                    if self.options.curve_style == "arc":
                        mx = x + width * 0.06
                        my = (miny + maxy) / 2.0
                        d = f"M {x:.2f} {y1:.2f} Q {mx:.2f} {my:.2f} {x:.2f} {y2:.2f}"
                    else:
                        d = f"M {x:.2f} {y1:.2f} L {x:.2f} {y2:.2f}"
                else:
                    # Horizontal / primary axis
                    y = miny + height * t
                    margin_x = width * 0.08
                    x1 = minx - margin_x
                    x2 = maxx + margin_x
                    if self.options.curve_style == "arc":
                        mx = (minx + maxx) / 2.0
                        my = y + height * 0.06
                        d = f"M {x1:.2f} {y:.2f} Q {mx:.2f} {my:.2f} {x2:.2f} {y:.2f}"
                    else:
                        d = f"M {x1:.2f} {y:.2f} L {x2:.2f} {y:.2f}"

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

        # Find intersection or shared boundary
        overlap = shape1.intersection(shape2)
        parent = node1.getparent()

        guide_paths = []

        if not overlap.is_empty and overlap.area > 0.01:
            # Overlapping shapes: use boundary of overlap as midpoint curve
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

        # Add start and end guide curves from shape centroids / bounds
        b1 = shape1.bounds
        b2 = shape2.bounds
        c1_str = str(color1)
        c2_str = str(color2)

        # Curve inside shape 1
        d1 = f"M {b1[0]:.2f} {(b1[1]+b1[3])/2:.2f} L {b1[2]:.2f} {(b1[1]+b1[3])/2:.2f}"
        guide_paths.insert(0, (d1, c1_str))

        # Curve inside shape 2
        d2 = f"M {b2[0]:.2f} {(b2[1]+b2[3])/2:.2f} L {b2[2]:.2f} {(b2[1]+b2[3])/2:.2f}"
        guide_paths.append((d2, c2_str))

        # Use the first shape as the primary fill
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
        strat = '1' if self.options.stitch_strategy == 'fixed_angle' else '0'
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
            group.append(guide_path)
            created_guides.append(guide_path)

        # Select the newly created guide curves so the user can immediately edit them
        if created_guides:
            self.svg.selection.set(*created_guides)
