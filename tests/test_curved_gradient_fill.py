"""Tests for Curved Gradient Fill."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import math
import unittest
from inkex import Color, Group, LinearGradient, PathElement, Stop, SvgDocumentElement
from inkex.tester.svg import svg

from lib.elements.fill_stitch import (
    FillStitch,
    MissingCurvedGradientGuideWarning,
    NoGradientWarning,
)
from lib.marker import set_marker
from lib.stitches.curved_gradient_fill import (
    curved_gradient_fill,
    curved_gradient_fixed_angle,
    curved_gradient_follow_curves,
    get_curved_color_lines,
)
from lib.stitches.fill import east
from lib.svg.tags import INKSTITCH_ATTRIBS


class TestCurvedGradientFill(unittest.TestCase):

    def setUp(self):
        self.doc: SvgDocumentElement = svg()

    def test_curved_gradient_params_registered(self):
        """Test that curved gradient parameters are registered in FillStitch params."""
        param_names = [p.name for p in FillStitch.get_params()]
        self.assertIn('gradient_type', param_names)
        self.assertIn('curved_gradient_strategy', param_names)
        self.assertIn('curved_gradient_reverse', param_names)
        self.assertIn('curved_gradient_ends', param_names)
        self.assertIn('angle', param_names)

    def test_no_guides_warning(self):
        """Test warning when Curved Guide Lines is chosen but no guide curves exist."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
        }))
        fill = FillStitch(rect)
        warnings = list(fill.validation_warnings())
        has_guide_warning = any(isinstance(w, MissingCurvedGradientGuideWarning) for w in warnings)
        self.assertTrue(has_guide_warning)

    def test_curved_gradient_follow_curves(self):
        """Test generating curved gradient stitch groups following guide curves."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_strategy']: '0',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
            INKSTITCH_ATTRIBS['max_stitch_length_mm']: '4.0',
        }))
        # Curve 1 (red) at top
        group.add(PathElement(attrib={
            'd': 'M 0 20 C 30 10, 70 30, 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        # Curve 2 (yellow) at bottom
        group.add(PathElement(attrib={
            'd': 'M 0 80 C 30 90, 70 70, 100 80',
            'style': 'stroke:#ffff00;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        guides = fill.get_curved_gradient_guides()
        self.assertEqual(len(guides), 2)

        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)

        # Check that stitches exist in the groups
        total_stitches = sum(len(g.stitches) for g in stitch_groups)
        self.assertGreater(total_stitches, 10)

        # Verify colors match the guide curves
        group_colors = [str(g.color).lower() for g in stitch_groups]
        self.assertTrue(any('ff0000' in c or 'red' in c for c in group_colors))
        self.assertTrue(any('ffff00' in c or 'yellow' in c for c in group_colors))

    def test_curved_gradient_fixed_angle(self):
        """Test generating curved gradient stitches at a fixed embroidery angle."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_strategy']: '1',
            INKSTITCH_ATTRIBS['angle']: '45',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)
        total_stitches = sum(len(g.stitches) for g in stitch_groups)
        self.assertGreater(total_stitches, 10)

    def test_curved_gradient_reverse(self):
        """Test reverse gradient parameter."""
        group1 = self.doc.add(Group())
        rect1 = group1.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_reverse']: 'false',
            INKSTITCH_ATTRIBS['fill_underlay']: 'false',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        group1.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group1.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))

        group2 = self.doc.add(Group())
        rect2 = group2.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_reverse']: 'true',
            INKSTITCH_ATTRIBS['fill_underlay']: 'false',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        group2.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group2.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))

        fill1 = FillStitch(rect1)
        fill2 = FillStitch(rect2)
        sg1 = fill1.to_stitch_groups(None)
        sg2 = fill2.to_stitch_groups(None)

        self.assertGreater(len(sg1), 0)
        self.assertGreater(len(sg2), 0)
        colors1 = [str(g.color).lower() for g in sg1]
        colors2 = [str(g.color).lower() for g in sg2]
        self.assertEqual(colors1[0], colors2[-1])
        self.assertEqual(colors1[-1], colors2[0])

    def test_curved_gradient_blend_ends(self):
        """Test blending to fill color at shape ends."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_ends']: '1',  # Blend to fill color
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        # Guide in middle
        group.add(PathElement(attrib={
            'd': 'M 0 50 L 100 50',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)

        # Should have both red (guide) and blue (fill color)
        colors = [str(g.color).lower() for g in stitch_groups]
        self.assertTrue(any('ff0000' in c or 'red' in c for c in colors))
        self.assertTrue(any('0000ff' in c or 'blue' in c for c in colors))

    def test_single_guide_curve(self):
        """Test curved gradient with a single guide curve."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#00ff00;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 50 C 30 30, 70 70, 100 50',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)

    def test_marked_guide_lines(self):
        """Test that guide lines marked with marker-start are recognized."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        line1 = group.add(PathElement(attrib={
            'd': 'M 0 30 L 100 30',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        set_marker(line1, 'start', 'guide-line')

        fill = FillStitch(rect)
        guides = fill.get_curved_gradient_guides()
        self.assertEqual(len(guides), 1)

    def test_get_curved_color_lines_accounting(self):
        """Test that get_curved_color_lines accounts for all lines without skipping."""
        from shapely.geometry import LineString
        dummy_lines = [LineString([(0, i), (10, i)]) for i in range(20)]
        colors = [Color('red'), Color('blue')]
        indices = [0, 19]

        color_lines, active_colors = get_curved_color_lines(dummy_lines, colors, indices)
        total_assigned = sum(len(l) for l in color_lines.values())
        self.assertEqual(total_assigned, len(dummy_lines))

    def test_curved_gradient_row_spacing_respected(self):
        """Test that row_spacing is respected and rows do not crowd to half the setting."""
        import numpy as np
        from shapely.geometry import LineString, Polygon, Point
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            row_spacing = 0.25

        fill = MockFill()

        # Bowed curves that are closer in the middle
        c0 = LineString([(-8, 10), (50, 25), (108, 10)])
        c1 = LineString([(-8, 90), (50, 75), (108, 90)])

        rows, stops = generate_follow_curves_rows(fill, shape, [c0, c1])
        self.assertGreater(len(rows), 0)

        # Measure spacing at middle (x=50) where curves are closest
        mid_line = LineString([(50, -500), (50, 500)])
        y_vals = []
        for r in rows:
            inter = r.intersection(mid_line)
            if not inter.is_empty and isinstance(inter, Point):
                y_vals.append(inter.y)

        diffs = np.diff(y_vals)
        min_spacing = float(np.min(diffs))

        # Minimum spacing should be within rounding tolerance of row_spacing (>= 0.9 * row_spacing)
        # and NOT compressed to 0.125 (half of 0.25)
        self.assertGreaterEqual(min_spacing, 0.25 * 0.9)

    def test_curved_gradient_row_spacing_scaling(self):
        """Test that increasing row_spacing from 0.25 to 0.50 scales spacing proportionally."""
        import numpy as np
        from shapely.geometry import LineString, Polygon, Point
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            def __init__(self, sp):
                self.row_spacing = sp

        c0 = LineString([(-8, 10), (50, 25), (108, 10)])
        c1 = LineString([(-8, 90), (50, 75), (108, 90)])

        rows25, _ = generate_follow_curves_rows(MockFill(0.25), shape, [c0, c1])
        rows50, _ = generate_follow_curves_rows(MockFill(0.50), shape, [c0, c1])

        mid_line = LineString([(50, -500), (50, 500)])
        diffs25 = np.diff([r.intersection(mid_line).y for r in rows25 if r.intersects(mid_line)])
        diffs50 = np.diff([r.intersection(mid_line).y for r in rows50 if r.intersects(mid_line)])

        # Spacing at 0.50 should be approximately double spacing at 0.25 (and >= 0.45 mm)
        self.assertGreaterEqual(float(np.min(diffs50)), 0.50 * 0.9)
        self.assertGreater(float(np.min(diffs50)), float(np.min(diffs25)) * 1.8)

    def test_curved_gradient_boundary_continuity(self):
        """Test that guide curve boundaries do not have double-spaced gaps."""
        import numpy as np
        from shapely.geometry import LineString, Polygon, Point
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            row_spacing = 0.25

        # 3 guide curves
        c0 = LineString([(-8, 0), (50, 6), (108, 0)])
        c1 = LineString([(-8, 50), (50, 56), (108, 50)])
        c2 = LineString([(-8, 100), (50, 106), (108, 100)])

        rows, stops = generate_follow_curves_rows(MockFill(), shape, [c0, c1, c2])

        mid_line = LineString([(50, -500), (50, 500)])
        y_vals = [r.intersection(mid_line).y for r in rows if r.intersects(mid_line)]
        diffs = np.diff(y_vals)

        # Spacing across all rows (including boundary between sections) should be uniform ~0.25
        # and definitely NOT a double-gap of ~0.50
        max_spacing = float(np.max(diffs))
        self.assertLess(max_spacing, 0.25 * 1.25)

    def test_curved_gradient_converging_curves_spacing(self):
        """Test that converging curves maintain row_spacing >= setting at the closest point."""
        from shapely.geometry import LineString, Point, Polygon
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows, prepare_guide_curve

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            row_spacing = 0.25

        # Curves converging from 40mm at right to 10mm at left
        c0 = LineString([(0, 20), (50, 20), (100, 20)])
        c1 = LineString([(0, 30), (50, 45), (100, 60)])
        p0 = prepare_guide_curve(c0, shape)
        p1 = prepare_guide_curve(c1, shape)

        rows, stops = generate_follow_curves_rows(MockFill(), shape, [p0, p1])

        min_dist = 999.0
        for i in range(len(rows) - 1):
            r1, r2 = rows[i], rows[i + 1]
            pts = [p for p in r1.coords if shape.contains(Point(p))]
            if pts:
                dists = [Point(p).distance(r2) for p in pts]
                if dists:
                    min_dist = min(min_dist, min(dists))

        self.assertGreaterEqual(min_dist, 0.25 * 0.9)

    def test_curved_gradient_s_curve_spacing(self):
        """Test that S-curve guide curves respect row_spacing across steep slopes."""
        from shapely.geometry import LineString, Point, Polygon
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows, prepare_guide_curve

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            row_spacing = 0.25

        c0 = LineString([(0, 20), (50, 20), (100, 20)])
        c1 = LineString([(0, 60), (30, 80), (70, 40), (100, 60)])
        p0 = prepare_guide_curve(c0, shape)
        p1 = prepare_guide_curve(c1, shape)

        rows, stops = generate_follow_curves_rows(MockFill(), shape, [p0, p1])

        min_dist = 999.0
        for i in range(len(rows) - 1):
            r1, r2 = rows[i], rows[i + 1]
            pts = [p for p in r1.coords if shape.contains(Point(p))]
            if pts:
                dists = [Point(p).distance(r2) for p in pts]
                if dists:
                    min_dist = min(min_dist, min(dists))

        # Minimum spacing should not collapse to 0.125 mm
        self.assertGreaterEqual(min_dist, 0.25 * 0.9)

    def test_curved_gradient_extrapolated_offset_spacing(self):
        """Test that extrapolated offset rows preserve parallel spacing without chord degradation."""
        from shapely.geometry import LineString, Point, Polygon
        from lib.stitches.curved_gradient_fill import generate_follow_curves_rows, prepare_guide_curve

        shape = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])

        class MockFill:
            row_spacing = 0.25

        # Single curved guide curve extrapolated across the whole shape
        c0 = LineString([(-8, 50), (50, 70), (108, 50)])
        p0 = prepare_guide_curve(c0, shape)

        rows, stops = generate_follow_curves_rows(MockFill(), shape, [p0])
        self.assertGreater(len(rows), 50)

        # Check distances between all consecutive rows
        min_dist = 999.0
        for i in range(len(rows) - 1):
            r1, r2 = rows[i], rows[i + 1]
            pts = [p for p in r1.coords if shape.contains(Point(p))]
            if pts:
                dists = [Point(p).distance(r2) for p in pts]
                if dists:
                    min_dist = min(min_dist, min(dists))

        self.assertGreaterEqual(min_dist, 0.25 * 0.9)

    def test_curved_gradient_no_guides_with_svg_linear_gradient_no_recursion(self):
        """Test that a shape with gradient_type='1' and an SVG linearGradient with no guide curves
        does not raise RecursionError and successfully generates stitches."""
        from io import BytesIO
        import inkex

        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="100mm" height="100mm" viewBox="0 0 100 100">
            <defs>
                <linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="#ffff00"/>
                    <stop offset="100%" stop-color="#ff0000"/>
                </linearGradient>
            </defs>
            <g id="layer1">
                <path id="p1" d="M 0 0 L 100 0 L 100 100 L 0 100 Z"
                      style="fill:url(#grad1);stroke:none"
                      inkstitch:fill_method="linear_gradient_fill"
                      inkstitch:gradient_type="1"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        p1 = doc.getroot().getElementById("p1")
        fill = FillStitch(p1)

        # Must not raise RecursionError
        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)

    def test_curved_gradient_cache_key_invalidation(self):
        """Test that el.get_cache_key(None, None) changes when a sibling guide curve's
        d path or stroke color changes."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        guide1 = group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        key_initial = fill.get_cache_key(None, None)

        # 1. Modify guide path 'd' coordinates
        guide1.set('d', 'M 0 35 L 100 35')
        key_after_d_change = fill.get_cache_key(None, None)
        self.assertNotEqual(key_initial, key_after_d_change)

        # 2. Modify guide stroke color
        guide1.set('style', 'stroke:#ffff00;fill:none;stroke-width:1')
        key_after_color_change = fill.get_cache_key(None, None)
        self.assertNotEqual(key_after_d_change, key_after_color_change)

    def test_curved_gradient_layer_guard(self):
        """Test that a top-level layer <g inkscape:groupmode='layer'> containing a curved-gradient
        fill and another stroke path does not treat the layer-level sibling stroke as a guide curve."""
        from lib.svg.tags import INKSCAPE_GROUPMODE

        layer = self.doc.add(Group())
        layer.set(INKSCAPE_GROUPMODE, 'layer')

        rect = layer.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
        }))
        layer.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        guides = fill.get_curved_gradient_guides()
        self.assertEqual(len(guides), 0)

    def test_curved_gradient_subgroup_with_ignore_object(self):
        """Test that sibling guide paths inside a non-layer subgroup are recognized
        even if inkstitch:ignore_object='true' is set."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
            INKSTITCH_ATTRIBS['ignore_object']: 'true',
        }))

        fill = FillStitch(rect)
        guides = fill.get_curved_gradient_guides()
        self.assertEqual(len(guides), 1)

    def test_curved_gradient_spatial_guide_reordering(self):
        """Test that guide curves provided out of spatial order (e.g. top, bottom, middle)
        are ordered along progression axis to avoid folding stitch rows back over themselves."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:#0000ff;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        # Curve 1 (top, y=20)
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        # Curve 2 (bottom, y=80) - intentionally added before middle!
        group.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
        }))
        # Curve 3 (middle, y=50)
        group.add(PathElement(attrib={
            'd': 'M 0 50 L 100 50',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)
        self.assertGreater(len(stitch_groups), 0)

    def test_curved_gradient_multi_color_underlay(self):
        """Test that curved gradient fill with underlay generates multiple underlay color zones
        matching guide curves."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 50 0 L 50 100 L 0 100 Z',
            'style': 'fill:#000000;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['fill_underlay']: 'true',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        # Top guide (red)
        group.add(PathElement(attrib={
            'd': 'M 0 15 L 50 15',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        # Bottom guide (blue)
        group.add(PathElement(attrib={
            'd': 'M 0 85 L 50 85',
            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)

        underlay_groups = [sg for sg in stitch_groups if any("fill_underlay" in s.tags for s in sg.stitches)]
        self.assertGreaterEqual(len(underlay_groups), 2)

        # Verify colors
        underlay_colors = [str(sg.color).lower() for sg in underlay_groups]
        has_red = any('ff0000' in c or 'red' in c for c in underlay_colors)
        has_blue = any('0000ff' in c or 'blue' in c for c in underlay_colors)
        self.assertTrue(has_red)
        self.assertTrue(has_blue)

        # Verify spatial positioning of underlay stitches:
        # Red underlay stitches in top half (mean y < 50), blue underlay stitches in bottom half (mean y > 50)
        red_underlays = [sg for sg in underlay_groups if 'ff0000' in str(sg.color).lower() or 'red' in str(sg.color).lower()]
        blue_underlays = [sg for sg in underlay_groups if '0000ff' in str(sg.color).lower() or 'blue' in str(sg.color).lower()]

        red_pts = [p for sg in red_underlays for p in sg.stitches]
        blue_pts = [p for sg in blue_underlays for p in sg.stitches]
        self.assertGreater(len(red_pts), 0)
        self.assertGreater(len(blue_pts), 0)

        avg_y_red = sum(p.y for p in red_pts) / len(red_pts)
        avg_y_blue = sum(p.y for p in blue_pts) / len(blue_pts)
        self.assertLess(avg_y_red, 50.0)
        self.assertGreater(avg_y_blue, 50.0)

        # Verify all "fill_underlay" stitch groups appear before all "fill_top" stitch groups
        first_top_index = len(stitch_groups)
        last_underlay_index = -1
        for idx, sg in enumerate(stitch_groups):
            if any("fill_underlay" in s.tags for s in sg.stitches):
                last_underlay_index = max(last_underlay_index, idx)
            elif any("fill_top" in s.tags for s in sg.stitches):
                first_top_index = min(first_top_index, idx)
        self.assertLess(last_underlay_index, first_top_index)

    def test_curved_gradient_three_color_underlay(self):
        """Test that curved gradient fill with 3 guide curves generates 3 distinct underlay color zones."""
        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 60 0 L 60 120 L 0 120 Z',
            'style': 'fill:#000000;stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['fill_underlay']: 'true',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        # Top guide (red)
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 60 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        # Middle guide (green)
        group.add(PathElement(attrib={
            'd': 'M 0 60 L 60 60',
            'style': 'stroke:#00ff00;fill:none;stroke-width:1',
        }))
        # Bottom guide (blue)
        group.add(PathElement(attrib={
            'd': 'M 0 100 L 60 100',
            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        stitch_groups = fill.to_stitch_groups(None)

        underlay_groups = [sg for sg in stitch_groups if any("fill_underlay" in s.tags for s in sg.stitches)]
        self.assertGreaterEqual(len(underlay_groups), 3)

        underlay_colors = [str(sg.color).lower() for sg in underlay_groups]
        self.assertTrue(any('ff0000' in c or 'red' in c for c in underlay_colors))
        self.assertTrue(any('00ff00' in c or 'green' in c for c in underlay_colors))
        self.assertTrue(any('0000ff' in c or 'blue' in c for c in underlay_colors))

    def _assert_fill_row_steps_aligned(self, stitch_groups, angle_rad=None, target_vec=None):
        """Assert non-travel fill row steps align with east(angle_rad) or target_vec."""
        if target_vec is None:
            east_vec = east(angle_rad)
            vx, vy = float(east_vec.x), float(east_vec.y)
        else:
            v_len = math.hypot(target_vec[0], target_vec[1])
            vx, vy = target_vec[0] / v_len, target_vec[1] / v_len
        row_tags = {'fill_row', 'fill_row_start', 'fill_row_end'}
        checked_steps = 0
        for sg in stitch_groups:
            stitches = sg.stitches
            for s1, s2 in zip(stitches, stitches[1:]):
                if 'travel' in s1.tags or 'travel' in s2.tags:
                    continue
                if not (row_tags & set(s1.tags)) or not (row_tags & set(s2.tags)):
                    continue
                # Skip row-to-row jump if no travel stitch was inserted between row_end and row_start
                if 'fill_row_end' in s1.tags and 'fill_row_start' in s2.tags and 'fill_row_start' not in s1.tags:
                    continue
                dx = s2.x - s1.x
                dy = s2.y - s1.y
                length = math.hypot(dx, dy)
                if length <= 1e-4:
                    continue
                dot = (dx / length) * vx + (dy / length) * vy
                self.assertGreater(abs(dot), 0.99)
                checked_steps += 1
        self.assertGreater(checked_steps, 0)

    def test_underlay_match_gradient_toggle_curved(self):
        """Test fill_underlay_match_gradient toggles multi-color vs solid underlay for curved gradient."""
        param_names = [p.name for p in FillStitch.get_params()]
        self.assertIn('fill_underlay_match_gradient', param_names)

        def run_with_toggle(match_gradient_val):
            group = self.doc.add(Group())
            rect = group.add(PathElement(attrib={
                'd': 'M 0 0 L 50 0 L 50 100 L 0 100 Z',
                'style': 'fill:#000000;stroke:none',
                INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                INKSTITCH_ATTRIBS['gradient_type']: '1',
                INKSTITCH_ATTRIBS['fill_underlay']: 'true',
                INKSTITCH_ATTRIBS['fill_underlay_match_gradient']: match_gradient_val,
                INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
            }))
            group.add(PathElement(attrib={
                'd': 'M 0 15 L 50 15',
                'style': 'stroke:#ff0000;fill:none;stroke-width:1',
            }))
            group.add(PathElement(attrib={
                'd': 'M 0 85 L 50 85',
                'style': 'stroke:#0000ff;fill:none;stroke-width:1',
            }))
            stitch_groups = FillStitch(rect).to_stitch_groups(None)
            return [sg for sg in stitch_groups if any('fill_underlay' in s.tags for s in sg.stitches)]

        solid_underlays = run_with_toggle('false')
        self.assertGreater(len(solid_underlays), 0)
        solid_colors = {str(sg.color).lower() for sg in solid_underlays}
        self.assertEqual(len(solid_colors), 1)

        matched_underlays = run_with_toggle('true')
        matched_colors = {str(sg.color).lower() for sg in matched_underlays}
        self.assertEqual(len(matched_colors), 2)
        self.assertTrue(any('ff0000' in c or 'red' in c for c in matched_colors))
        self.assertTrue(any('0000ff' in c or 'blue' in c for c in matched_colors))

    def test_underlay_match_gradient_toggle_linear_svg(self):
        """Test fill_underlay_match_gradient toggles multi-color vs solid underlay for SVG linearGradient."""
        grad = LinearGradient(attrib={
            'id': 'lin_grad_underlay',
            'x1': '0',
            'y1': '0',
            'x2': '1',
            'y2': '0',
        })
        grad.add(Stop(attrib={'offset': '0%', 'style': 'stop-color:#ff0000;stop-opacity:1'}))
        grad.add(Stop(attrib={'offset': '100%', 'style': 'stop-color:#0000ff;stop-opacity:1'}))
        self.doc.defs.add(grad)

        def run_with_toggle(match_gradient_val):
            group = self.doc.add(Group())
            rect = group.add(PathElement(attrib={
                'd': 'M 0 0 L 100 0 L 100 50 L 0 50 Z',
                'style': 'fill:url(#lin_grad_underlay);stroke:none',
                INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                INKSTITCH_ATTRIBS['gradient_type']: '0',
                INKSTITCH_ATTRIBS['fill_underlay']: 'true',
                INKSTITCH_ATTRIBS['fill_underlay_match_gradient']: match_gradient_val,
                INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
            }))
            stitch_groups = FillStitch(rect).to_stitch_groups(None)
            return [sg for sg in stitch_groups if any('fill_underlay' in s.tags for s in sg.stitches)]

        matched_underlays = run_with_toggle('true')
        self.assertGreaterEqual(len(matched_underlays), 2)
        red_underlays = [sg for sg in matched_underlays if 'ff0000' in str(sg.color).lower() or 'red' in str(sg.color).lower()]
        blue_underlays = [sg for sg in matched_underlays if '0000ff' in str(sg.color).lower() or 'blue' in str(sg.color).lower()]
        red_pts = [p for sg in red_underlays for p in sg.stitches]
        blue_pts = [p for sg in blue_underlays for p in sg.stitches]
        self.assertGreater(len(red_pts), 0)
        self.assertGreater(len(blue_pts), 0)
        self.assertLess(sum(p.x for p in red_pts) / len(red_pts), 50.0)
        self.assertGreater(sum(p.x for p in blue_pts) / len(blue_pts), 50.0)

        solid_underlays = run_with_toggle('false')
        self.assertGreater(len(solid_underlays), 0)
        solid_colors = {str(sg.color).lower() for sg in solid_underlays}
        self.assertEqual(len(solid_colors), 1)
        self.assertTrue(any('ff0000' in c or 'red' in c for c in solid_colors))

    def test_curved_gradient_fixed_angle_perpendicular_and_diagonal(self):
        """Test curved gradient with fixed-angle strategy at 90 and 45 degrees."""
        for angle_deg in ('90', '45'):
            with self.subTest(angle=angle_deg):
                group = self.doc.add(Group())
                rect = group.add(PathElement(attrib={
                    'd': 'M 0 0 L 60 0 L 60 100 L 0 100 Z',
                    'style': 'fill:#000000;stroke:none',
                    INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                    INKSTITCH_ATTRIBS['gradient_type']: '1',
                    INKSTITCH_ATTRIBS['curved_gradient_strategy']: '1',
                    INKSTITCH_ATTRIBS['angle']: angle_deg,
                    INKSTITCH_ATTRIBS['fill_underlay']: 'false',
                    INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
                }))
                group.add(PathElement(attrib={
                    'd': 'M 0 15 L 60 15',
                    'style': 'stroke:#ff0000;fill:none;stroke-width:1',
                }))
                group.add(PathElement(attrib={
                    'd': 'M 0 85 L 60 85',
                    'style': 'stroke:#0000ff;fill:none;stroke-width:1',
                }))

                fill = FillStitch(rect)
                stitch_groups = fill.to_stitch_groups(None)
                red_groups = [sg for sg in stitch_groups if 'ff0000' in str(sg.color).lower() or 'red' in str(sg.color).lower()]
                blue_groups = [sg for sg in stitch_groups if '0000ff' in str(sg.color).lower() or 'blue' in str(sg.color).lower()]

                red_pts = [p for sg in red_groups for p in sg.stitches]
                blue_pts = [p for sg in blue_groups for p in sg.stitches]
                self.assertGreater(len(red_pts), 0)
                self.assertGreater(len(blue_pts), 0)

                avg_y_red = sum(p.y for p in red_pts) / len(red_pts)
                avg_y_blue = sum(p.y for p in blue_pts) / len(blue_pts)
                self.assertLess(avg_y_red, avg_y_blue)
                self.assertLess(avg_y_red, 45.0)
                self.assertGreater(avg_y_blue, 55.0)

                self._assert_fill_row_steps_aligned(stitch_groups, fill.angle)

    def test_linear_svg_gradient_fixed_angle(self):
        """Test SVG linearGradient with fixed-angle strategy at 0 and 45 degrees."""
        grad = LinearGradient(attrib={
            'id': 'lin_grad_fixed_angle',
            'x1': '0',
            'y1': '0',
            'x2': '1',
            'y2': '0',
        })
        grad.add(Stop(attrib={'offset': '0%', 'style': 'stop-color:#ff0000;stop-opacity:1'}))
        grad.add(Stop(attrib={'offset': '100%', 'style': 'stop-color:#0000ff;stop-opacity:1'}))
        self.doc.defs.add(grad)

        for angle_deg in ('0', '45'):
            with self.subTest(angle=angle_deg):
                group = self.doc.add(Group())
                rect = group.add(PathElement(attrib={
                    'd': 'M 0 0 L 100 0 L 100 60 L 0 60 Z',
                    'style': 'fill:url(#lin_grad_fixed_angle);stroke:none',
                    INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                    INKSTITCH_ATTRIBS['gradient_type']: '0',
                    INKSTITCH_ATTRIBS['curved_gradient_strategy']: '1',
                    INKSTITCH_ATTRIBS['angle']: angle_deg,
                    INKSTITCH_ATTRIBS['fill_underlay']: 'false',
                    INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
                }))

                fill = FillStitch(rect)
                self.assertEqual(len(fill.fill_underlay_angle), 1)
                self.assertAlmostEqual(fill.fill_underlay_angle[0], fill.angle + math.pi / 2.0)

                stitch_groups = fill.to_stitch_groups(None)
                red_groups = [sg for sg in stitch_groups if 'ff0000' in str(sg.color).lower() or 'red' in str(sg.color).lower()]
                blue_groups = [sg for sg in stitch_groups if '0000ff' in str(sg.color).lower() or 'blue' in str(sg.color).lower()]

                red_pts = [p for sg in red_groups for p in sg.stitches]
                blue_pts = [p for sg in blue_groups for p in sg.stitches]
                self.assertGreater(len(red_pts), 0)
                self.assertGreater(len(blue_pts), 0)

                avg_x_red = sum(p.x for p in red_pts) / len(red_pts)
                avg_x_blue = sum(p.x for p in blue_pts) / len(blue_pts)
                self.assertLess(avg_x_red, avg_x_blue)

                self._assert_fill_row_steps_aligned(stitch_groups, fill.angle)

    def test_curved_gradient_handle_diagonal_angle_and_underlay(self):
        """Test curved gradient with strategy=2 follows diagonal SVG gradient handle and sets perpendicular underlay."""
        grad = LinearGradient(attrib={
            'id': 'diag_grad_handle',
            'x1': '0',
            'y1': '1',
            'x2': '1',
            'y2': '0',
        })
        grad.add(Stop(attrib={'offset': '0%', 'style': 'stop-color:#ff0000;stop-opacity:1'}))
        grad.add(Stop(attrib={'offset': '100%', 'style': 'stop-color:#0000ff;stop-opacity:1'}))
        self.doc.defs.add(grad)

        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:url(#diag_grad_handle);stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_strategy']: '2',
            INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
        }))

        fill = FillStitch(rect)
        self.assertEqual(fill.angle, 0.0)
        self.assertAlmostEqual(fill.fixed_gradient_stitch_angle, math.pi / 4.0)
        self.assertEqual(len(fill.fill_underlay_angle), 1)
        self.assertAlmostEqual(fill.fill_underlay_angle[0], fill.fixed_gradient_stitch_angle + math.pi / 2.0)

        stitch_groups = fill.to_stitch_groups(None)
        top_groups = [sg for sg in stitch_groups if any('fill_top' in s.tags for s in sg.stitches)]
        underlay_groups = [sg for sg in stitch_groups if any('fill_underlay' in s.tags for s in sg.stitches)]
        self.assertGreater(len(top_groups), 0)
        self.assertGreater(len(underlay_groups), 0)

        self._assert_fill_row_steps_aligned(top_groups, target_vec=(1.0, -1.0))
        self._assert_fill_row_steps_aligned(underlay_groups, target_vec=(1.0, 1.0))

        red_groups = [sg for sg in top_groups if 'ff0000' in str(sg.color).lower() or 'red' in str(sg.color).lower()]
        blue_groups = [sg for sg in top_groups if '0000ff' in str(sg.color).lower() or 'blue' in str(sg.color).lower()]
        red_pts = [p for sg in red_groups for p in sg.stitches]
        blue_pts = [p for sg in blue_groups for p in sg.stitches]
        self.assertGreater(len(red_pts), 0)
        self.assertGreater(len(blue_pts), 0)

        avg_y_red = sum(p.y for p in red_pts) / len(red_pts)
        avg_y_blue = sum(p.y for p in blue_pts) / len(blue_pts)
        self.assertLess(avg_y_red, 45.0)
        self.assertGreater(avg_y_blue, 55.0)

    def test_gradient_handle_vertical_with_and_without_ragged_edge(self):
        """Test vertical SVG gradient handle with strategy=2 runs vertically with and without ragged edge."""
        grad = LinearGradient(attrib={
            'id': 'vert_grad_handle',
            'x1': '0',
            'y1': '0',
            'x2': '0',
            'y2': '1',
        })
        grad.add(Stop(attrib={'offset': '0%', 'style': 'stop-color:#ff0000;stop-opacity:1'}))
        grad.add(Stop(attrib={'offset': '100%', 'style': 'stop-color:#0000ff;stop-opacity:1'}))
        self.doc.defs.add(grad)

        for grad_type in ('0', '1'):
            for ragged_val in ('false', 'true'):
                with self.subTest(gradient_type=grad_type, ragged_edge=ragged_val):
                    group = self.doc.add(Group())
                    rect = group.add(PathElement(attrib={
                        'd': 'M 0 0 L 80 0 L 80 80 L 0 80 Z',
                        'style': 'fill:url(#vert_grad_handle);stroke:none',
                        INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                        INKSTITCH_ATTRIBS['gradient_type']: grad_type,
                        INKSTITCH_ATTRIBS['curved_gradient_strategy']: '2',
                        INKSTITCH_ATTRIBS['fill_underlay']: 'false',
                        INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
                        INKSTITCH_ATTRIBS['ragged_edge']: ragged_val,
                        INKSTITCH_ATTRIBS['ragged_edge_length_mm']: '2.0',
                    }))
                    if grad_type == '1':
                        group.add(PathElement(attrib={
                            'd': 'M 0 15 L 80 15',
                            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
                        }))
                        group.add(PathElement(attrib={
                            'd': 'M 0 65 L 80 65',
                            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
                        }))

                    fill = FillStitch(rect)
                    stitch_groups = fill.to_stitch_groups(None)
                    self.assertGreater(len(stitch_groups), 0)
                    self._assert_fill_row_steps_aligned(stitch_groups, target_vec=(0.0, 1.0))

    def test_gradient_handle_fallback_without_svg_gradient(self):
        """Test strategy=2 falls back cleanly to fill.angle when no SVG linearGradient is attached."""
        for grad_type in ('0', '1'):
            with self.subTest(gradient_type=grad_type):
                group = self.doc.add(Group())
                rect = group.add(PathElement(attrib={
                    'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
                    'style': 'fill:#ff0000;stroke:none',
                    INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
                    INKSTITCH_ATTRIBS['gradient_type']: grad_type,
                    INKSTITCH_ATTRIBS['curved_gradient_strategy']: '2',
                    INKSTITCH_ATTRIBS['angle']: '30',
                    INKSTITCH_ATTRIBS['fill_underlay']: 'false',
                    INKSTITCH_ATTRIBS['row_spacing_mm']: '2.0',
                }))
                if grad_type == '1':
                    group.add(PathElement(attrib={
                        'd': 'M 0 20 L 100 20',
                        'style': 'stroke:#ff0000;fill:none;stroke-width:1',
                    }))
                    group.add(PathElement(attrib={
                        'd': 'M 0 80 L 100 80',
                        'style': 'stroke:#0000ff;fill:none;stroke-width:1',
                    }))

                fill = FillStitch(rect)
                expected_angle = math.radians(30.0)
                self.assertAlmostEqual(fill.fixed_gradient_stitch_angle, expected_angle)
                self.assertAlmostEqual(fill.fill_underlay_angle[0], expected_angle + math.pi / 2.0)

                stitch_groups = fill.to_stitch_groups(None)
                self.assertGreater(len(stitch_groups), 0)
                if grad_type == '1':
                    self._assert_fill_row_steps_aligned(stitch_groups, angle_rad=expected_angle)
                else:
                    self.assertGreater(sum(len(sg.stitches) for sg in stitch_groups), 10)

    def test_gradient_handle_cache_key_invalidation(self):
        """Test el.get_cache_key(None, None) changes when x2/y2 or gradientTransform changes."""
        grad = LinearGradient(attrib={
            'id': 'cache_grad_handle',
            'x1': '0',
            'y1': '0',
            'x2': '1',
            'y2': '0',
        })
        grad.add(Stop(attrib={'offset': '0%', 'style': 'stop-color:#ff0000;stop-opacity:1'}))
        grad.add(Stop(attrib={'offset': '100%', 'style': 'stop-color:#0000ff;stop-opacity:1'}))
        self.doc.defs.add(grad)

        group = self.doc.add(Group())
        rect = group.add(PathElement(attrib={
            'd': 'M 0 0 L 100 0 L 100 100 L 0 100 Z',
            'style': 'fill:url(#cache_grad_handle);stroke:none',
            INKSTITCH_ATTRIBS['fill_method']: 'linear_gradient_fill',
            INKSTITCH_ATTRIBS['gradient_type']: '1',
            INKSTITCH_ATTRIBS['curved_gradient_strategy']: '2',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 20 L 100 20',
            'style': 'stroke:#ff0000;fill:none;stroke-width:1',
        }))
        group.add(PathElement(attrib={
            'd': 'M 0 80 L 100 80',
            'style': 'stroke:#0000ff;fill:none;stroke-width:1',
        }))

        key_initial = FillStitch(rect).get_cache_key(None, None)

        grad.set('x2', '0')
        grad.set('y2', '1')
        key_after_coords = FillStitch(rect).get_cache_key(None, None)
        self.assertNotEqual(key_initial, key_after_coords)

        grad.set('gradientTransform', 'rotate(45 0.5 0.5)')
        key_after_transform = FillStitch(rect).get_cache_key(None, None)
        self.assertNotEqual(key_after_coords, key_after_transform)

        grad.set('gradientTransform', 'rotate(90 0.5 0.5)')
        key_after_transform_2 = FillStitch(rect).get_cache_key(None, None)
        self.assertNotEqual(key_after_transform, key_after_transform_2)


if __name__ == '__main__':
    unittest.main()

