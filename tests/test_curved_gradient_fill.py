"""Tests for Curved Gradient Fill."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import unittest
from inkex import Color, Group, PathElement, SvgDocumentElement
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


if __name__ == '__main__':
    unittest.main()

