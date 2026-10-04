# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from io import BytesIO
import unittest
import inkex

from lib.elements import node_to_elements
from lib.elements.fill_stitch import FillStitch, MissingCurvedGradientGuideWarning
from lib.extensions.curved_gradient_setup import CurvedGradientSetup, interpolate_color


class TestCurvedGradientSetup(unittest.TestCase):

    def test_interpolate_color(self):
        c1 = inkex.Color("#ff0000")
        c2 = inkex.Color("#0000ff")
        mid = interpolate_color(c1, c2, 0.5)
        self.assertEqual(mid, "#800080")

        start = interpolate_color(c1, c2, 0.0)
        self.assertEqual(start, "#ff0000")

        end = interpolate_color(c1, c2, 1.0)
        self.assertEqual(end, "#0000ff")

    def test_setup_single_shape_default(self):
        """Test setting up curved gradient guide curves on a single shape without SVG gradient."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="100mm" height="100mm" viewBox="0 0 100 100">
            <g id="layer1">
                <path id="p1" d="M 10 10 L 90 10 L 90 90 L 10 90 Z" style="fill:#00ff00"/>
            </g>
        </svg>"""
        ext = CurvedGradientSetup()
        ext.parse_arguments(["--line_count=3", "--curve_style=arc", "--start_color=#ff0000", "--end_color=#0000ff"])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        p1 = ext.svg.getElementById("p1")
        ext.svg.selection.set(p1)

        ext.effect()

        # Check that p1 is now inside a group
        parent = p1.getparent()
        self.assertEqual(parent.TAG, "g")
        self.assertIn("curved_gradient_group", parent.get("id"))

        # Verify attributes configured on p1
        self.assertEqual(p1.get("inkstitch:fill"), "true")
        self.assertEqual(p1.get("inkstitch:fill_method"), "linear_gradient_fill")
        self.assertEqual(p1.get("inkstitch:gradient_type"), "1")
        self.assertEqual(p1.get("inkstitch:curved_gradient_strategy"), "0")

        # Verify guide curves were created in the group
        guide_paths = [child for child in parent if child is not p1]
        self.assertEqual(len(guide_paths), 3)

        # Check styles and path commands
        for gp in guide_paths:
            self.assertIn("stroke:", gp.get("style"))
            d = gp.get("d")
            self.assertIn("Q", d)  # Arc mode uses quadratic bezier Q

        # Check selection was set to the guide paths
        selected_ids = [el.get("id") for el in ext.svg.selection]
        guide_ids = [gp.get("id") for gp in guide_paths]
        self.assertEqual(selected_ids, guide_ids)

        # Verify guide curves are located within the shape canvas bounds (0 to 100 mm), not scaled by 3.78x off-page
        for gp in guide_paths:
            bbox = gp.bounding_box()
            self.assertGreaterEqual(bbox.x.minimum, 0.0)
            self.assertLessEqual(bbox.x.maximum, 100.0)
            self.assertGreaterEqual(bbox.y.minimum, 0.0)
            self.assertLessEqual(bbox.y.maximum, 100.0)

        # Verify FillStitch can now validate without MissingCurvedGradientGuideWarning
        fs = FillStitch(p1)
        warnings = list(fs.validation_warnings())
        has_guide_warning = any(isinstance(w, MissingCurvedGradientGuideWarning) for w in warnings)
        self.assertFalse(has_guide_warning)

        # Verify stitch plan generation produces stitch groups
        elements = node_to_elements(p1)
        self.assertEqual(len(elements), 1)
        sgs = elements[0].to_stitch_groups(previous_stitch_group=None)
        self.assertTrue(len(sgs) >= 2)
        self.assertTrue(all(len(sg.stitches) > 0 for sg in sgs))

    def test_setup_single_shape_with_svg_gradient(self):
        """Test that guide curves inherit stops and colors from an existing SVG linear gradient."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="100mm" height="100mm" viewBox="0 0 100 100">
            <defs>
                <linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="#ffff00"/>
                    <stop offset="50%" stop-color="#ff0000"/>
                    <stop offset="100%" stop-color="#0000ff"/>
                </linearGradient>
            </defs>
            <g id="layer1">
                <path id="p1" d="M 0 0 L 100 0 L 100 100 L 0 100 Z" style="fill:url(#grad1)"/>
            </g>
        </svg>"""
        ext = CurvedGradientSetup()
        ext.parse_arguments(["--curve_style=straight"])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        p1 = ext.svg.getElementById("p1")
        ext.svg.selection.set(p1)

        ext.effect()

        parent = p1.getparent()
        guide_paths = [child for child in parent if child is not p1]
        self.assertEqual(len(guide_paths), 3)

        # Check colors match stop colors
        colors = [gp.style.get("stroke") for gp in guide_paths]
        self.assertIn("#ffff00", colors[0])
        self.assertIn("#ff0000", colors[1])
        self.assertIn("#0000ff", colors[2])

        # Straight mode uses L
        for gp in guide_paths:
            self.assertIn("L", gp.get("d"))
            bbox = gp.bounding_box()
            self.assertGreaterEqual(bbox.x.minimum, -15.0)
            self.assertLessEqual(bbox.x.maximum, 115.0)
            self.assertGreaterEqual(bbox.y.minimum, -15.0)
            self.assertLessEqual(bbox.y.maximum, 115.0)

    def test_setup_two_shapes(self):
        """Test setting up curved gradient between two overlapping shapes."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="100mm" height="100mm" viewBox="0 0 100 100">
            <g id="layer1">
                <path id="p1" d="M 0 0 L 60 0 L 60 60 L 0 60 Z" style="fill:#ff0000"/>
                <path id="p2" d="M 40 0 L 100 0 L 100 60 L 40 60 Z" style="fill:#00ff00"/>
            </g>
        </svg>"""
        ext = CurvedGradientSetup()
        ext.parse_arguments([])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        p1 = ext.svg.getElementById("p1")
        p2 = ext.svg.getElementById("p2")
        ext.svg.selection.set(p1, p2)

        ext.effect()

        parent = p1.getparent()
        self.assertEqual(parent.TAG, "g")
        guide_paths = [child for child in parent if child is not p1]
        # Should have 3 curves: start, overlap seam, end
        self.assertEqual(len(guide_paths), 3)

    def test_setup_vertical_direction(self):
        """Test setting up vertical guide curves."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="100mm" height="100mm" viewBox="0 0 100 100">
            <g id="layer1">
                <path id="p1" d="M 10 10 L 90 10 L 90 90 L 10 90 Z" style="fill:#00ff00"/>
            </g>
        </svg>"""
        ext = CurvedGradientSetup()
        ext.parse_arguments(["--direction=vertical", "--line_count=4", "--curve_style=straight"])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        p1 = ext.svg.getElementById("p1")
        ext.svg.selection.set(p1)

        ext.effect()

        parent = p1.getparent()
        guide_paths = [child for child in parent if child is not p1]
        self.assertEqual(len(guide_paths), 4)

    def test_setup_with_layer_transform(self):
        """Test that guide curves correctly account for layer transforms and viewBox scaling."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="https://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" transform="translate(20, 30)">
                <path id="p1" d="M 10 10 L 50 10 L 50 50 L 10 50 Z" style="fill:#ff0000"/>
            </g>
        </svg>"""
        ext = CurvedGradientSetup()
        ext.parse_arguments(["--curve_style=straight"])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        p1 = ext.svg.getElementById("p1")
        ext.svg.selection.set(p1)

        ext.effect()

        parent = p1.getparent()
        guide_paths = [child for child in parent if child is not p1]
        self.assertEqual(len(guide_paths), 3)

        # In layer1 coordinate space, p1 is from 10 to 50
        # Guide paths must be centered around 10 to 50, not multiplied by 3.78x (e.g. 100+)
        for gp in guide_paths:
            bbox = gp.bounding_box()
            self.assertGreaterEqual(bbox.x.minimum, 5.0)
            self.assertLessEqual(bbox.x.maximum, 55.0)
            self.assertGreaterEqual(bbox.y.minimum, 5.0)
            self.assertLessEqual(bbox.y.maximum, 55.0)

        # Verify stitch plan still generates properly in stitch coordinates
        elements = node_to_elements(p1)
        self.assertEqual(len(elements), 1)
        sgs = elements[0].to_stitch_groups(previous_stitch_group=None)
        self.assertTrue(len(sgs) >= 2)



if __name__ == '__main__':
    unittest.main()
