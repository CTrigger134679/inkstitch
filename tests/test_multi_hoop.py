"""Unit tests for Multi-Hooping extensions and geometry helpers."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from io import BytesIO
import unittest
import inkex
import shapely.geometry as sg
from shapely.geometry import box

from lib.elements import FillStitch, SatinColumn, iterate_nodes, nodes_to_elements
from lib.extensions.multi_hoop_setup import MultiHoopSetup
from lib.extensions.multi_hoop_split import MultiHoopSplit
from lib.extensions.utils.multi_hoop import (
    calculate_hoop_layout,
    create_registration_crosshairs,
    generate_wavy_cut_line,
    get_hoop_dimensions,
    split_linestring_with_overlap,
    split_polygon_grid,
    split_polygon_with_overlap,
)
from lib.svg import PIXELS_PER_MM


class TestMultiHoop(unittest.TestCase):

    def test_get_hoop_dimensions(self):
        # Brother presets
        w, h = get_hoop_dimensions("brother_100x100")
        self.assertEqual(w, 100.0)
        self.assertEqual(h, 100.0)

        w, h = get_hoop_dimensions("brother_75x100")
        self.assertEqual(w, 75.0)
        self.assertEqual(h, 100.0)

        w, h = get_hoop_dimensions("brother_130x180")
        self.assertEqual(w, 130.0)
        self.assertEqual(h, 180.0)

        # Custom in mm
        w, h = get_hoop_dimensions("custom", custom_width=85.0, custom_height=110.0, units="mm")
        self.assertEqual(w, 85.0)
        self.assertEqual(h, 110.0)

        # Custom in inches
        w, h = get_hoop_dimensions("custom", custom_width=3.0, custom_height=4.0, units="in")
        self.assertAlmostEqual(w, 76.2, places=1)
        self.assertAlmostEqual(h, 101.6, places=1)

    def test_calculate_hoop_layout_horizontal(self):
        # Design width 150 mm, height 80 mm; hoop 100x100 mm
        bounds = (0.0, 0.0, 150.0, 80.0)
        layout = calculate_hoop_layout(bounds, 100.0, 100.0, direction="auto", overlap_margin=15.0)

        self.assertEqual(layout["direction"], "horizontal")
        self.assertEqual(layout["cols"], 2)
        self.assertEqual(layout["rows"], 1)
        self.assertEqual(len(layout["hoops"]), 2)
        self.assertEqual(len(layout["seams"]), 1)

        h1 = layout["hoops"][0]["bounds"]
        h2 = layout["hoops"][1]["bounds"]
        seam = layout["seams"][0]["bounds"]

        # Spare capacity provides outer margins past design bounds onto bare fabric
        self.assertEqual(h1[0], -12.0)
        self.assertEqual(h1[2], 88.0)
        self.assertEqual(h2[0], 62.0)
        self.assertEqual(h2[2], 162.0)
        self.assertEqual(seam[0], 62.0)
        self.assertEqual(seam[2], 88.0)

    def test_calculate_hoop_layout_vertical(self):
        # Design width 80 mm, height 160 mm; hoop 100x100 mm
        bounds = (10.0, 10.0, 90.0, 170.0)
        layout = calculate_hoop_layout(bounds, 100.0, 100.0, direction="vertical", overlap_margin=15.0)

        self.assertEqual(layout["direction"], "vertical")
        self.assertEqual(layout["cols"], 1)
        self.assertEqual(layout["rows"], 2)
        self.assertEqual(len(layout["hoops"]), 2)
        h1 = layout["hoops"][0]["bounds"]
        h2 = layout["hoops"][1]["bounds"]
        seam = layout["seams"][0]["bounds"]

        # Spare capacity provides outer margins past design bounds onto bare fabric
        self.assertEqual(h1[1], 0.0)
        self.assertEqual(h1[3], 100.0)
        self.assertEqual(h2[1], 80.0)
        self.assertEqual(h2[3], 180.0)
        self.assertEqual(seam[1], 80.0)
        self.assertEqual(seam[3], 100.0)

    def test_calculate_hoop_layout_2x2_grid(self):
        # Design 160x160 mm requires 2 wide x 2 tall = 4 hoops on a 100x100 mm hoop
        bounds = (10.0, 20.0, 170.0, 180.0)
        layout = calculate_hoop_layout(bounds, 100.0, 100.0, direction="auto", overlap_margin=15.0)

        self.assertEqual(layout["direction"], "grid")
        self.assertEqual(layout["cols"], 2)
        self.assertEqual(layout["rows"], 2)
        self.assertEqual(len(layout["hoops"]), 4)
        # 1 vertical cut line + 1 horizontal cut line
        self.assertEqual(len(layout["seams"]), 2)
        orientations = [s["orientation"] for s in layout["seams"]]
        self.assertEqual(orientations, ["vertical", "horizontal"])
        # 4 adjacent hoop pairs (TL-TR, BL-BR, TL-BL, TR-BR)
        self.assertEqual(len(layout["pair_overlaps"]), 4)

        # Verify union of 4 hoops completely covers the 160x160 design
        hoop_union = sg.MultiPolygon([box(*h["bounds"]) for h in layout["hoops"]]).buffer(0)
        self.assertTrue(hoop_union.covers(box(*bounds)))

    def test_calculate_hoop_layout_3x2_grid(self):
        # Design 240x160 mm requires 3 wide x 2 tall = 6 hoops on a 100x100 mm hoop
        bounds = (0.0, 0.0, 240.0, 160.0)
        layout = calculate_hoop_layout(bounds, 100.0, 100.0, direction="auto", overlap_margin=15.0)

        self.assertEqual(layout["cols"], 3)
        self.assertEqual(layout["rows"], 2)
        self.assertEqual(len(layout["hoops"]), 6)
        # 2 vertical seams + 1 horizontal seam = 3 seams
        self.assertEqual(len(layout["seams"]), 3)

    def test_generate_wavy_cut_line_styles(self):
        seam_bounds = (40.0, 0.0, 60.0, 100.0)

        line_wavy, d_wavy = generate_wavy_cut_line(seam_bounds, orientation="vertical", style="wavy", amplitude=6.0)
        self.assertTrue(line_wavy.is_valid)
        self.assertGreater(line_wavy.length, 100.0)
        self.assertIn("C", d_wavy)

        line_jig, d_jig = generate_wavy_cut_line(seam_bounds, orientation="vertical", style="jigsaw", amplitude=6.0)
        self.assertTrue(line_jig.is_valid)
        self.assertGreater(line_jig.length, 100.0)

        line_str, d_str = generate_wavy_cut_line(seam_bounds, orientation="vertical", style="straight")
        self.assertTrue(line_str.is_valid)
        self.assertIn("L", d_str)

    def test_split_polygon_with_overlap(self):
        circle = sg.Point(50.0, 50.0).buffer(30.0)
        box_1 = (0.0, 0.0, 100.0, 100.0)
        box_2 = (40.0, 0.0, 140.0, 100.0)

        cut_line, _ = generate_wavy_cut_line((45.0, 0.0, 55.0, 100.0), orientation="vertical", style="wavy", amplitude=4.0)

        overlap_mm = 0.8
        p1, p2 = split_polygon_with_overlap(circle, cut_line, box_1, box_2, overlap_mm=overlap_mm)

        self.assertIsNotNone(p1)
        self.assertIsNotNone(p2)
        self.assertTrue(p1.is_valid)
        self.assertTrue(p2.is_valid)

        intersection = p1.intersection(p2)
        self.assertFalse(intersection.is_empty)
        self.assertGreater(intersection.area, 30.0)
        self.assertLess(intersection.area, 70.0)

    def test_split_polygon_intact_if_contained_or_routed_around(self):
        # Even if a small shape is at x=[52..58] (right of average cut x=50),
        # if the user bent the cut line out to x=65 around it, it must stay intact on Side A!
        small_shape = box(52.0, 45.0, 58.0, 55.0)
        box_1 = (0.0, 0.0, 100.0, 100.0)
        box_2 = (40.0, 0.0, 140.0, 100.0)
        bent_cut = sg.LineString([(48.0, 0.0), (48.0, 35.0), (65.0, 50.0), (48.0, 65.0), (48.0, 100.0)])

        p1, p2 = split_polygon_with_overlap(small_shape, bent_cut, box_1, box_2, overlap_mm=0.8)
        self.assertIsNotNone(p1)
        self.assertIsNone(p2)
        self.assertAlmostEqual(p1.area, small_shape.area, places=2)

    def test_split_linestring_with_overlap(self):
        line = sg.LineString([(10.0, 50.0), (90.0, 50.0)])
        box_1 = (0.0, 0.0, 100.0, 100.0)
        box_2 = (40.0, 0.0, 140.0, 100.0)
        cut_line, _ = generate_wavy_cut_line((45.0, 0.0, 55.0, 100.0), orientation="vertical", style="straight")

        lines_1, lines_2 = split_linestring_with_overlap(line, cut_line, box_1, box_2, overlap_mm=1.0)
        self.assertEqual(len(lines_1), 1)
        self.assertEqual(len(lines_2), 1)
        self.assertGreater(lines_1[0].length + lines_2[0].length, line.length)

    def test_create_registration_crosshairs(self):
        seam_bounds = (40.0, 10.0, 60.0, 90.0)
        marks = create_registration_crosshairs(seam_bounds, orientation="vertical", size_mm=5.0)

        self.assertEqual(len(marks), 2)
        self.assertIn("Top", marks[0]["label"])
        self.assertIn("Bottom", marks[1]["label"])
        self.assertIn("M", marks[0]["path_d"])
        self.assertIn("L", marks[0]["path_d"])

    def test_setup_then_split_preserves_exact_page_scale_and_position(self):
        """
        Regression test for:
        1. Running MultiHoopSetup followed by MultiHoopSplit on an mm-viewBox document
           (including <rect> and transformed <path> objects) must NOT scale objects by
           PIXELS_PER_MM (3.78x) or shift them off the page!
        2. Registration crosshairs must be at index 0 (lowest in hoop group / stitched FIRST)
           in EVERY hoop layer (including Hoop 1 and Hoop 2).
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" inkscape:groupmode="layer" transform="translate(5, 10)">
                <rect id="big_rect" x="10" y="15" width="75" height="40"
                      transform="scale(2.0, 1.5)" style="fill:#00aa44;stroke:none"/>
            </g>
        </svg>"""
        # Expected world bounds in mm:
        # rect x: 5 + [10..85]*2.0 = [25..175] mm (width 150 mm)
        # rect y: 10 + [15..55]*1.5 = [32.5..92.5] mm (height 60 mm)

        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        # Step 1: Run MultiHoopSetup
        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments([
            "--hoop-preset=brother_100x100",
            "--overlap-margin=15.0",
            "--seam-style=straight",
        ])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        # Step 2: Run MultiHoopSplit on the resulting document
        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--overlap-mm=0.8",
            "--add-registration=True",
            "--add-basting-box=True",
            "--keep-original=True",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        h1_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)[0]
        h2_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 2']", namespaces=inkex.NSS)[0]

        # Check stitch order: index 0 MUST be Registration Crosshairs in BOTH Hoop 1 and Hoop 2!
        self.assertIn("registration", h1_layer[0].get("id", ""))
        self.assertIn("registration", h2_layer[0].get("id", ""))
        # Index 1 should be the basting box (above crosshairs, below the split object)
        self.assertIn("basting_box", h1_layer[1].get("id", ""))
        self.assertIn("basting_box", h2_layer[1].get("id", ""))

        # Verify iterate_nodes stitches crosshairs FIRST in Hoop 1 and Hoop 2
        h1_nodes = iterate_nodes(h1_layer)
        h2_nodes = iterate_nodes(h2_layer)
        self.assertTrue(h1_nodes[0].get("id", "").startswith("reg_crosshair_h1_"))
        self.assertTrue(h2_nodes[0].get("id", "").startswith("reg_crosshair_h2_"))

        # Check exact coordinates and dimensions of the split pieces!
        p1_node = h1_layer.xpath(".//svg:path[contains(@id, 'big_rect_part1')]")[0]
        p2_node = h2_layer.xpath(".//svg:path[contains(@id, 'big_rect_part2')]")[0]

        # SVG user-space bounding boxes (in mm, since viewBox is 0 0 210 297 for 210x297mm)
        b1_mm = p1_node.path.bounding_box()
        b2_mm = p2_node.path.bounding_box()

        # Seam center is at x = (25 + 175) / 2 = 100 mm; overlap is 0.8 mm (+/- 0.4 mm)
        self.assertAlmostEqual(b1_mm.left, 25.0, places=2)
        self.assertAlmostEqual(b1_mm.right, 100.4, places=2)
        self.assertAlmostEqual(b1_mm.top, 32.5, places=2)
        self.assertAlmostEqual(b1_mm.bottom, 92.5, places=2)

        self.assertAlmostEqual(b2_mm.left, 99.6, places=2)
        self.assertAlmostEqual(b2_mm.right, 175.0, places=2)
        self.assertAlmostEqual(b2_mm.top, 32.5, places=2)
        self.assertAlmostEqual(b2_mm.bottom, 92.5, places=2)

        # Also verify FillStitch pixel-space bounds match original pixel-space bounds
        fs1 = FillStitch(p1_node)
        fs2 = FillStitch(p2_node)
        self.assertAlmostEqual(fs1.shape.bounds[0] / PIXELS_PER_MM, 25.0, places=2)
        self.assertAlmostEqual(fs2.shape.bounds[2] / PIXELS_PER_MM, 175.0, places=2)

    def test_2x2_four_hoop_setup_and_split_end_to_end(self):
        """
        Verify that an object too large for 2 hoops (e.g. 160x160 mm on a 100x100 mm hoop):
        1. Generates 4 hoop boundary boxes (2x2 grid) and 2 perpendicular cut lines in MultiHoopSetup.
        2. Splits into 4 hoop layers in MultiHoopSplit where EVERY hoop's contents fit strictly inside 100x100 mm.
        3. Places registration crosshairs at index 0 (first stitched) in all 4 hoops.
        4. Keeps a small standalone object inside Quadrant 4 intact in Hoop 4.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" inkscape:groupmode="layer">
                <!-- Oversized 160x160 mm shape from (20, 20) to (180, 180) -->
                <path id="giant_patch" d="M 20 20 L 180 20 L 180 180 L 20 180 Z" style="fill:#3366cc;stroke:none"/>
                <!-- Small 15x15 mm badge inside bottom-right quadrant (140..155, 140..155) -->
                <path id="corner_badge" d="M 140 140 L 155 140 L 155 155 L 140 155 Z" style="fill:#ffcc00;stroke:none"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments([
            "--hoop-preset=brother_100x100",
            "--overlap-margin=15.0",
            "--seam-style=wavy",
        ])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        guides_layer = doc.getroot().xpath("//svg:g[@id='multi_hoop_guides']")[0]
        boxes = guides_layer.xpath(".//svg:rect[contains(@class, 'multi_hoop_boundary')]")
        cuts = guides_layer.xpath(".//svg:path[contains(@class, 'multi_hoop_cut_line')]")
        self.assertEqual(len(boxes), 4)
        self.assertEqual(len(cuts), 2)

        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--overlap-mm=0.8",
            "--add-registration=True",
            "--keep-original=True",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        hoop_layers = doc.getroot().xpath("//svg:g[starts-with(@id, 'hoop_') and @inkscape:groupmode='layer']", namespaces=inkex.NSS)
        self.assertEqual(len(hoop_layers), 4)

        for idx, h_layer in enumerate(hoop_layers):
            hoop_num = idx + 1
            # 1. Crosshairs must be first child (index 0 -> stitched first) in all 4 hoops
            self.assertIn("registration", h_layer[0].get("id", ""))
            # Each hoop in a 2x2 grid touches 2 neighbors * 2 crosshairs = 4 crosshairs
            reg_paths = h_layer[0].xpath(".//svg:path")
            self.assertEqual(len(reg_paths), 4)

            # 2. Giant patch must have a split piece in each of the 4 hoops
            part = h_layer.xpath(f".//svg:path[contains(@id, 'giant_patch_part{hoop_num}')]")
            self.assertEqual(len(part), 1)

            # 3. Total stitchable span in each hoop (crosshairs + artwork) must fit within 100x100 mm hoop!
            elems = nodes_to_elements(iterate_nodes(h_layer))
            self.assertGreater(len(elems), 0)
            minx = min(e.shape.bounds[0] for e in elems) / PIXELS_PER_MM
            miny = min(e.shape.bounds[1] for e in elems) / PIXELS_PER_MM
            maxx = max(e.shape.bounds[2] for e in elems) / PIXELS_PER_MM
            maxy = max(e.shape.bounds[3] for e in elems) / PIXELS_PER_MM
            self.assertLessEqual(maxx - minx, 100.0 + 1e-3)
            self.assertLessEqual(maxy - miny, 100.0 + 1e-3)

        # Small corner badge should be kept intact ONLY in Hoop 4 (Bottom-Right)
        badge_h4 = hoop_layers[3].xpath(".//svg:path[contains(@id, 'corner_badge')]")
        self.assertEqual(len(badge_h4), 1)
        for other_idx in (0, 1, 2):
            self.assertEqual(len(hoop_layers[other_idx].xpath(".//svg:path[contains(@id, 'corner_badge')]")), 0)

    def test_multi_hoop_split_with_curved_gradient(self):
        """
        Verify that splitting a design containing a curved gradient group:
        1. Splits the fill shape across the cut line with overlap at exact 1:1 user-space scale.
        2. Clones the guide curves into each hoop's split group with ignore_object="true".
        3. Allows both split curved gradient pieces to find their guide curves and embroider successfully.
        4. Places registration crosshairs at index 0 (START / lowest in group) in BOTH Hoop 1 and Hoop 2.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="200mm" height="100mm" viewBox="0 0 200 100">
            <g id="multi_hoop_guides" inkstitch:direction="horizontal">
                <rect id="multi_hoop_box_1" class="multi_hoop_boundary" x="0" y="0" width="100" height="100"/>
                <rect id="multi_hoop_box_2" class="multi_hoop_boundary" x="50" y="0" width="100" height="100"/>
                <path id="multi_hoop_cut_line_1" class="multi_hoop_cut_line"
                      d="M 75 0 C 75 25 80 25 80 50 C 80 75 75 75 75 100"/>
            </g>
            <g id="layer1">
                <g id="cg_group">
                    <path id="cg_fill" d="M 20 20 L 130 20 L 130 80 L 20 80 Z" style="fill:#ff0000;"
                          inkstitch:fill="true" inkstitch:fill_method="linear_gradient_fill"
                          inkstitch:gradient_type="1" inkstitch:curved_gradient_strategy="0"/>
                    <path id="guide_1" d="M 20 20 L 130 20" style="fill:none;stroke:#ff0000;stroke-width:1;"/>
                    <path id="guide_2" d="M 20 80 L 130 80" style="fill:none;stroke:#0000ff;stroke-width:1;"/>
                </g>
                <path id="small_shape" d="M 25 30 L 40 30 L 40 45 L 25 45 Z" style="fill:#00ff00;"/>
            </g>
        </svg>"""
        ext = MultiHoopSplit()
        ext.parse_arguments(["--overlap-mm=0.8", "--add-registration=True", "--keep-original=True"])
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()

        ext.effect()

        hoop_1 = ext.svg.xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)
        hoop_2 = ext.svg.xpath("//svg:g[@inkscape:label='Hoop 2']", namespaces=inkex.NSS)
        self.assertEqual(len(hoop_1), 1)
        self.assertEqual(len(hoop_2), 1)

        h1_layer = hoop_1[0]
        h2_layer = hoop_2[0]

        # Small shape should be in Hoop 1 intact
        h1_small = h1_layer.xpath(".//svg:path[contains(@id, 'small_shape')]")
        self.assertEqual(len(h1_small), 1)

        # Curved gradient groups exist in BOTH Hoop 1 and Hoop 2
        cg1 = h1_layer.xpath(".//svg:g[contains(@id, 'curved_gradient_group')]")
        cg2 = h2_layer.xpath(".//svg:g[contains(@id, 'curved_gradient_group')]")
        self.assertEqual(len(cg1), 1)
        self.assertEqual(len(cg2), 1)

        cg1_fill = cg1[0].xpath(".//svg:path[contains(@id, 'cg_fill')]")[0]
        cg1_guides = cg1[0].xpath(".//svg:path[contains(@id, 'guide')]")
        self.assertEqual(len(cg1_guides), 2)

        cg2_fill = cg2[0].xpath(".//svg:path[contains(@id, 'cg_fill')]")[0]
        cg2_guides = cg2[0].xpath(".//svg:path[contains(@id, 'guide')]")
        self.assertEqual(len(cg2_guides), 2)

        # Verify split fill user-space coordinates match original [20..130, 20..80] mm!
        b1_mm = cg1_fill.path.bounding_box()
        b2_mm = cg2_fill.path.bounding_box()
        self.assertAlmostEqual(b1_mm.left, 20.0, places=1)
        self.assertLessEqual(b1_mm.right, 81.0)
        self.assertGreaterEqual(b2_mm.left, 74.0)
        self.assertAlmostEqual(b2_mm.right, 130.0, places=1)

        # FillStitch.get_curved_gradient_guides() still finds both guides for both parts
        fs1 = FillStitch(cg1_fill)
        fs2 = FillStitch(cg2_fill)
        self.assertEqual(len(fs1.get_curved_gradient_guides()), 2)
        self.assertEqual(len(fs2.get_curved_gradient_guides()), 2)

        # Guide curves should NOT be picked up as standalone stitches when iterating Hoop 1
        h1_stitch_nodes = iterate_nodes(h1_layer)
        for n in h1_stitch_nodes:
            self.assertNotIn("guide_", n.get("id", ""))

        # Verify both parts embroider successfully
        sg1 = fs1.embroider(None, None)
        sg2 = fs2.embroider(None, None)
        self.assertTrue(len(sg1) > 0)
        self.assertTrue(len(sg2) > 0)

        # Registration crosshairs must be at index 0 (START / lowest in hoop group) in BOTH Hoop 1 and Hoop 2!
        self.assertIn("registration", h1_layer[0].get("id", ""))
        self.assertIn("registration", h2_layer[0].get("id", ""))

        # Backup layer exists and is hidden
        backup = ext.svg.xpath("//svg:g[contains(@id, 'original_design_backup')]")
        self.assertEqual(len(backup), 1)
        self.assertIn("display:none", backup[0].get("style", ""))

    def test_filled_and_stroked_object_no_duplicate_fill_or_internal_seam_stroke(self):
        """
        Verify that an Inkscape shape with BOTH fill and stroke:
        - Does not duplicate the fill in each hoop.
        - Suppresses stroke on the split fill piece (no border stitched along the internal seam)
          and splits the outer perimeter stroke separately with fill:none.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="200mm" height="100mm" viewBox="0 0 200 100">
            <g id="layer1" inkscape:groupmode="layer">
                <rect id="bordered_rect" x="20" y="20" width="150" height="60"
                      style="fill:#3366cc;stroke:#111111;stroke-width:0.5"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments(["--hoop-preset=brother_100x100", "--seam-style=wavy"])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        split_ext = MultiHoopSplit()
        split_ext.parse_arguments(["--overlap-mm=0.8", "--add-registration=True"])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        h1_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)[0]
        fill_parts = h1_layer.xpath(".//svg:path[starts-with(@id, 'bordered_rect_part')]")
        stroke_parts = h1_layer.xpath(".//svg:path[starts-with(@id, 'bordered_rect_stroke_part')]")
        self.assertEqual(len(fill_parts), 1)
        self.assertEqual(len(stroke_parts), 1)
        self.assertIn("stroke:none", fill_parts[0].get("style", ""))
        self.assertIn("fill:none", stroke_parts[0].get("style", ""))

    def test_selection_only_split_leaves_unselected_untouched(self):
        """
        Verify that when user selects ONLY obj1 (leaving obj2 unselected):
        1. MultiHoopSetup records data-target-ids="obj1" on guides_layer.
        2. MultiHoopSplit splits ONLY obj1 into Hoop layers, while obj2 remains
           untouched in its original layer and is NOT moved to original_design_backup.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="300mm" height="200mm" viewBox="0 0 300 200">
            <g id="layer1" inkscape:groupmode="layer">
                <path id="obj1" d="M 0 10 L 160 10 L 160 70 L 0 70 Z" style="fill:#ff0000;stroke:none;"/>
                <path id="obj2" d="M 200 10 L 230 10 L 230 40 L 200 40 Z" style="fill:#0000ff;stroke:none;"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        # 1. User selects ONLY obj1
        obj1_node = doc.getroot().xpath("//*[@id='obj1']")[0]
        obj2_node = doc.getroot().xpath("//*[@id='obj2']")[0]

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments(["--hoop-preset=brother_100x100"])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.svg.selection.set(obj1_node)
        setup_ext.effect()

        guides_layer = doc.getroot().xpath("//svg:g[@id='multi_hoop_guides']")[0]
        self.assertEqual(guides_layer.get("data-target-ids"), "obj1")

        # 2. Deselect on canvas (selection is empty), run MultiHoopSplit with only_selected=True
        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--only-selected=True",
            "--overlap-mm=0.8",
            "--add-registration=True",
            "--keep-original=True",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.svg.selection.clear()
        split_ext.effect()

        # obj1 was split into Hoop 1 and Hoop 2
        h1_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)[0]
        h2_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 2']", namespaces=inkex.NSS)[0]
        self.assertEqual(len(h1_layer.xpath(".//svg:path[contains(@id, 'obj1_part1')]")), 1)
        self.assertEqual(len(h2_layer.xpath(".//svg:path[contains(@id, 'obj1_part2')]")), 1)

        # obj2 was NOT split, NOT in any hoop layer
        self.assertEqual(len(h1_layer.xpath(".//svg:path[contains(@id, 'obj2')]")), 0)
        self.assertEqual(len(h2_layer.xpath(".//svg:path[contains(@id, 'obj2')]")), 0)

        # obj2 is STILL untouched in layer1
        layer1 = doc.getroot().xpath("//svg:g[@id='layer1']")[0]
        self.assertIn(obj2_node, list(layer1))
        self.assertNotIn(obj1_node, list(layer1))

        # obj1 backup is in original_design_backup, but obj2 is NOT in backup
        backup_layer = doc.getroot().xpath("//svg:g[contains(@id, 'original_design_backup')]")[0]
        self.assertIn(obj1_node, list(backup_layer))
        self.assertNotIn(obj2_node, list(backup_layer))

    def test_registration_crosshairs_outside_stitching(self):
        """
        Verify that on a 160mm x 60mm object in 100x100mm hoops:
        1. Registration crosshairs are placed outside the stitched design on bare fabric.
        2. Every crosshair is completely disjoint from that hoop's own stitched fill polygon.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" inkscape:groupmode="layer">
                <path id="patch" d="M 0 10 L 160 10 L 160 70 L 0 70 Z" style="fill:#3366cc;stroke:none;"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments(["--hoop-preset=brother_100x100", "--seam-style=straight"])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--overlap-mm=0.8",
            "--add-registration=True",
            "--reg-mark-size=5.0",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        h1_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)[0]
        h2_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 2']", namespaces=inkex.NSS)[0]

        p1 = h1_layer.xpath(".//svg:path[contains(@id, 'patch_part1')]")[0]
        p2 = h2_layer.xpath(".//svg:path[contains(@id, 'patch_part2')]")[0]
        geom1 = FillStitch(p1).shape
        geom2 = FillStitch(p2).shape

        # Every registration mark in Hoop 1 must NOT intersect Hoop 1's stitching
        h1_reg = h1_layer.xpath(".//svg:path[starts-with(@id, 'reg_crosshair_h1_')]")
        self.assertGreater(len(h1_reg), 0)
        for r_node in h1_reg:
            bb = r_node.path.bounding_box()
            c_box = box(bb.left * PIXELS_PER_MM, bb.top * PIXELS_PER_MM, bb.right * PIXELS_PER_MM, bb.bottom * PIXELS_PER_MM)
            self.assertFalse(c_box.intersects(geom1), f"Crosshair {r_node.get('id')} intersects Hoop 1 stitching!")
            # Bare fabric exists above Y=10mm and below Y=70mm: crosshairs should be outside object
            self.assertTrue(bb.bottom <= 10.5 or bb.top >= 69.5, f"Crosshair {bb} not outside [10..70]mm object bounds!")

        # Every registration mark in Hoop 2 must NOT intersect Hoop 2's stitching
        h2_reg = h2_layer.xpath(".//svg:path[starts-with(@id, 'reg_crosshair_h2_')]")
        self.assertGreater(len(h2_reg), 0)
        for r_node in h2_reg:
            bb = r_node.path.bounding_box()
            c_box = box(bb.left * PIXELS_PER_MM, bb.top * PIXELS_PER_MM, bb.right * PIXELS_PER_MM, bb.bottom * PIXELS_PER_MM)
            self.assertFalse(c_box.intersects(geom2), f"Crosshair {r_node.get('id')} intersects Hoop 2 stitching!")
            self.assertTrue(bb.bottom <= 10.5 or bb.top >= 69.5, f"Crosshair {bb} not outside [10..70]mm object bounds!")

    def test_registration_crosshairs_2x2_grid_disjoint_from_hoop_stitching(self):
        """
        Verify that on a 150mm x 150mm object in a 2x2 grid (4 hoops of 100x100mm):
        Every generated registration crosshair in Hoop k is completely disjoint from
        Hoop k's stitched fill polygons.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" inkscape:groupmode="layer">
                <path id="giant_box" d="M 20 20 L 170 20 L 170 170 L 20 170 Z" style="fill:#3366cc;stroke:none;"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments(["--hoop-preset=brother_100x100", "--seam-style=straight"])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--overlap-mm=0.8",
            "--add-registration=True",
            "--reg-mark-size=5.0",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        hoop_layers = doc.getroot().xpath("//svg:g[starts-with(@id, 'hoop_') and @inkscape:groupmode='layer']", namespaces=inkex.NSS)
        self.assertEqual(len(hoop_layers), 4)

        for idx, h_layer in enumerate(hoop_layers):
            hoop_num = idx + 1
            part = h_layer.xpath(f".//svg:path[contains(@id, 'giant_box_part{hoop_num}')]")[0]
            geom = FillStitch(part).shape

            reg_paths = h_layer.xpath(f".//svg:path[starts-with(@id, 'reg_crosshair_h{hoop_num}_')]")
            self.assertEqual(len(reg_paths), 4)
            for r_node in reg_paths:
                bb = r_node.path.bounding_box()
                c_box = box(bb.left * PIXELS_PER_MM, bb.top * PIXELS_PER_MM, bb.right * PIXELS_PER_MM, bb.bottom * PIXELS_PER_MM)
                self.assertFalse(c_box.intersects(geom), f"Crosshair {r_node.get('id')} in Hoop {hoop_num} intersects hoop stitching!")

    def test_satin_column_split_across_seam(self):
        """
        Verify that an oversized SatinColumn spanning across hoops (10..170mm):
        1. Splits its rails with pull-compensation overlap across the seam.
        2. Produces valid SatinColumn elements in Hoop 1 and Hoop 2.
        3. Each split part fits within its 100mm hoop.
        """
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="210mm" height="297mm" viewBox="0 0 210 297">
            <g id="layer1" inkscape:groupmode="layer">
                <path id="wide_satin" d="M 10 30 L 170 30 M 10 40 L 170 40"
                      style="fill:none;stroke:#000000;stroke-width:1;"/>
            </g>
        </svg>"""
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))

        setup_ext = MultiHoopSetup()
        setup_ext.parse_arguments(["--hoop-preset=brother_100x100", "--seam-style=straight"])
        setup_ext.document = doc
        setup_ext.svg = doc.getroot()
        setup_ext.effect()

        split_ext = MultiHoopSplit()
        split_ext.parse_arguments([
            "--overlap-mm=0.8",
            "--add-registration=True",
        ])
        split_ext.document = doc
        split_ext.svg = doc.getroot()
        split_ext.effect()

        h1_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 1']", namespaces=inkex.NSS)[0]
        h2_layer = doc.getroot().xpath("//svg:g[@inkscape:label='Hoop 2']", namespaces=inkex.NSS)[0]

        s1_parts = h1_layer.xpath(".//svg:path[contains(@id, 'wide_satin_part1')]")
        s2_parts = h2_layer.xpath(".//svg:path[contains(@id, 'wide_satin_part2')]")
        self.assertEqual(len(s1_parts), 1)
        self.assertEqual(len(s2_parts), 1)

        # Both parts are valid SatinColumn elements
        sc1 = SatinColumn(s1_parts[0])
        sc2 = SatinColumn(s2_parts[0])
        self.assertTrue(sc1.is_valid())
        self.assertTrue(sc2.is_valid())
        self.assertEqual(len(sc1.rails), 2)
        self.assertEqual(len(sc2.rails), 2)

        # Both fit strictly within 100mm hoop width
        b1 = s1_parts[0].path.bounding_box()
        b2 = s2_parts[0].path.bounding_box()
        self.assertLessEqual(b1.width, 100.0)
        self.assertLessEqual(b2.width, 100.0)

        # Pull compensation overlap: right of part 1 > left of part 2
        self.assertGreater(b1.right, b2.left)


if __name__ == "__main__":
    unittest.main()
