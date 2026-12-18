"""Tests for Ragged Edge Phase 1 across Tatami, Linear SVG Gradient, and Curved Gradient fills."""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from collections import defaultdict
from io import BytesIO
import math
import unittest

import inkex
from inkex import Group, LinearGradient, PathElement, Stop, SvgDocumentElement
from inkex.tester.svg import svg
from shapely.geometry import LineString, Point, Polygon

from lib.elements import iterate_nodes, nodes_to_elements
from lib.elements.fill_stitch import FillStitch
from lib.elements.stroke import Stroke
from lib.extensions.selection_to_ragged_edge_guide import SelectionToRaggedEdgeGuide
from lib.stitch_plan import Stitch, StitchGroup
from lib.stitches.utils.ragged_edge import (
    RAGGED_EDGE_CACHE_VERSION,
    RaggedCurvedSegment,
    RaggedEdgeConfig,
    RaggedSegment,
    compute_ragged_offset,
    filter_parallel_rows_for_ragged_edge,
    perturb_curved_segment,
    perturb_straight_segment,
    preprocess_shape_for_ragged_edge,
    route_ragged_curved_segments,
    route_ragged_straight_segments,
)
from lib.svg import PIXELS_PER_MM
from lib.svg.tags import INKSCAPE_GROUPMODE, INKSTITCH_ATTRIBS, SVG_GROUP_TAG


def _lag1_autocorr(values: list[float]) -> float:
    """Compute sample lag-1 Pearson autocorrelation of a sequence."""
    n = len(values)
    if n < 3:
        return 0.0
    mean = sum(values) / n
    num = sum((values[i] - mean) * (values[i + 1] - mean) for i in range(n - 1))
    den = sum((v - mean) ** 2 for v in values)
    if den <= 1e-12:
        return 0.0
    return num / den


def _extract_row_x_extents(stitch_groups, angle_zero=True) -> list[tuple[float, float]]:
    """Group non-travel fill stitches by row and return (min_x, max_x) per row."""
    rows: list[list] = []
    cur_row: list = []
    for sg in stitch_groups:
        for s in sg.stitches:
            if "fill_underlay" in s.tags:
                continue
            if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                if cur_row:
                    rows.append(cur_row)
                    cur_row = []
                continue
            if "fill_row_start" in s.tags:
                if cur_row:
                    rows.append(cur_row)
                cur_row = [s]
            elif "fill_row" in s.tags or "fill_row_end" in s.tags:
                cur_row.append(s)
                if "fill_row_end" in s.tags and "fill_row_start" not in s.tags:
                    rows.append(cur_row)
                    cur_row = []
    if cur_row:
        rows.append(cur_row)

    if not angle_zero:
        return [(min(s.x for s in r), max(s.x for s in r)) for r in rows if len(r) >= 2]

    # Merge fragments on the same Y coordinate if split across colors
    by_y: dict[int, list] = defaultdict(list)
    for r in rows:
        if not r:
            continue
        mean_y = sum(s.y for s in r) / len(r)
        by_y[round(mean_y * 10)].extend(r)

    extents = []
    for y_key in sorted(by_y.keys()):
        pts = by_y[y_key]
        if len(pts) >= 2:
            extents.append((min(s.x for s in pts), max(s.x for s in pts)))
    return extents


class TestRaggedEdge(unittest.TestCase):
    def setUp(self):
        self.doc: SvgDocumentElement = svg()

    def _add_svg_linear_gradient(self, grad_id: str = "rag_lin_grad") -> str:
        grad = LinearGradient(attrib={
            "id": grad_id,
            "x1": "0",
            "y1": "0",
            "x2": "1",
            "y2": "0",
        })
        grad.add(Stop(attrib={"offset": "0%", "style": "stop-color:#ff0000;stop-opacity:1"}))
        grad.add(Stop(attrib={"offset": "100%", "style": "stop-color:#0000ff;stop-opacity:1"}))
        self.doc.defs.add(grad)
        return f"url(#{grad_id})"

    def _make_rect_element(self, width: float = 160.0, height: float = 120.0, extra_attrib=None, parent=None):
        host = parent if parent is not None else self.doc
        attrib = {
            "d": f"M 0 0 L {width} 0 L {width} {height} L 0 {height} Z",
            "style": "fill:#336699;stroke:none",
            INKSTITCH_ATTRIBS["fill_underlay"]: "false",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "1.5",
            INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
        }
        if extra_attrib:
            attrib.update(extra_attrib)
        return host.add(PathElement(attrib=attrib))

    def _make_curved_gradient_rect(self, width: float = 160.0, height: float = 120.0, extra_attrib=None):
        group = self.doc.add(Group())
        attrib = {
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "1",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
        }
        if extra_attrib:
            attrib.update(extra_attrib)
        rect = self._make_rect_element(width=width, height=height, extra_attrib=attrib, parent=group)
        group.add(PathElement(attrib={
            "d": f"M 0 25 C {width * 0.3:.1f} 10, {width * 0.7:.1f} 40, {width} 25",
            "style": "stroke:#ff0000;fill:none;stroke-width:1",
        }))
        group.add(PathElement(attrib={
            "d": f"M 0 {height - 25} C {width * 0.3:.1f} {height - 10}, {width * 0.7:.1f} {height - 40}, {width} {height - 25}",
            "style": "stroke:#0000ff;fill:none;stroke-width:1",
        }))
        return group, rect

    # ------------------------------------------------------------------
    # Params & Hooks
    # ------------------------------------------------------------------

    def test_params_and_svg_tags_registered(self):
        """All 6 ragged edge attributes and FillStitch params are registered."""
        expected_attribs = [
            "ragged_edge",
            "ragged_edge_length_mm",
            "ragged_edge_style",
            "ragged_edge_direction",
            "ragged_edge_sides",
            "ragged_edge_frequency",
        ]
        for key in expected_attribs:
            self.assertIn(key, INKSTITCH_ATTRIBS)

        params = {p.name: p for p in FillStitch.get_params()}
        for key in expected_attribs:
            self.assertIn(key, params)
            self.assertEqual(str(params[key].group), "Ragged Edge")

        rect = self._make_rect_element()
        fill = FillStitch(rect)
        self.assertFalse(fill.ragged_edge)
        self.assertAlmostEqual(fill.ragged_edge_length, 2.0 * PIXELS_PER_MM)
        self.assertEqual(fill.ragged_edge_style, 0)
        self.assertEqual(fill.ragged_edge_direction, 0)
        self.assertEqual(fill.ragged_edge_sides, 0)
        self.assertAlmostEqual(fill.ragged_edge_frequency, 1.0)

    def test_parallel_edge_extension_hooks_and_clean_parallel_edges(self):
        """Future parallel-edge hooks exist, are no-ops when clean, and parallel edges stay clean."""
        shape = Polygon([(0, 0), (120, 0), (120, 80), (0, 80)])
        cfg = RaggedEdgeConfig(
            enabled=True,
            length_px=4.0 * PIXELS_PER_MM,
            style=0,
            direction=1,
            sides=0,
            random_seed="hook_test",
            parallel_mode="clean",
        )
        self.assertEqual(cfg.parallel_mode, "clean")
        self.assertIs(preprocess_shape_for_ragged_edge(shape, cfg), shape)
        dummy_rows = [[((0.0, 10.0), (120.0, 10.0))]]
        self.assertIs(filter_parallel_rows_for_ragged_edge(dummy_rows, shape, cfg), dummy_rows)

        rect = self._make_rect_element(
            width=120.0,
            height=80.0,
            extra_attrib={
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["angle"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            },
        )
        stitches = [s for sg in FillStitch(rect).to_stitch_groups(None) for s in sg.stitches]
        self.assertGreater(len(stitches), 0)
        min_y = min(s.y for s in stitches)
        max_y = max(s.y for s in stitches)
        self.assertGreaterEqual(min_y, -0.5)
        self.assertLessEqual(max_y, 80.5)

    # ------------------------------------------------------------------
    # Checklist 1: No perimeter travel between ragged tips
    # ------------------------------------------------------------------

    def _assert_no_exterior_tip_to_tip_travel(self, stitch_groups, shape):
        """Verify travel between exterior ragged tips always routes via inset anchors inside the solid core."""
        core_tol = shape.buffer(0.6)
        found_exterior_tip = False

        for sg in stitch_groups:
            stitches = sg.stitches
            n = len(stitches)
            i = 0
            while i < n:
                s = stitches[i]
                if not core_tol.contains(Point(s.x, s.y)):
                    found_exterior_tip = True

                # Detect a travel chain between two non-travel stitches
                if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                    j = i
                    while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                        j += 1
                    prev_s = stitches[i - 1] if i > 0 else None
                    next_s = stitches[j] if j < n else None
                    chain = stitches[i:j]

                    # At least one anchor stitch in the travel chain must lie inside the solid core
                    self.assertTrue(
                        any(core_tol.contains(Point(t.x, t.y)) for t in chain),
                        f"Travel chain stayed completely outside shape core: {chain}",
                    )

                    # Find the core segment inside the travel chain: no segment between two
                    # exterior travel points may exist except monotonic backtrack at start or
                    # monotonic stepout at end.
                    in_core_flags = [core_tol.contains(Point(t.x, t.y)) for t in chain]
                    first_core = in_core_flags.index(True)
                    last_core = len(in_core_flags) - 1 - in_core_flags[::-1].index(True)

                    # Every travel point between first_core and last_core must stay in core_tol
                    for k in range(first_core, last_core):
                        t1, t2 = chain[k], chain[k + 1]
                        self.assertTrue(
                            core_tol.contains(Point(t1.x, t1.y)) and core_tol.contains(Point(t2.x, t2.y)),
                            f"Core travel left solid core between {t1} and {t2}",
                        )
                        mid = LineString([(t1.x, t1.y), (t2.x, t2.y)]).interpolate(0.5, normalized=True)
                        self.assertTrue(
                            core_tol.contains(mid),
                            f"Core travel midpoint left solid core between {t1} and {t2}",
                        )

                    # Backtrack prefix (before first_core) must move monotonically inward toward shape
                    if prev_s is not None and first_core > 0:
                        backtrack_pts = [prev_s] + chain[: first_core + 1]
                        dists = [Point(p.x, p.y).distance(shape) for p in backtrack_pts]
                        for d1, d2 in zip(dists, dists[1:]):
                            self.assertLessEqual(
                                d2,
                                d1 + 1e-3,
                                f"Backtrack travel moved outward instead of inward: {backtrack_pts}",
                            )

                    # Stepout suffix (after last_core) must move monotonically outward from shape
                    if next_s is not None and last_core < len(chain) - 1:
                        stepout_pts = chain[last_core:] + [next_s]
                        dists = [Point(p.x, p.y).distance(shape) for p in stepout_pts]
                        for d1, d2 in zip(dists, dists[1:]):
                            self.assertGreaterEqual(
                                d2,
                                d1 - 1e-3,
                                f"Stepout travel moved inward instead of outward: {stepout_pts}",
                            )

                    i = j
                    continue

                # Also guard against a direct non-travel jump from one exterior tip to another
                # with no travel stitches in between
                if i + 1 < n:
                    s_next = stitches[i + 1]
                    if (
                        "fill_row_end" in s.tags
                        and "fill_row_start" in s_next.tags
                        and "travel" not in s.tags
                        and "travel" not in s_next.tags
                        and not core_tol.contains(Point(s.x, s.y))
                        and not core_tol.contains(Point(s_next.x, s_next.y))
                    ):
                        self.fail(f"Direct exterior tip-to-tip jump without inset anchor: {s} -> {s_next}")

                i += 1

        self.assertTrue(found_exterior_tip, "Expected outward ragged tips outside shape for this test")

    def test_no_perimeter_travel_between_ragged_tips_all_paths(self):
        """With direction=1 and length=5mm, travel steps via inset anchors inside core, never tip-to-tip."""
        shape_poly = Polygon([(0, 0), (160, 0), (160, 120), (0, 120)])
        grad_url = self._add_svg_linear_gradient("no_perim_grad")

        # 1. Tatami Fill
        rect_tatami = self._make_rect_element(extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["random_seed"]: "travel_tatami",
        })
        self._assert_no_exterior_tip_to_tip_travel(FillStitch(rect_tatami).to_stitch_groups(None), shape_poly)

        # 2. Linear SVG Gradient - Fixed Angle
        rect_lin_fixed = self._make_rect_element(extra_attrib={
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["random_seed"]: "travel_lin_fixed",
        })
        self._assert_no_exterior_tip_to_tip_travel(FillStitch(rect_lin_fixed).to_stitch_groups(None), shape_poly)

        # 3. Linear SVG Gradient - Follow
        rect_lin_follow = self._make_rect_element(extra_attrib={
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["random_seed"]: "travel_lin_follow",
        })
        self._assert_no_exterior_tip_to_tip_travel(FillStitch(rect_lin_follow).to_stitch_groups(None), shape_poly)

        # 4. Curved Gradient - Follow Curves
        _, rect_curv_follow = self._make_curved_gradient_rect(extra_attrib={
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["random_seed"]: "travel_curv_follow",
        })
        self._assert_no_exterior_tip_to_tip_travel(FillStitch(rect_curv_follow).to_stitch_groups(None), shape_poly)

        # 5. Curved Gradient - Fixed Angle
        _, rect_curv_fixed = self._make_curved_gradient_rect(extra_attrib={
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["angle"]: "45",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["random_seed"]: "travel_curv_fixed",
        })
        self._assert_no_exterior_tip_to_tip_travel(FillStitch(rect_curv_fixed).to_stitch_groups(None), shape_poly)

    # ------------------------------------------------------------------
    # Checklist 2: Stitch length along long outward tip extensions
    # ------------------------------------------------------------------

    def test_long_outward_tips_subdivided_straight_and_curved(self):
        """Outward 8mm tip extensions are subdivided to <= max_stitch_length (4mm) in both routers."""
        max_len_px = 4.0 * PIXELS_PER_MM
        tol_px = 0.25 * PIXELS_PER_MM
        shape = Polygon([(0, 0), (160, 0), (160, 120), (0, 120)])

        class MockFill:
            angle = 0.0
            row_spacing = 1.5 * PIXELS_PER_MM
            max_stitch_length = max_len_px
            staggers = 4
            skip_last = False
            enable_random_stitch_length = False
            random_stitch_length_jitter = 0.1
            random_seed = "long_tip_test"
            running_stitch_length = 2.5 * PIXELS_PER_MM
            running_stitch_tolerance = 0.2 * PIXELS_PER_MM

        fill = MockFill()
        cfg = RaggedEdgeConfig(
            enabled=True,
            length_px=8.0 * PIXELS_PER_MM,
            style=0,
            direction=1,
            sides=0,
            random_seed="long_tip_test",
        )

        # Straight segments
        straight_segs = [
            perturb_straight_segment((0.0, y), (160.0, y), idx, 0.0, shape, cfg, fill.row_spacing)
            for idx, y in enumerate(range(10, 110, 6))
        ]
        self.assertTrue(any(seg.pt_b[0] > 160.0 + 5.0 * PIXELS_PER_MM for seg in straight_segs))
        straight_stitches = route_ragged_straight_segments(straight_segs, shape, fill)
        self.assertGreater(len(straight_stitches), 10)
        for s1, s2 in zip(straight_stitches, straight_stitches[1:]):
            seg_len = math.hypot(s2.x - s1.x, s2.y - s1.y)
            self.assertLessEqual(
                seg_len,
                max_len_px + tol_px,
                f"Straight router emitted oversized stitch {seg_len / PIXELS_PER_MM:.2f}mm",
            )

        # Curved segments
        curved_segs = []
        for idx, y in enumerate(range(10, 110, 6)):
            curve = LineString([(0.0, float(y)), (80.0, float(y) + 5.0), (160.0, float(y))])
            curved_segs.append(perturb_curved_segment(curve, idx, shape, cfg, fill.row_spacing))
        self.assertTrue(any(seg.line.coords[-1][0] > 160.0 + 5.0 * PIXELS_PER_MM for seg in curved_segs))
        curved_stitches = route_ragged_curved_segments(curved_segs, shape, fill)
        self.assertGreater(len(curved_stitches), 10)
        for s1, s2 in zip(curved_stitches, curved_stitches[1:]):
            seg_len = math.hypot(s2.x - s1.x, s2.y - s1.y)
            self.assertLessEqual(
                seg_len,
                max_len_px + tol_px,
                f"Curved router emitted oversized stitch {seg_len / PIXELS_PER_MM:.2f}mm",
            )

    # ------------------------------------------------------------------
    # Checklist 3: Automatic underlay inset
    # ------------------------------------------------------------------

    def test_underlay_automatic_inset_by_direction(self):
        """Underlay stays recessed inside retracted ragged valleys + 0.5mm margin for all directions."""
        length_mm = 4.0
        length_px = length_mm * PIXELS_PER_MM
        margin_px = 0.5 * PIXELS_PER_MM
        width = 160.0
        height = 120.0
        shape = Polygon([(0, 0), (width, 0), (width, height), (0, height)])

        def get_underlay_bounds(direction: int):
            rect = self._make_rect_element(
                width=width,
                height=height,
                extra_attrib={
                    INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "true",
                    INKSTITCH_ATTRIBS["fill_underlay_angle"]: "0",
                    INKSTITCH_ATTRIBS["fill_underlay_inset_mm"]: "0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: str(length_mm),
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: str(direction),
                },
            )
            fill = FillStitch(rect)
            u_shape = fill.underlay_shape(shape)
            u_groups = [sg for sg in fill.to_stitch_groups(None) if any("fill_underlay" in s.tags for s in sg.stitches)]
            u_stitches = [s for sg in u_groups for s in sg.stitches]
            self.assertGreater(len(u_stitches), 0)
            return u_shape, u_stitches

        # Centered (direction=0): extra inset = 0.5 * 4mm + 0.5mm = 2.5mm
        u_shape_0, u_stitches_0 = get_underlay_bounds(0)
        expected_0 = 0.5 * length_px + margin_px
        self.assertAlmostEqual(u_shape_0.bounds[0], expected_0, delta=0.5)
        self.assertAlmostEqual(u_shape_0.bounds[2], width - expected_0, delta=0.5)
        self.assertGreaterEqual(min(s.x for s in u_stitches_0), expected_0 - 0.5)
        self.assertLessEqual(max(s.x for s in u_stitches_0), width - expected_0 + 0.5)

        # Inward only (direction=2): extra inset = 4mm + 0.5mm = 4.5mm
        u_shape_2, u_stitches_2 = get_underlay_bounds(2)
        expected_2 = length_px + margin_px
        self.assertAlmostEqual(u_shape_2.bounds[0], expected_2, delta=0.5)
        self.assertAlmostEqual(u_shape_2.bounds[2], width - expected_2, delta=0.5)
        self.assertGreaterEqual(min(s.x for s in u_stitches_2), expected_2 - 0.5)
        self.assertLessEqual(max(s.x for s in u_stitches_2), width - expected_2 + 0.5)

        # Outward only (direction=1): 0.5mm safety margin inside shape
        u_shape_1, u_stitches_1 = get_underlay_bounds(1)
        expected_1 = margin_px
        self.assertAlmostEqual(u_shape_1.bounds[0], expected_1, delta=0.5)
        self.assertAlmostEqual(u_shape_1.bounds[2], width - expected_1, delta=0.5)
        self.assertGreaterEqual(min(s.x for s in u_stitches_1), expected_1 - 0.5)
        self.assertLess(min(s.x for s in u_stitches_1), 0.5 * length_px)
        self.assertLessEqual(max(s.x for s in u_stitches_1), width - expected_1 + 0.5)
        self.assertGreater(max(s.x for s in u_stitches_1), width - 0.5 * length_px)

    # ------------------------------------------------------------------
    # Checklist 4: All 5 fill paths work cleanly
    # ------------------------------------------------------------------

    def test_all_5_fill_paths_with_ragged_edge(self):
        """All 5 fill paths produce valid stitch groups with ragged edge variation."""
        grad_url = self._add_svg_linear_gradient("all5_grad")
        common = {
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "3.5",
            INKSTITCH_ATTRIBS["ragged_edge_style"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "0",
            INKSTITCH_ATTRIBS["random_seed"]: "all5_seed",
        }

        # 1. Curved Gradient - Follow Curves
        _, rect1 = self._make_curved_gradient_rect(extra_attrib={
            **common,
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
        })
        sg1 = FillStitch(rect1).to_stitch_groups(None)
        self.assertGreaterEqual(len(sg1), 2)
        self.assertGreater(sum(len(g.stitches) for g in sg1), 20)

        # 2. Curved Gradient - Fixed Angle (90 and 45)
        for angle in ("90", "45"):
            _, rect2 = self._make_curved_gradient_rect(extra_attrib={
                **common,
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                INKSTITCH_ATTRIBS["angle"]: angle,
            })
            sg2 = FillStitch(rect2).to_stitch_groups(None)
            self.assertGreaterEqual(len(sg2), 2)
            self.assertGreater(sum(len(g.stitches) for g in sg2), 20)

        # 3. Linear SVG Gradient - Follow
        rect3 = self._make_rect_element(extra_attrib={
            **common,
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
        })
        sg3 = FillStitch(rect3).to_stitch_groups(None)
        self.assertGreaterEqual(len(sg3), 2)
        self.assertGreater(sum(len(g.stitches) for g in sg3), 20)

        # 4. Linear SVG Gradient - Fixed Angle (45)
        rect4 = self._make_rect_element(extra_attrib={
            **common,
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["angle"]: "45",
        })
        sg4 = FillStitch(rect4).to_stitch_groups(None)
        self.assertGreaterEqual(len(sg4), 2)
        self.assertGreater(sum(len(g.stitches) for g in sg4), 20)

        # 5. Tatami Fill
        rect5 = self._make_rect_element(extra_attrib={
            **common,
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
        })
        sg5 = FillStitch(rect5).to_stitch_groups(None)
        self.assertEqual(len(sg5), 1)
        self.assertGreater(len(sg5[0].stitches), 20)

    # ------------------------------------------------------------------
    # Checklist 5: Style, Direction, Sides, Edge Guide, Seed, Cache, Non-ragged
    # ------------------------------------------------------------------

    def test_style_feathered_vs_tufted_variation_and_autocorrelation(self):
        """Feathered and Tufted both vary endpoints, and Tufted has higher neighbor-row autocorrelation."""
        row_spacing = 0.5 * PIXELS_PER_MM
        cfg_feather = RaggedEdgeConfig(
            enabled=True, length_px=4.0 * PIXELS_PER_MM, style=0, direction=0, random_seed="style_cmp"
        )
        cfg_tufted = RaggedEdgeConfig(
            enabled=True, length_px=4.0 * PIXELS_PER_MM, style=1, direction=0, frequency=1.0, random_seed="style_cmp"
        )

        feather_vals = [compute_ragged_offset(i, 0, cfg_feather, row_spacing) for i in range(120)]
        tufted_vals = [compute_ragged_offset(i, 0, cfg_tufted, row_spacing) for i in range(120)]

        # Both must have measurable variation
        self.assertGreater(max(feather_vals) - min(feather_vals), 2.0 * PIXELS_PER_MM)
        self.assertGreater(max(tufted_vals) - min(tufted_vals), 1.5 * PIXELS_PER_MM)

        # Tufted must have substantially higher lag-1 autocorrelation than Feathered
        ac_feather = _lag1_autocorr(feather_vals)
        ac_tufted = _lag1_autocorr(tufted_vals)
        self.assertGreater(ac_tufted, ac_feather + 0.3)

        # Also verify end-to-end on Tatami Fill
        rect_f = self._make_rect_element(width=140.0, height=160.0, extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_style"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["random_seed"]: "e2e_style",
        })
        rect_t = self._make_rect_element(width=140.0, height=160.0, extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_style"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge_frequency"]: "1.0",
            INKSTITCH_ATTRIBS["random_seed"]: "e2e_style",
        })
        right_f = [hi for _, hi in _extract_row_x_extents(FillStitch(rect_f).to_stitch_groups(None))]
        right_t = [hi for _, hi in _extract_row_x_extents(FillStitch(rect_t).to_stitch_groups(None))]
        self.assertGreater(len(right_f), 30)
        self.assertGreater(len(right_t), 30)
        self.assertGreater(_lag1_autocorr(right_t), _lag1_autocorr(right_f) + 0.25)

    def test_direction_modes(self):
        """Outward extends past boundary, Inward stays inside, Centered has both."""
        width = 160.0
        height = 120.0
        shape = Polygon([(0, 0), (width, 0), (width, height), (0, height)])

        def run_dir(direction: int):
            rect = self._make_rect_element(width=width, height=height, extra_attrib={
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["angle"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: str(direction),
                INKSTITCH_ATTRIBS["random_seed"]: "dir_test",
            })
            sgs = FillStitch(rect).to_stitch_groups(None)
            stitches = [s for sg in sgs for s in sg.stitches]
            extents = _extract_row_x_extents(sgs)
            return stitches, extents

        # Outward only (direction=1)
        stitches_out, ext_out = run_dir(1)
        self.assertLess(min(s.x for s in stitches_out), -1.0)
        self.assertGreater(max(s.x for s in stitches_out), width + 1.0)
        self.assertTrue(all(lo <= 0.1 and hi >= width - 0.1 for lo, hi in ext_out))

        # Inward only (direction=2)
        stitches_in, ext_in = run_dir(2)
        buffered = shape.buffer(0.1)
        self.assertTrue(all(buffered.contains(Point(s.x, s.y)) for s in stitches_in))
        self.assertTrue(any(lo > 2.0 for lo, _ in ext_in))
        self.assertTrue(any(hi < width - 2.0 for _, hi in ext_in))

        # Centered (direction=0)
        stitches_cen, ext_cen = run_dir(0)
        self.assertGreater(max(s.x for s in stitches_cen), width + 1.0)
        self.assertLess(min(s.x for s in stitches_cen), -1.0)
        self.assertTrue(any(hi < width - 1.0 for _, hi in ext_cen))
        self.assertTrue(any(lo > 1.0 for lo, _ in ext_cen))

    def test_sides_start_only_and_end_only(self):
        """sides=1 varies start side only; sides=2 varies end side only."""
        width = 160.0
        height = 120.0

        rect_start = self._make_rect_element(width=width, height=height, extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_sides"]: "1",
            INKSTITCH_ATTRIBS["random_seed"]: "sides_test",
        })
        ext_start = _extract_row_x_extents(FillStitch(rect_start).to_stitch_groups(None))
        lefts_1 = [lo for lo, _ in ext_start]
        rights_1 = [hi for _, hi in ext_start]
        self.assertGreater(max(lefts_1) - min(lefts_1), 2.0 * PIXELS_PER_MM)
        self.assertLess(max(rights_1) - min(rights_1), 0.5)
        self.assertTrue(all(abs(r - width) < 0.5 for r in rights_1))

        rect_end = self._make_rect_element(width=width, height=height, extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
            INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
            INKSTITCH_ATTRIBS["random_seed"]: "sides_test",
        })
        ext_end = _extract_row_x_extents(FillStitch(rect_end).to_stitch_groups(None))
        lefts_2 = [lo for lo, _ in ext_end]
        rights_2 = [hi for _, hi in ext_end]
        self.assertLess(max(lefts_2) - min(lefts_2), 0.5)
        self.assertTrue(all(abs(l - 0.0) < 0.5 for l in lefts_2))
        self.assertGreater(max(rights_2) - min(rights_2), 2.0 * PIXELS_PER_MM)

    def test_edge_guide_filtering_and_curved_gradient_exclusion(self):
        """sides=3 feathers only near data-ragged-edge-guide='true' and curved gradient ignores it."""
        width = 160.0
        height = 120.0
        group, rect = self._make_curved_gradient_rect(
            width=width,
            height=height,
            extra_attrib={
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                INKSTITCH_ATTRIBS["angle"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: "1",
                INKSTITCH_ATTRIBS["ragged_edge_sides"]: "3",
                INKSTITCH_ATTRIBS["random_seed"]: "guide_test",
            },
        )
        # Add a ragged edge guide along the RIGHT edge only (x = 160)
        group.add(PathElement(attrib={
            "id": "my_ragged_selector",
            "data-ragged-edge-guide": "true",
            "d": f"M {width} 0 L {width} {height}",
            "style": "stroke:#00ff00;fill:none;stroke-width:1",
        }))

        fill = FillStitch(rect)
        # Must NOT confuse green ragged edge guide with curved gradient color guides
        curved_guides = fill.get_curved_gradient_guides()
        self.assertEqual(len(curved_guides), 2)
        curved_colors = {str(c).lower() for _, c in curved_guides}
        self.assertFalse(any("00ff00" in c or "lime" in c or "green" in c for c in curved_colors))

        ragged_guides = fill.get_ragged_edge_guides()
        self.assertEqual(len(ragged_guides), 1)

        sgs = fill.to_stitch_groups(None)
        extents = _extract_row_x_extents(sgs)
        lefts = [lo for lo, _ in extents]
        rights = [hi for _, hi in extents]
        # Left edge far from guide stays clean; right edge near guide feathers outward
        self.assertTrue(all(abs(l - 0.0) < 0.5 for l in lefts))
        self.assertGreater(max(rights) - width, 2.0 * PIXELS_PER_MM)

    def test_random_seed_determinism_and_variation(self):
        """Same random_seed yields identical stitches; different seeds yield different endpoints."""
        def run_with_seed(seed: str):
            rect = self._make_rect_element(extra_attrib={
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["angle"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["random_seed"]: seed,
            })
            return [(round(s.x, 4), round(s.y, 4)) for sg in FillStitch(rect).to_stitch_groups(None) for s in sg.stitches]

        a1 = run_with_seed("seed_alpha")
        a2 = run_with_seed("seed_alpha")
        b1 = run_with_seed("seed_beta")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, b1)

    def test_cache_key_invalidation_on_params_and_edge_guide(self):
        """get_cache_key changes when ragged params or the ragged edge guide path change."""
        group = self.doc.add(Group())
        rect = self._make_rect_element(
            parent=group,
            extra_attrib={
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["ragged_edge"]: "false",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "2.0",
                INKSTITCH_ATTRIBS["ragged_edge_style"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge_sides"]: "3",
                INKSTITCH_ATTRIBS["ragged_edge_frequency"]: "1.0",
            },
        )
        guide = group.add(PathElement(attrib={
            "data-ragged-edge-guide": "true",
            "d": "M 160 0 L 160 120",
            "style": "stroke:#00ff00;fill:none;stroke-width:1",
        }))

        keys = [FillStitch(rect).get_cache_key(None, None)]
        mutations = [
            (INKSTITCH_ATTRIBS["ragged_edge"], "true"),
            (INKSTITCH_ATTRIBS["ragged_edge_length_mm"], "5.0"),
            (INKSTITCH_ATTRIBS["ragged_edge_style"], "1"),
            (INKSTITCH_ATTRIBS["ragged_edge_direction"], "1"),
            (INKSTITCH_ATTRIBS["ragged_edge_frequency"], "2.5"),
            (INKSTITCH_ATTRIBS["ragged_edge_sides"], "0"),
            (INKSTITCH_ATTRIBS["ragged_edge_sides"], "3"),
        ]
        for attr, val in mutations:
            rect.set(attr, val)
            new_key = FillStitch(rect).get_cache_key(None, None)
            self.assertNotEqual(keys[-1], new_key, f"Cache key did not change after setting {attr}={val}")
            keys.append(new_key)

        guide.set("d", "M 0 0 L 0 120")
        guide_changed_key = FillStitch(rect).get_cache_key(None, None)
        self.assertNotEqual(keys[-1], guide_changed_key)

    def test_ragged_edge_disabled_preserves_standard_behavior(self):
        """ragged_edge=false produces identical stitches to an element without ragged attributes."""
        grad_url = self._add_svg_linear_gradient("non_ragged_grad")

        # Tatami comparison
        base_t = self._make_rect_element(extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["random_seed"]: "same",
        })
        off_t = self._make_rect_element(extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["random_seed"]: "same",
            INKSTITCH_ATTRIBS["ragged_edge"]: "false",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "6.0",
        })
        pts_base_t = [(s.x, s.y, tuple(s.tags)) for sg in FillStitch(base_t).to_stitch_groups(None) for s in sg.stitches]
        pts_off_t = [(s.x, s.y, tuple(s.tags)) for sg in FillStitch(off_t).to_stitch_groups(None) for s in sg.stitches]
        self.assertEqual(pts_base_t, pts_off_t)

        # Linear Fixed Angle comparison
        base_g = self._make_rect_element(extra_attrib={
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["angle"]: "45",
            INKSTITCH_ATTRIBS["random_seed"]: "same",
        })
        off_g = self._make_rect_element(extra_attrib={
            "style": f"fill:{grad_url};stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "0",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["angle"]: "45",
            INKSTITCH_ATTRIBS["random_seed"]: "same",
            INKSTITCH_ATTRIBS["ragged_edge"]: "false",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "6.0",
        })
        pts_base_g = [(s.x, s.y, tuple(s.tags)) for sg in FillStitch(base_g).to_stitch_groups(None) for s in sg.stitches]
        pts_off_g = [(s.x, s.y, tuple(s.tags)) for sg in FillStitch(off_g).to_stitch_groups(None) for s in sg.stitches]
        self.assertEqual(pts_base_g, pts_off_g)

    # ------------------------------------------------------------------
    # Checklist 6: Inset Core Travel Routing & Narrow-Bridge Fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _signed_distance_in_shape(pt: Point, shape: Polygon) -> float:
        dist = pt.distance(shape.exterior)
        return dist if shape.contains(pt) else -dist

    def _assert_concave_travel_recessed_in_core(
        self,
        stitch_groups,
        shape: Polygon,
        expected_core_margin: float,
        require_cross_notch: bool = True,
    ):
        """Verify inter-region / cross-notch travel stays recessed inside the solid core."""
        core_tol = shape.buffer(-expected_core_margin)
        self.assertFalse(core_tol.is_empty)
        found_long_core_travel = False
        found_cross_notch_core_travel = False

        for sg in stitch_groups:
            stitches = sg.stitches
            n = len(stitches)
            i = 0
            while i < n:
                s = stitches[i]
                if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                    j = i
                    while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                        j += 1
                    prev_s = stitches[i - 1] if i > 0 else None
                    next_s = stitches[j] if j < n else None
                    chain = stitches[i:j]

                    jump_dist = (
                        math.hypot(next_s.x - prev_s.x, next_s.y - prev_s.y)
                        if prev_s is not None and next_s is not None
                        else 0.0
                    )
                    crosses_notch = (
                        jump_dist > 25.0
                        and not LineString([(prev_s.x, prev_s.y), (next_s.x, next_s.y)]).within(shape.buffer(1.0))
                    )

                    in_core_flags = [core_tol.contains(Point(t.x, t.y)) for t in chain]
                    if jump_dist > 25.0 or crosses_notch:
                        self.assertTrue(
                            any(in_core_flags),
                            f"Long/cross-notch travel never entered inset core (margin={expected_core_margin:.2f}): {chain}",
                        )

                    if any(in_core_flags):
                        first_core = in_core_flags.index(True)
                        last_core = len(in_core_flags) - 1 - in_core_flags[::-1].index(True)
                        if jump_dist > 40.0 and last_core - first_core >= 2:
                            found_long_core_travel = True
                        if crosses_notch and last_core - first_core >= 2:
                            found_cross_notch_core_travel = True

                        # All inter-row / inter-region travel between core entry and exit must stay in core_tol
                        for k in range(first_core, last_core):
                            t1, t2 = chain[k], chain[k + 1]
                            self.assertTrue(
                                core_tol.contains(Point(t1.x, t1.y)) and core_tol.contains(Point(t2.x, t2.y)),
                                f"Core travel left solid core between {t1} and {t2}",
                            )
                            mid = LineString([(t1.x, t1.y), (t2.x, t2.y)]).interpolate(0.5, normalized=True)
                            self.assertTrue(
                                core_tol.contains(mid),
                                f"Core travel midpoint left solid core between {t1} and {t2}",
                            )

                    i = j
                    continue
                i += 1

        self.assertTrue(
            found_long_core_travel,
            "Expected multi-stitch inter-region travel inside the solid core for the U-shape",
        )
        if require_cross_notch:
            self.assertTrue(
                found_cross_notch_core_travel,
                "Expected multi-stitch cross-notch travel inside the solid core for the U-shape",
            )

    def test_concave_u_shape_travel_stays_recessed_in_solid_core(self):
        """Across Tatami, Linear Gradient, and Curved Gradient (dir 0/1/2), U-shape travel stays recessed in solid core."""
        u_path = "M 0 0 L 60 0 L 60 100 L 140 100 L 140 0 L 200 0 L 200 160 L 0 160 Z"
        u_shape = Polygon([(0, 0), (60, 0), (60, 100), (140, 100), (140, 0), (200, 0), (200, 160), (0, 160)])
        length_mm = 4.0
        length_px = length_mm * PIXELS_PER_MM

        grad = LinearGradient(attrib={"id": "u_vert_grad", "x1": "0", "y1": "0", "x2": "0", "y2": "1"})
        grad.add(Stop(attrib={"offset": "0%", "style": "stop-color:#ff0000;stop-opacity:1"}))
        grad.add(Stop(attrib={"offset": "100%", "style": "stop-color:#0000ff;stop-opacity:1"}))
        self.doc.defs.add(grad)
        grad_url = "url(#u_vert_grad)"
        prev_bottom_left = StitchGroup(color="#000000", stitches=[Stitch(15.0, 150.0)])

        for direction in (0, 1, 2):
            valley_depth = {0: 0.5 * length_px, 1: 0.0, 2: length_px}[direction]
            expected_core_margin = valley_depth + 0.5 * PIXELS_PER_MM
            common = {
                INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                INKSTITCH_ATTRIBS["row_spacing_mm"]: "1.5",
                INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: str(length_mm),
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: str(direction),
                INKSTITCH_ATTRIBS["random_seed"]: f"u_core_dir_{direction}",
            }

            # 1. Tatami Fill (default start + bottom-left start forcing arm-to-arm cross-notch travel)
            el_tatami = self.doc.add(PathElement(attrib={
                "d": u_path,
                "style": "fill:#336699;stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["angle"]: "0",
                **common,
            }))

            # 2. Linear SVG Gradient - Follow
            el_lin_follow = self.doc.add(PathElement(attrib={
                "d": u_path,
                "style": f"fill:{grad_url};stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                INKSTITCH_ATTRIBS["gradient_type"]: "0",
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
                **common,
            }))

            # 3. Linear SVG Gradient - Fixed Angle
            el_lin_fixed = self.doc.add(PathElement(attrib={
                "d": u_path,
                "style": f"fill:{grad_url};stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                INKSTITCH_ATTRIBS["gradient_type"]: "0",
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                INKSTITCH_ATTRIBS["angle"]: "0",
                **common,
            }))

            # 4. Curved Gradient - Follow Curves
            grp_cf = self.doc.add(Group())
            el_curv_follow = grp_cf.add(PathElement(attrib={
                "d": u_path,
                "style": "fill:#336699;stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                INKSTITCH_ATTRIBS["gradient_type"]: "1",
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
                **common,
            }))
            grp_cf.add(PathElement(attrib={"d": "M 0 30 C 60 15, 140 45, 200 30", "style": "stroke:#ff0000;fill:none"}))
            grp_cf.add(PathElement(attrib={"d": "M 0 130 C 60 145, 140 115, 200 130", "style": "stroke:#0000ff;fill:none"}))

            # 5. Curved Gradient - Fixed Angle
            grp_cx = self.doc.add(Group())
            el_curv_fixed = grp_cx.add(PathElement(attrib={
                "d": u_path,
                "style": "fill:#336699;stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                INKSTITCH_ATTRIBS["gradient_type"]: "1",
                INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                INKSTITCH_ATTRIBS["angle"]: "0",
                **common,
            }))
            grp_cx.add(PathElement(attrib={"d": "M 0 30 C 60 15, 140 45, 200 30", "style": "stroke:#ff0000;fill:none"}))
            grp_cx.add(PathElement(attrib={"d": "M 0 130 C 60 145, 140 115, 200 130", "style": "stroke:#0000ff;fill:none"}))

            cases = [
                ("tatami_default", el_tatami, None, False),
                ("tatami_cross_notch", el_tatami, prev_bottom_left, True),
                ("lin_follow", el_lin_follow, None, True),
                ("lin_fixed", el_lin_fixed, None, True),
                ("curv_follow_default", el_curv_follow, None, False),
                ("curv_follow_cross_notch", el_curv_follow, prev_bottom_left, True),
                ("curv_fixed", el_curv_fixed, None, True),
            ]
            for name, el, prev_sg, req_cross in cases:
                with self.subTest(fill_mode=name, direction=direction):
                    sgs = FillStitch(el).to_stitch_groups(prev_sg)
                    self.assertGreater(sum(len(sg.stitches) for sg in sgs), 20)
                    self._assert_concave_travel_recessed_in_core(
                        sgs, u_shape, expected_core_margin, require_cross_notch=req_cross
                    )

    def test_centered_and_inward_anchors_past_deepest_ragged_valley(self):
        """Straight and curved anchors sit at least valley_depth + 0.5mm inside shape.exterior even when delta < 0."""
        width = 160.0
        height = 120.0
        shape = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
        length_px = 4.0 * PIXELS_PER_MM
        row_spacing = 1.5 * PIXELS_PER_MM

        for direction in (0, 2):
            valley_depth = 0.5 * length_px if direction == 0 else length_px
            min_inset = valley_depth + 0.5 * PIXELS_PER_MM
            cfg = RaggedEdgeConfig(
                enabled=True,
                length_px=length_px,
                style=0,
                direction=direction,
                sides=0,
                random_seed=f"anchor_depth_{direction}",
            )

            straight_retracted = False
            curved_retracted = False
            for row_idx, y in enumerate(range(25, 96, 5)):
                s_seg = perturb_straight_segment((0.0, float(y)), (width, float(y)), row_idx, 0.0, shape, cfg, row_spacing)
                if s_seg.pt_a[0] > 0.5 or s_seg.pt_b[0] < width - 0.5:
                    straight_retracted = True
                pa = Point(s_seg.anchor_a)
                pb = Point(s_seg.anchor_b)
                self.assertTrue(shape.contains(pa), f"Straight anchor_a outside shape for dir={direction}, row={row_idx}")
                self.assertTrue(shape.contains(pb), f"Straight anchor_b outside shape for dir={direction}, row={row_idx}")
                self.assertGreaterEqual(pa.distance(shape.exterior), min_inset - 1e-4)
                self.assertGreaterEqual(pb.distance(shape.exterior), min_inset - 1e-4)

                curve = LineString([(0.0, float(y)), (width * 0.5, float(y) + 6.0), (width, float(y))])
                c_seg = perturb_curved_segment(curve, row_idx, shape, cfg, row_spacing)
                if c_seg.line.coords[0][0] > 0.5 or c_seg.line.coords[-1][0] < width - 0.5:
                    curved_retracted = True
                cs = Point(c_seg.anchor_start)
                ce = Point(c_seg.anchor_end)
                self.assertTrue(shape.contains(cs), f"Curved anchor_start outside shape for dir={direction}, row={row_idx}")
                self.assertTrue(shape.contains(ce), f"Curved anchor_end outside shape for dir={direction}, row={row_idx}")
                self.assertGreaterEqual(cs.distance(shape.exterior), min_inset - 1e-4)
                self.assertGreaterEqual(ce.distance(shape.exterior), min_inset - 1e-4)

            self.assertTrue(straight_retracted, f"Expected retracted rows (delta < 0) for straight dir={direction}")
            self.assertTrue(curved_retracted, f"Expected retracted rows (delta < 0) for curved dir={direction}")

    def test_narrow_bridge_concave_fallback(self):
        """A concave barbell with a bridge narrower than 2*core_inset falls back cleanly to a smaller inset core."""
        # Two 60x100 lobes connected by a 20px-tall bridge (y in [40, 60]), narrower than 2*4.8mm (~36.3px)
        # while wider than 2*(0.35*4.8mm) (~12.7px), plus an ultra-narrow 2px bridge case.
        for bridge_half_h, expect_smaller_core in ((10.0, True), (1.0, False)):
            y_lo = 50.0 - bridge_half_h
            y_hi = 50.0 + bridge_half_h
            d_path = (
                f"M 0 0 L 60 0 L 60 {y_lo} L 120 {y_lo} L 120 0 L 180 0 "
                f"L 180 100 L 120 100 L 120 {y_hi} L 60 {y_hi} L 60 100 L 0 100 Z"
            )
            shape = Polygon([
                (0, 0), (60, 0), (60, y_lo), (120, y_lo), (120, 0), (180, 0),
                (180, 100), (120, 100), (120, y_hi), (60, y_hi), (60, 100), (0, 100),
            ])
            cfg = RaggedEdgeConfig(
                enabled=True,
                length_px=4.0 * PIXELS_PER_MM,
                style=0,
                direction=2,
                sides=0,
                random_seed="narrow_bridge",
            )
            # Confirm the full core_inset indeed pinches off the bridge into separate components
            pinched = shape.buffer(-cfg.core_inset_px())
            self.assertGreater(len(list(getattr(pinched, "geoms", [pinched]))), 1)

            el = self.doc.add(PathElement(attrib={
                "d": d_path,
                "style": "fill:#336699;stroke:none",
                INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                INKSTITCH_ATTRIBS["row_spacing_mm"]: "1.5",
                INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["angle"]: "0",
                INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                INKSTITCH_ATTRIBS["ragged_edge_direction"]: "2",
                INKSTITCH_ATTRIBS["random_seed"]: "narrow_bridge",
            }))
            sgs = FillStitch(el).to_stitch_groups(None)
            stitches = [s for sg in sgs for s in sg.stitches]
            self.assertGreater(len(stitches), 20)
            for s in stitches:
                self.assertTrue(math.isfinite(s.x) and math.isfinite(s.y))

            # Cross-bridge travel between lobes (x in [65, 115]) must stay inside the smaller inset core (or shape)
            bridge_travel = [
                s for s in stitches
                if "travel" in s.tags and 65.0 <= s.x <= 115.0
            ]
            if expect_smaller_core:
                self.assertGreater(len(bridge_travel), 0, "Expected travel stitches crossing the narrow bridge")
                smaller_core = shape.buffer(-(cfg.core_inset_px() * 0.35 - 0.5))
                for s in bridge_travel:
                    self.assertTrue(
                        smaller_core.contains(Point(s.x, s.y)),
                        f"Bridge travel {s} left smaller fallback inset core",
                    )
            else:
                shape_tol = shape.buffer(0.25)
                for s in bridge_travel:
                    self.assertTrue(
                        shape_tol.contains(Point(s.x, s.y)),
                        f"Ultra-narrow bridge travel {s} left shape",
                    )

    @staticmethod
    def _make_circle_d(cx: float, cy: float, r: float, n: int = 32) -> str:
        pts = [
            (cx + r * math.cos(2.0 * math.pi * i / n), cy + r * math.sin(2.0 * math.pi * i / n))
            for i in range(n)
        ]
        return "M " + " L ".join(f"{x:.3f} {y:.3f}" for x, y in pts) + " Z"

    @staticmethod
    def _make_rounded_rect_d(x: float, y: float, w: float, h: float, rx: float) -> str:
        return (
            f"M {x + rx} {y} L {x + w - rx} {y} Q {x + w} {y} {x + w} {y + rx} "
            f"L {x + w} {y + h - rx} Q {x + w} {y + h} {x + w - rx} {y + h} "
            f"L {x + rx} {y + h} Q {x} {y + h} {x} {y + h - rx} "
            f"L {x} {y + rx} Q {x} {y} {x + rx} {y} Z"
        )

    @staticmethod
    def _count_clean_left_circle_turn_travels(
        stitches: list[Stitch], cx: float, cy: float, r: float
    ) -> tuple[int, int]:
        """Count clean left-arc row ends and any travel stitches emitted on those clean turns."""
        clean_turns = 0
        clean_turn_travels = 0
        n = len(stitches)
        i = 0
        while i < n:
            s = stitches[i]
            if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                j = i
                while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                    j += 1
                if i > 0:
                    prev_s = stitches[i - 1]
                    left_x = cx - math.sqrt(max(0.0, r * r - (prev_s.y - cy) ** 2))
                    if abs(prev_s.x - left_x) < 1.5:
                        clean_turn_travels += j - i
                i = j
                continue
            if "fill_row_end" in s.tags:
                left_x = cx - math.sqrt(max(0.0, r * r - (s.y - cy) ** 2))
                if abs(s.x - left_x) < 1.5:
                    clean_turns += 1
            i += 1
        return clean_turns, clean_turn_travels

    def test_clean_edge_on_circle_and_rounded_corners_has_no_inward_travel_spikes(self):
        """Clean edges (sides=2) on circle and rounded-corner shapes emit zero inward travel spikes."""
        circle_d = self._make_circle_d(50.0, 50.0, 40.0, n=32)
        rrect_d = self._make_rounded_rect_d(0.0, 0.0, 120.0, 80.0, 20.0)

        for direction in ("0", "1", "2"):
            with self.subTest(shape="circle", fill="tatami", direction=direction):
                el = self.doc.add(PathElement(attrib={
                    "d": circle_d,
                    "style": "fill:#336699;stroke:none",
                    INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                    INKSTITCH_ATTRIBS["angle"]: "0",
                    INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
                    INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: direction,
                    INKSTITCH_ATTRIBS["random_seed"]: "clean_circle_tatami",
                }))
                stitches = [s for sg in FillStitch(el).to_stitch_groups(None) for s in sg.stitches]
                self.assertGreater(len(stitches), 50)
                clean_turns, clean_turn_travels = self._count_clean_left_circle_turn_travels(
                    stitches, 50.0, 50.0, 40.0
                )
                self.assertGreaterEqual(clean_turns, 15)
                self.assertEqual(clean_turn_travels, 0)
                self.assertEqual([s for s in stitches if "travel" in s.tags and s.x < 48.0], [])

            with self.subTest(shape="rounded_rect", fill="tatami", direction=direction):
                el = self.doc.add(PathElement(attrib={
                    "d": rrect_d,
                    "style": "fill:#336699;stroke:none",
                    INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                    INKSTITCH_ATTRIBS["angle"]: "0",
                    INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
                    INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: direction,
                    INKSTITCH_ATTRIBS["random_seed"]: "clean_rrect_tatami",
                }))
                stitches = [s for sg in FillStitch(el).to_stitch_groups(None) for s in sg.stitches]
                self.assertGreater(len(stitches), 50)
                left_travels = [s for s in stitches if "travel" in s.tags and s.x < 60.0]
                self.assertEqual(left_travels, [])

            with self.subTest(shape="circle", fill="curved_fixed", direction=direction):
                grp = self.doc.add(Group())
                el = grp.add(PathElement(attrib={
                    "d": circle_d,
                    "style": "fill:#336699;stroke:none",
                    INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                    INKSTITCH_ATTRIBS["gradient_type"]: "1",
                    INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                    INKSTITCH_ATTRIBS["angle"]: "0",
                    INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
                    INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: direction,
                    INKSTITCH_ATTRIBS["random_seed"]: "clean_circle_cg_fixed",
                }))
                grp.add(PathElement(attrib={"d": "M 10 20 L 90 20", "style": "stroke:#ff0000;fill:none"}))
                grp.add(PathElement(attrib={"d": "M 10 80 L 90 80", "style": "stroke:#0000ff;fill:none"}))
                stitches = [s for sg in FillStitch(el).to_stitch_groups(None) for s in sg.stitches]
                self.assertGreater(len(stitches), 50)
                clean_turns, clean_turn_travels = self._count_clean_left_circle_turn_travels(
                    stitches, 50.0, 50.0, 40.0
                )
                self.assertGreaterEqual(clean_turns, 10)
                self.assertEqual(clean_turn_travels, 0)
                self.assertEqual([s for s in stitches if "travel" in s.tags and s.x < 48.0], [])

            with self.subTest(shape="rounded_rect", fill="curved_fixed", direction=direction):
                grp = self.doc.add(Group())
                el = grp.add(PathElement(attrib={
                    "d": rrect_d,
                    "style": "fill:#336699;stroke:none",
                    INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                    INKSTITCH_ATTRIBS["gradient_type"]: "1",
                    INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                    INKSTITCH_ATTRIBS["angle"]: "0",
                    INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
                    INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: direction,
                    INKSTITCH_ATTRIBS["random_seed"]: "clean_rrect_cg_fixed",
                }))
                grp.add(PathElement(attrib={"d": "M 0 15 L 120 15", "style": "stroke:#ff0000;fill:none"}))
                grp.add(PathElement(attrib={"d": "M 0 65 L 120 65", "style": "stroke:#0000ff;fill:none"}))
                stitches = [s for sg in FillStitch(el).to_stitch_groups(None) for s in sg.stitches]
                self.assertGreater(len(stitches), 50)
                left_travels = [s for s in stitches if "travel" in s.tags and s.x < 60.0]
                self.assertEqual(left_travels, [])

    def test_adjacent_ragged_rows_use_minimal_overhang_not_deep_core_retreat(self):
        """Adjacent ragged rows bridge via minimal overhang (not ~4.8mm core_inset), and Curved Follow has no clean-side spikes."""
        circle_d = self._make_circle_d(50.0, 50.0, 40.0, n=32)

        def collect_travel_chains(stitches: list[Stitch]):
            chains = []
            n = len(stitches)
            i = 0
            while i < n:
                s = stitches[i]
                if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                    j = i
                    while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                        j += 1
                    prev_s = stitches[i - 1] if i > 0 else None
                    next_s = stitches[j] if j < n else None
                    chains.append((prev_s, stitches[i:j], next_s))
                    i = j
                    continue
                i += 1
            return chains

        # 1. Inward only (direction=2): no adjacent travel retreats deeper than min_neighbor_x - 1.5 px
        el_in = self.doc.add(PathElement(attrib={
            "d": circle_d,
            "style": "fill:#336699;stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["fill_underlay"]: "false",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "2",
            INKSTITCH_ATTRIBS["random_seed"]: "overhang_inward",
        }))
        stitches_in = [s for sg in FillStitch(el_in).to_stitch_groups(None) for s in sg.stitches]
        travels_in = [s for s in stitches_in if "travel" in s.tags]
        self.assertLessEqual(len(travels_in), 45)
        for prev_s, chain, next_s in collect_travel_chains(stitches_in):
            if prev_s is None or next_s is None:
                continue
            if abs(prev_s.y - next_s.y) <= 2.0 * PIXELS_PER_MM:
                min_neighbor_x = min(prev_s.x, next_s.x)
                for t in chain:
                    self.assertGreaterEqual(
                        t.x,
                        min_neighbor_x - 1.5,
                        f"Inward adjacent travel {t} retreated deeper than neighbor {min_neighbor_x:.2f}",
                    )

        # 2. Centered (direction=0): low total travel count and no ~2.8mm core_inset retreat on adjacent rows
        el_cen = self.doc.add(PathElement(attrib={
            "d": circle_d,
            "style": "fill:#336699;stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["fill_underlay"]: "false",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
            INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "0",
            INKSTITCH_ATTRIBS["random_seed"]: "overhang_centered",
        }))
        stitches_cen = [s for sg in FillStitch(el_cen).to_stitch_groups(None) for s in sg.stitches]
        travels_cen = [s for s in stitches_cen if "travel" in s.tags]
        self.assertLessEqual(len(travels_cen), 55)
        for prev_s, chain, next_s in collect_travel_chains(stitches_cen):
            if prev_s is None or next_s is None:
                continue
            if abs(prev_s.y - next_s.y) <= 2.0 * PIXELS_PER_MM:
                xb_prev = 50.0 + math.sqrt(max(0.0, 40.0 * 40.0 - (prev_s.y - 50.0) ** 2))
                xb_next = 50.0 + math.sqrt(max(0.0, 40.0 * 40.0 - (next_s.y - 50.0) ** 2))
                ref_x = min(prev_s.x, next_s.x, xb_prev, xb_next)
                for t in chain:
                    self.assertGreaterEqual(
                        t.x,
                        ref_x - 0.8 * PIXELS_PER_MM,
                        f"Centered adjacent travel {t} retreated toward core_inset past {ref_x:.2f}",
                    )

        # 3. Curved Gradient Follow Curves with sides=2: clean-side adjacent rows produce zero inward spikes
        for direction in ("0", "1", "2"):
            with self.subTest(fill="curved_follow", direction=direction):
                grp = self.doc.add(Group())
                el_cf = grp.add(PathElement(attrib={
                    "d": circle_d,
                    "style": "fill:#336699;stroke:none",
                    INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
                    INKSTITCH_ATTRIBS["gradient_type"]: "1",
                    INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "0",
                    INKSTITCH_ATTRIBS["fill_underlay"]: "false",
                    INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
                    INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge"]: "true",
                    INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "4.0",
                    INKSTITCH_ATTRIBS["ragged_edge_sides"]: "2",
                    INKSTITCH_ATTRIBS["ragged_edge_direction"]: direction,
                    INKSTITCH_ATTRIBS["random_seed"]: f"follow_clean_{direction}",
                }))
                grp.add(PathElement(attrib={"d": "M 10 20 C 35 12, 65 28, 90 20", "style": "stroke:#ff0000;fill:none"}))
                grp.add(PathElement(attrib={"d": "M 10 80 C 35 88, 65 72, 90 80", "style": "stroke:#0000ff;fill:none"}))
                stitches_cf = [s for sg in FillStitch(el_cf).to_stitch_groups(None) for s in sg.stitches]
                self.assertGreater(len(stitches_cf), 50)
                clean_left_travels = [s for s in stitches_cf if "travel" in s.tags and s.x < 45.0]
                self.assertEqual(clean_left_travels, [])

    def test_ragged_edge_cache_key_includes_version(self):
        """FillStitch.get_cache_key_data includes RAGGED_EDGE_CACHE_VERSION iff ragged_edge is enabled."""
        rect_on = self._make_rect_element(extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
        })
        rect_off = self._make_rect_element(extra_attrib={
            INKSTITCH_ATTRIBS["fill_method"]: "tatami_fill",
            INKSTITCH_ATTRIBS["ragged_edge"]: "false",
        })
        key_on = FillStitch(rect_on).get_cache_key_data(None, None)
        key_off = FillStitch(rect_off).get_cache_key_data(None, None)
        self.assertIn(RAGGED_EDGE_CACHE_VERSION, key_on)
        self.assertNotIn(RAGGED_EDGE_CACHE_VERSION, key_off)

    def test_clean_concave_neck_avoids_deep_core_square_wave(self):
        """Interleaved gradient travel along a clean concave ~15px arch neck avoids deep core_inset detours."""
        n_pts = 24
        top_pts = [
            (160.0 * i / n_pts, 45.0 - 30.0 * math.sin(math.pi * i / n_pts))
            for i in range(n_pts + 1)
        ]
        bot_pts = [
            (160.0 * i / n_pts, 60.0 - 30.0 * math.sin(math.pi * i / n_pts))
            for i in range(n_pts, -1, -1)
        ]
        arch_pts = top_pts + bot_pts
        arch_shape = Polygon(arch_pts)
        arch_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in arch_pts) + " Z"

        grp = self.doc.add(Group())
        el = grp.add(PathElement(attrib={
            "d": arch_d,
            "style": "fill:#336699;stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "1",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["fill_underlay"]: "false",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "3.0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["ragged_edge_sides"]: "3",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "0",
            INKSTITCH_ATTRIBS["random_seed"]: "clean_concave_neck",
        }))
        grp.add(PathElement(attrib={"d": "M 0 15 L 160 15", "style": "stroke:#ff0000;fill:none"}))
        grp.add(PathElement(attrib={"d": "M 0 60 L 160 60", "style": "stroke:#0000ff;fill:none"}))
        grp.add(PathElement(attrib={
            "d": "M 160 40 L 160 65",
            "style": "stroke:#00aa00;fill:none",
            "data-ragged-edge-guide": "true",
            INKSTITCH_ATTRIBS["ignore_object"]: "true",
        }))

        sgs = FillStitch(el).to_stitch_groups(None)
        self.assertGreaterEqual(len(sgs), 2)
        all_stitches = [s for sg in sgs for s in sg.stitches]
        self.assertGreater(len(all_stitches), 40)

        shape_tol = arch_shape.buffer(0.6)
        clean_travels_checked = 0
        for sg in sgs:
            stitches = sg.stitches
            n = len(stitches)
            i = 0
            while i < n:
                s = stitches[i]
                if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                    j = i
                    while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                        j += 1
                    prev_s = stitches[i - 1] if i > 0 else None
                    next_s = stitches[j] if j < n else None
                    chain = stitches[i:j]
                    if prev_s is not None and next_s is not None and prev_s.x < 130.0 and next_s.x < 130.0:
                        clean_travels_checked += 1
                        for t in chain:
                            self.assertTrue(
                                shape_tol.contains(Point(t.x, t.y)),
                                f"Clean concave neck travel {t} left shape",
                            )
                        chord = LineString([(prev_s.x, prev_s.y), (next_s.x, next_s.y)])
                        if chord.length <= 20.0:
                            max_perp = max(Point(t.x, t.y).distance(chord) for t in chain)
                            self.assertLess(
                                max_perp,
                                1.2 * PIXELS_PER_MM,
                                f"Clean concave neck travel shot deep perpendicular detour ({max_perp:.2f}px): {chain}",
                            )
                    i = j
                    continue
                i += 1

        self.assertGreater(clean_travels_checked, 0, "Expected interleaved travel chains along clean concave neck")

    def test_narrow_hook_tip_no_focal_starburst(self):
        """A narrow (~16px) curved hook with ragged_edge=true and interleaved gradient does not collapse travel onto one focal point."""
        n_pts = 20
        # Curved hook ~16px wide (r_inner=24, r_outer=40) sweeping -20 deg to +95 deg around (40, 50)
        outer_pts = [
            (40.0 + 40.0 * math.cos(math.radians(-20.0 + 115.0 * i / n_pts)),
             50.0 + 40.0 * math.sin(math.radians(-20.0 + 115.0 * i / n_pts)))
            for i in range(n_pts + 1)
        ]
        inner_pts = [
            (40.0 + 24.0 * math.cos(math.radians(-20.0 + 115.0 * i / n_pts)),
             50.0 + 24.0 * math.sin(math.radians(-20.0 + 115.0 * i / n_pts)))
            for i in range(n_pts, -1, -1)
        ]
        hook_pts = outer_pts + inner_pts
        hook_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in hook_pts) + " Z"

        grp = self.doc.add(Group())
        el = grp.add(PathElement(attrib={
            "d": hook_d,
            "style": "fill:#336699;stroke:none",
            INKSTITCH_ATTRIBS["fill_method"]: "linear_gradient_fill",
            INKSTITCH_ATTRIBS["gradient_type"]: "1",
            INKSTITCH_ATTRIBS["curved_gradient_strategy"]: "1",
            INKSTITCH_ATTRIBS["fill_underlay"]: "false",
            INKSTITCH_ATTRIBS["angle"]: "0",
            INKSTITCH_ATTRIBS["row_spacing_mm"]: "0.5",
            INKSTITCH_ATTRIBS["max_stitch_length_mm"]: "3.0",
            INKSTITCH_ATTRIBS["ragged_edge"]: "true",
            INKSTITCH_ATTRIBS["ragged_edge_length_mm"]: "5.0",
            INKSTITCH_ATTRIBS["ragged_edge_direction"]: "0",
            INKSTITCH_ATTRIBS["random_seed"]: "narrow_hook_tip",
        }))
        grp.add(PathElement(attrib={"d": "M 30 35 L 90 35", "style": "stroke:#ff0000;fill:none"}))
        grp.add(PathElement(attrib={"d": "M 30 90 L 90 90", "style": "stroke:#0000ff;fill:none"}))

        sgs = FillStitch(el).to_stitch_groups(None)
        self.assertGreaterEqual(len(sgs), 2)
        all_stitches = [s for sg in sgs for s in sg.stitches]
        self.assertGreater(len(all_stitches), 30)
        for s in all_stitches:
            self.assertTrue(math.isfinite(s.x) and math.isfinite(s.y))

        # Collect multi-step travel chains across all color groups
        chains = []
        for sg in sgs:
            stitches = sg.stitches
            n = len(stitches)
            i = 0
            while i < n:
                s = stitches[i]
                if "travel" in s.tags and "fill_row_start" not in s.tags and "fill_row_end" not in s.tags:
                    j = i
                    while j < n and "travel" in stitches[j].tags and "fill_row_start" not in stitches[j].tags:
                        j += 1
                    chains.append(stitches[i:j])
                    i = j
                    continue
                i += 1

        self.assertGreaterEqual(len(chains), 3, "Expected multiple interleaved travel chains on narrow curved hook")

        # Verify that no single interior focal point attracts >= 3 separate travel chains
        # within a tight 1.0px radius (which is the signature of a narrow-tip focal starburst).
        all_travel_pts = [(t.x, t.y) for chain in chains for t in chain]
        max_chains_at_one_point = 0
        for px, py in all_travel_pts:
            hit_chains = sum(
                1 for chain in chains
                if any(math.hypot(t.x - px, t.y - py) <= 1.0 for t in chain)
            )
            max_chains_at_one_point = max(max_chains_at_one_point, hit_chains)
        self.assertLess(
            max_chains_at_one_point,
            len(chains),
            f"Travel chains collapsed onto a single interior focal point ({max_chains_at_one_point}/{len(chains)} chains)",
        )


class TestSelectionToRaggedEdgeGuide(unittest.TestCase):
    """Tests for the SelectionToRaggedEdgeGuide Ink/Stitch extension."""

    @staticmethod
    def _run_extension(svg_xml: str, selected_ids: list[str]):
        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext = SelectionToRaggedEdgeGuide()
        ext.parse_arguments([])
        ext.document = doc
        ext.svg = doc.getroot()
        nodes = [ext.svg.getElementById(node_id) for node_id in selected_ids]
        ext.svg.selection.set(*nodes)
        ext.effect()
        return doc, ext

    def test_fill_and_ungrouped_stroke_across_transformed_layers(self):
        """Fill + stroke in differently transformed layers are grouped preserving world geometry and feathering only near the guide."""
        # Fill in layer1 translated by (50, 20): canvas x in [50, 210], y in [20, 140]
        # Guide in layer2 rotated 90 deg and translated by (210, 20): local (0,0)->(120,0) maps to canvas (210,20)->(210,140)
        svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="300" height="300" viewBox="0 0 300 300">
            <g id="layer1" inkscape:groupmode="layer" transform="translate(50, 20)">
                <path id="fill_shape"
                      d="M 0 0 L 160 0 L 160 120 L 0 120 Z"
                      style="fill:#336699;stroke:none"
                      inkstitch:fill_method="tatami_fill"
                      inkstitch:angle="0"
                      inkstitch:fill_underlay="false"
                      inkstitch:row_spacing_mm="1.5"
                      inkstitch:max_stitch_length_mm="4.0"
                      inkstitch:random_seed="ext_layer_test"/>
            </g>
            <g id="layer2" inkscape:groupmode="layer" transform="translate(210, 20) rotate(90)">
                <path id="guide_stroke"
                      d="M 0 0 L 120 0"
                      style="fill:none;stroke:#ff0000;stroke-width:2"/>
            </g>
        </svg>"""

        pre_doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        pre_guide = pre_doc.getroot().getElementById("guide_stroke")
        pre_world_paths = Stroke(pre_guide).unclipped_paths
        self.assertEqual(len(pre_world_paths), 1)
        pre_pts = pre_world_paths[0]

        doc, ext = self._run_extension(svg_xml, ["fill_shape", "guide_stroke"])
        root = ext.svg
        fill_node = root.getElementById("fill_shape")
        guide_node = root.getElementById("guide_stroke")

        # Grouped in a non-layer <g>
        parent = fill_node.getparent()
        self.assertIsNotNone(parent)
        self.assertEqual(parent.tag, SVG_GROUP_TAG)
        self.assertNotEqual(parent.get(INKSCAPE_GROUPMODE), "layer")
        self.assertIs(guide_node.getparent(), parent)

        # Guide attributes and dashed styling
        self.assertEqual(guide_node.get("data-ragged-edge-guide"), "true")
        self.assertEqual(guide_node.get(INKSTITCH_ATTRIBS["ignore_object"]), "true")
        self.assertEqual(guide_node.style.get("fill"), "none")
        self.assertEqual(guide_node.style.get("stroke"), "#ff0000")
        self.assertEqual(guide_node.style.get("stroke-dasharray"), "4,3")

        # World-space geometry preserved across transform change
        post_world_paths = Stroke(guide_node).unclipped_paths
        self.assertEqual(len(post_world_paths), 1)
        post_pts = post_world_paths[0]
        self.assertEqual(len(pre_pts), len(post_pts))
        for (x1, y1), (x2, y2) in zip(pre_pts, post_pts):
            self.assertAlmostEqual(x1, x2, places=4)
            self.assertAlmostEqual(y1, y2, places=4)

        # Fill attributes
        self.assertEqual(fill_node.get(INKSTITCH_ATTRIBS["ragged_edge"]), "true")
        self.assertEqual(fill_node.get(INKSTITCH_ATTRIBS["ragged_edge_sides"]), "3")

        # End-to-end element iteration produces ONLY FillStitch (zero Stroke elements from guide)
        elements = nodes_to_elements(iterate_nodes(root))
        self.assertEqual(len(elements), 1)
        self.assertIsInstance(elements[0], FillStitch)
        self.assertFalse(any(isinstance(el, Stroke) for el in elements))

        # Stitches feather only near the right guide (x=210), leaving left edge (x=50) clean
        sgs = elements[0].to_stitch_groups(None)
        extents = _extract_row_x_extents(sgs)
        self.assertGreater(len(extents), 10)
        lefts = [lo for lo, _ in extents]
        rights = [hi for _, hi in extents]
        self.assertTrue(all(abs(lo - 50.0) < 0.5 for lo in lefts))
        self.assertGreater(max(rights) - min(rights), 1.0 * PIXELS_PER_MM)
        self.assertGreater(max(rights), 210.0 + 0.5 * PIXELS_PER_MM)
        self.assertLess(min(rights), 210.0 - 0.5 * PIXELS_PER_MM)

    def test_curved_gradient_group_plus_new_stroke_reuses_existing_group(self):
        """Selecting a curved_gradient_group (or its fill) + new stroke adds stroke into existing group without mixing guides."""
        base_svg = """<svg xmlns="http://www.w3.org/2000/svg"
                           xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                           xmlns:inkstitch="http://inkstitch.org/namespace"
                           width="200" height="200" viewBox="0 0 200 200">
            <g id="layer1" inkscape:groupmode="layer">
                <g id="curved_gradient_group_1">
                    <path id="grad_fill"
                          d="M 0 0 L 160 0 L 160 120 L 0 120 Z"
                          style="fill:#336699;stroke:none"
                          inkstitch:fill_method="linear_gradient_fill"
                          inkstitch:gradient_type="1"
                          inkstitch:curved_gradient_strategy="0"/>
                    <path id="grad_curve_1"
                          d="M 0 25 C 50 10, 110 40, 160 25"
                          style="fill:none;stroke:#ff0000;stroke-width:1"/>
                    <path id="grad_curve_2"
                          d="M 0 95 C 50 110, 110 80, 160 95"
                          style="fill:none;stroke:#0000ff;stroke-width:1"/>
                </g>
                <path id="new_rag_stroke"
                      d="M 160 0 L 160 120"
                      style="fill:none;stroke:#00aa00;stroke-width:1.5"/>
            </g>
        </svg>"""

        for selection_ids in (["curved_gradient_group_1", "new_rag_stroke"], ["grad_fill", "new_rag_stroke"]):
            with self.subTest(selection=selection_ids):
                _, ext = self._run_extension(base_svg, selection_ids)
                root = ext.svg
                existing_group = root.getElementById("curved_gradient_group_1")
                grad_fill = root.getElementById("grad_fill")
                new_stroke = root.getElementById("new_rag_stroke")

                # Added directly into existing curved_gradient_group (no nested redundant group)
                self.assertIs(grad_fill.getparent(), existing_group)
                self.assertIs(new_stroke.getparent(), existing_group)
                nested_groups = [c for c in existing_group if c.tag == SVG_GROUP_TAG]
                self.assertEqual(nested_groups, [])

                self.assertEqual(new_stroke.get("data-ragged-edge-guide"), "true")
                self.assertEqual(new_stroke.get(INKSTITCH_ATTRIBS["ignore_object"]), "true")
                self.assertEqual(grad_fill.get(INKSTITCH_ATTRIBS["ragged_edge"]), "true")
                self.assertEqual(grad_fill.get(INKSTITCH_ATTRIBS["ragged_edge_sides"]), "3")

                fill_elem = FillStitch(grad_fill)
                curved_guides = fill_elem.get_curved_gradient_guides()
                self.assertEqual(len(curved_guides), 2)
                curved_colors = {str(color).lower() for _, color in curved_guides}
                self.assertNotIn("#00aa00", curved_colors)

                ragged_guides = fill_elem.get_ragged_edge_guides()
                self.assertEqual(len(ragged_guides), 1)

    def test_guide_only_selection_in_group_enables_sibling_fill(self):
        """Selecting only a stroke inside a group marks it and enables ragged_edge + sides=3 on sibling fills."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="200" height="200" viewBox="0 0 200 200">
            <g id="layer1" inkscape:groupmode="layer">
                <g id="existing_group">
                    <path id="sibling_fill"
                          d="M 0 0 L 100 0 L 100 100 L 0 100 Z"
                          style="fill:#336699;stroke:none"/>
                    <path id="sibling_stroke"
                          d="M 100 0 L 100 100"
                          style="fill:none;stroke:#000000;stroke-width:1"/>
                </g>
            </g>
        </svg>"""

        _, ext = self._run_extension(svg_xml, ["sibling_stroke"])
        root = ext.svg
        guide = root.getElementById("sibling_stroke")
        fill = root.getElementById("sibling_fill")

        self.assertEqual(guide.get("data-ragged-edge-guide"), "true")
        self.assertEqual(guide.get(INKSTITCH_ATTRIBS["ignore_object"]), "true")
        self.assertEqual(fill.get(INKSTITCH_ATTRIBS["ragged_edge"]), "true")
        self.assertEqual(fill.get(INKSTITCH_ATTRIBS["ragged_edge_sides"]), "3")

    def test_fill_only_selection_enables_without_overwriting_sides(self):
        """Selecting only a fill sets ragged_edge='true' without setting or overwriting ragged_edge_sides to '3'."""
        svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                         xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                         xmlns:inkstitch="http://inkstitch.org/namespace"
                         width="200" height="200" viewBox="0 0 200 200">
            <g id="layer1" inkscape:groupmode="layer">
                <path id="fill_unset"
                      d="M 0 0 L 80 0 L 80 80 L 0 80 Z"
                      style="fill:#336699;stroke:none"/>
                <path id="fill_preset"
                      d="M 100 0 L 180 0 L 180 80 L 100 80 Z"
                      style="fill:#993366;stroke:none"
                      inkstitch:ragged_edge_sides="1"/>
            </g>
        </svg>"""

        _, ext = self._run_extension(svg_xml, ["fill_unset", "fill_preset"])
        root = ext.svg
        fill_unset = root.getElementById("fill_unset")
        fill_preset = root.getElementById("fill_preset")

        self.assertEqual(fill_unset.get(INKSTITCH_ATTRIBS["ragged_edge"]), "true")
        self.assertIsNone(fill_unset.get(INKSTITCH_ATTRIBS["ragged_edge_sides"]))

        self.assertEqual(fill_preset.get(INKSTITCH_ATTRIBS["ragged_edge"]), "true")
        self.assertEqual(fill_preset.get(INKSTITCH_ATTRIBS["ragged_edge_sides"]), "1")


if __name__ == "__main__":
    unittest.main()
