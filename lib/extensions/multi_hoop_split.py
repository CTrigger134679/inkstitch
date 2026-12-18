"""Multi-Hoop Split Extension.

Splits an oversized embroidery design across multiple hoops (1D or 2D grid) along
the cut lines, applying pull-compensation overlap, preserving curved gradient groups
with their guide curves, and generating machine registration crosshairs at the bottom
of each hoop group so they stitch first for needle alignment.
"""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from copy import deepcopy
import math
from typing import Dict, List, Optional, Set, Tuple

import inkex
from inkex import Boolean, Group, Path, PathElement, errormsg
from shapely import unary_union
from shapely.geometry import LineString, MultiPolygon
from shapely.geometry.base import BaseGeometry

from ..commands import add_layer_commands
from ..elements import EmbroideryElement, FillStitch, SatinColumn, Stroke, iterate_nodes, nodes_to_elements
from ..i18n import _
from ..svg import PIXELS_PER_MM, convert_length, get_node_transform
from ..svg.path import line_strings_to_csp
from ..svg.tags import (
    EMBROIDERABLE_TAGS,
    INKSCAPE_GROUPMODE,
    INKSCAPE_LABEL,
    INKSTITCH_ATTRIBS,
    SVG_GROUP_TAG,
    SVG_PATH_TAG,
)
from ..utils.geometry import ensure_multi_line_string
from .base import InkstitchExtension
from .utils.multi_hoop import (
    calculate_hoop_layout,
    classify_point_in_grid,
    compute_grid_pair_overlaps,
    create_basting_box,
    create_registration_crosshairs,
    generate_wavy_cut_line,
    get_hoop_dimensions,
    path_d_to_linestring,
    split_linestring_grid,
    split_polygon_grid,
)


_SHAPE_GEOM_ATTRS = {
    "d", "x", "y", "width", "height", "rx", "ry",
    "cx", "cy", "r", "x1", "y1", "x2", "y2", "points",
}
_SODIPODI_PREFIX = f"{{{inkex.NSS.get('sodipodi', 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd')}}}"
_INKSCAPE_LPE_ATTRS = {
    "{http://www.inkscape.org/namespaces/inkscape}path-effect",
    "{http://www.inkscape.org/namespaces/inkscape}original-d",
}


class MultiHoopSplit(InkstitchExtension):
    """Splits an oversized embroidery design into organized multi-hoop layers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arg_parser.add_argument("--notebook")

        # Selection scoping
        self.arg_parser.add_argument(
            "--only-selected", "--only_selected", type=Boolean, default=True, dest="only_selected",
            help="Split only selected or setup-targeted objects"
        )

        # Overlap and compensation
        self.arg_parser.add_argument(
            "-o", "--overlap-mm", "--overlap_mm", type=float, default=0.8, dest="overlap_mm",
            help="Pull compensation seam overlap (mm)"
        )

        # Registration marks
        self.arg_parser.add_argument(
            "-r", "--add-registration", "--add_registration", type=Boolean, default=True, dest="add_registration",
            help="Add needle registration crosshairs in overlap zone"
        )
        self.arg_parser.add_argument(
            "--reg-mark-size", "--reg_mark_size", type=float, default=5.0, dest="reg_mark_size",
            help="Registration crosshair size (mm)"
        )

        # Basting box
        self.arg_parser.add_argument(
            "-b", "--add-basting-box", "--add_basting_box", type=Boolean, default=False, dest="add_basting_box",
            help="Add basting outline box for each hoop"
        )

        # Backup original
        self.arg_parser.add_argument(
            "-k", "--keep-original", "--keep_original", type=Boolean, default=True, dest="keep_original",
            help="Keep original unsplit design in a hidden backup layer"
        )

        # Fallback hoop settings if Setup was not run
        self.arg_parser.add_argument(
            "--hoop-preset", "--hoop_preset", type=str, default="brother_100x100", dest="hoop_preset",
            help="Hoop preset size (if setup not run)"
        )
        self.arg_parser.add_argument(
            "--custom-width", "--custom_width", type=float, default=100.0, dest="custom_width",
            help="Custom hoop width (mm)"
        )
        self.arg_parser.add_argument(
            "--custom-height", "--custom_height", type=float, default=100.0, dest="custom_height",
            help="Custom hoop height (mm)"
        )
        self.arg_parser.add_argument(
            "--units", type=str, default="mm", dest="units",
            help="Units for custom size"
        )

    def effect(self):
        # 1. Collect design items in exact document z-order (excluding guides and backup layers)
        guides = self.document.xpath("//svg:g[@id='multi_hoop_guides']", namespaces=inkex.NSS)
        guides_layer = guides[0] if guides else None

        design_items, curved_groups, standalone_elements, overall_bounds = self._collect_design_elements(guides_layer)

        if not design_items:
            errormsg(_("No embroiderable objects found to split."))
            return

        # 2. Locate guides/cut lines or compute grid layout in internal pixel space
        grid_info = self._build_grid_from_guides_or_fallback(guides_layer, overall_bounds)
        if grid_info is None:
            errormsg(_("Could not find or generate cut lines. Please run 'Multi-Hoop: Setup & Preview Seam' first."))
            return

        cols = grid_info["cols"]
        rows = grid_info["rows"]
        v_cuts = grid_info["v_cuts"]
        h_cuts = grid_info["h_cuts"]
        grid_boxes = grid_info["grid_boxes"]
        hoops_list = grid_info["hoops"]
        pair_overlaps = grid_info["pair_overlaps"]

        # Convert mm parameters to internal pixel space so they match shape & cut_line coordinates
        overlap_px = max(0.0, float(self.options.overlap_mm)) * PIXELS_PER_MM
        reg_size_px = max(1.0, float(self.options.reg_mark_size)) * PIXELS_PER_MM

        # Collect the union of all unsplit target design geometries
        all_design_shapes = []
        for item in design_items:
            if item["type"] == "curved_group":
                fn = item["data"].get("fill_node")
                if fn is not None:
                    try:
                        all_design_shapes.append(FillStitch(fn).shape)
                    except Exception:
                        pass
                for gn in item["data"].get("guide_nodes", []):
                    try:
                        all_design_shapes.append(Stroke(gn).shape)
                    except Exception:
                        pass
            else:
                elem = item["data"]
                try:
                    all_design_shapes.append(elem.shape)
                except Exception:
                    pass
        valid_shapes = [s.buffer(0) if not s.is_valid else s for s in all_design_shapes if s is not None and not s.is_empty]
        try:
            all_design_geom = unary_union(valid_shapes) if valid_shapes else None
        except Exception:
            all_design_geom = None

        hoop_geoms: Dict[int, List] = {h["index"]: [] for h in hoops_list}

        # 3. Create destination hoop layers (in user space, no group scale transform)
        hoop_layers, grid_layers = self._create_hoop_layers(rows, cols)

        # 4. Split or assign all design items in original document z-order
        cloned_intact_nodes: Set[inkex.BaseElement] = set()
        for item in design_items:
            if item["type"] == "curved_group":
                self._split_or_assign_curved_group(
                    item["data"], v_cuts, h_cuts, grid_boxes, grid_layers, cols, overlap_px, hoop_geoms
                )
            else:
                self._split_or_assign_element(
                    item["data"], v_cuts, h_cuts, grid_boxes, grid_layers, cols, overlap_px, cloned_intact_nodes, hoop_geoms
                )

        # Merge per-hoop stitched geometries for fallback avoidance
        merged_hoop_geoms: Dict[int, Optional[BaseGeometry]] = {}
        for h_num, geom_list in hoop_geoms.items():
            valid_g = [g.buffer(0) if not g.is_valid else g for g in geom_list if g is not None and not g.is_empty]
            try:
                merged_hoop_geoms[h_num] = unary_union(valid_g) if valid_g else None
            except Exception:
                merged_hoop_geoms[h_num] = None

        # 5. Add Basting Boxes (inserted at index 0 before crosshairs, so crosshairs end up at 0 below basting too!)
        if self.options.add_basting_box:
            for (r, c), h_box in sorted(grid_boxes.items()):
                if (r, c) in grid_layers:
                    self._add_basting_box_to_layer(grid_layers[(r, c)], h_box)

        # 6. Add Needle Registration Crosshairs at index 0 (FIRST thing stitched / lowest in every hoop group!)
        if self.options.add_registration and len(hoop_layers) >= 2:
            self._add_registration_marks(
                hoop_layers, hoops_list, pair_overlaps, reg_size_px,
                all_design_geom=all_design_geom,
                hoop_geoms=merged_hoop_geoms,
            )

        # 7. Hide or archive original design & guides
        self._archive_originals(curved_groups, standalone_elements, guides_layer)
        self.svg.selection.clear()

    def _build_grid_from_guides_or_fallback(
        self,
        guides_layer: Optional[inkex.BaseElement],
        overall_bounds: Optional[Tuple[float, float, float, float]],
    ) -> Optional[Dict]:
        """Extract 1D/2D grid of hoop boxes and vertical/horizontal cut lines in pixel space."""
        v_cuts: List[LineString] = []
        h_cuts: List[LineString] = []
        raw_boxes: List[Dict] = []

        if guides_layer is not None:
            # Extract cut lines with composed transforms applied (pixel space)
            cut_elems = guides_layer.xpath(
                ".//svg:path[contains(@class, 'multi_hoop_cut_line') or starts-with(@id, 'multi_hoop_cut_line')]",
                namespaces=inkex.NSS
            )
            for c in cut_elems:
                t = get_node_transform(c)
                trans_path = c.path.transform(t)
                ls = path_d_to_linestring(str(trans_path))
                orient = c.get("data-seam-orientation")
                if orient not in ("vertical", "horizontal"):
                    coords = list(ls.coords)
                    dx = abs(coords[-1][0] - coords[0][0])
                    dy = abs(coords[-1][1] - coords[0][1])
                    orient = "vertical" if dy >= dx else "horizontal"
                if orient == "vertical":
                    v_cuts.append(ls)
                else:
                    h_cuts.append(ls)

            # Sort vertical cuts left-to-right and horizontal cuts top-to-bottom
            v_cuts.sort(key=lambda l: l.centroid.x)
            h_cuts.sort(key=lambda l: l.centroid.y)

            # Extract hoop boundary boxes in pixel space via path.transform(t).bounding_box()
            # (Avoids inkex ShapeElement.bounding_box(t) double-applying element's own transform)
            box_elems = guides_layer.xpath(
                ".//svg:rect[contains(@class, 'multi_hoop_boundary') or starts-with(@id, 'multi_hoop_box')]",
                namespaces=inkex.NSS
            )
            for idx, b in enumerate(box_elems):
                t = get_node_transform(b)
                bbox = b.path.transform(t).bounding_box()
                row_attr = b.get("data-hoop-row")
                col_attr = b.get("data-hoop-col")
                raw_boxes.append({
                    "index": int(b.get("data-hoop-index", idx + 1)),
                    "row": int(row_attr) if row_attr is not None else None,
                    "col": int(col_attr) if col_attr is not None else None,
                    "bounds": (bbox.left, bbox.top, bbox.right, bbox.bottom),
                })

        if v_cuts or h_cuts:
            cols = len(v_cuts) + 1
            rows = len(h_cuts) + 1
            grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
            hoops_list: List[Dict] = []

            if raw_boxes and all(rb["row"] is not None and rb["col"] is not None for rb in raw_boxes):
                for rb in raw_boxes:
                    r, c = rb["row"], rb["col"]
                    if 0 <= r < rows and 0 <= c < cols:
                        grid_boxes[(r, c)] = rb["bounds"]
            elif raw_boxes:
                # Sort by Y into `rows` bands, then by X into `cols` columns
                sorted_by_y = sorted(raw_boxes, key=lambda rb: (rb["bounds"][1] + rb["bounds"][3]) / 2.0)
                per_row = max(1, cols)
                for r in range(rows):
                    row_slice = sorted_by_y[r * per_row:(r + 1) * per_row]
                    row_slice.sort(key=lambda rb: (rb["bounds"][0] + rb["bounds"][2]) / 2.0)
                    for c, rb in enumerate(row_slice):
                        if c < cols:
                            grid_boxes[(r, c)] = rb["bounds"]

            # Fill any missing grid cells if user manually deleted/added a cut line
            base_b = overall_bounds or (0.0, 0.0, 400.0, 400.0)
            for r in range(rows):
                for c in range(cols):
                    if (r, c) not in grid_boxes:
                        x0 = v_cuts[c - 1].bounds[0] if c > 0 else base_b[0]
                        x1 = v_cuts[c].bounds[2] if c < len(v_cuts) else base_b[2]
                        y0 = h_cuts[r - 1].bounds[1] if r > 0 else base_b[1]
                        y1 = h_cuts[r].bounds[3] if r < len(h_cuts) else base_b[3]
                        grid_boxes[(r, c)] = (x0, y0, x1, y1)

                    hb = grid_boxes[(r, c)]
                    idx = r * cols + c + 1
                    hoops_list.append({
                        "index": idx,
                        "row": r,
                        "col": c,
                        "bounds": hb,
                        "center": ((hb[0] + hb[2]) / 2.0, (hb[1] + hb[3]) / 2.0),
                        "label": f"Hoop {idx}",
                    })

            pair_overlaps = compute_grid_pair_overlaps(hoops_list, cols, rows, design_bounds=overall_bounds)
            return {
                "cols": cols,
                "rows": rows,
                "v_cuts": v_cuts,
                "h_cuts": h_cuts,
                "grid_boxes": grid_boxes,
                "hoops": hoops_list,
                "pair_overlaps": pair_overlaps,
            }

        # Fallback if Setup was not run first: compute layout in pixel space
        if overall_bounds is None:
            return None

        hoop_w_mm, hoop_h_mm = get_hoop_dimensions(
            self.options.hoop_preset,
            self.options.custom_width,
            self.options.custom_height,
            self.options.units,
        )
        hoop_w_px = hoop_w_mm * PIXELS_PER_MM
        hoop_h_px = hoop_h_mm * PIXELS_PER_MM
        overlap_margin_px = 15.0 * PIXELS_PER_MM

        layout = calculate_hoop_layout(overall_bounds, hoop_w_px, hoop_h_px, "auto", overlap_margin_px)
        cols = layout["cols"]
        rows = layout["rows"]
        grid_boxes = {}
        for h in layout["hoops"]:
            grid_boxes[(h["row"], h["col"])] = h["bounds"]

        for seam in layout["seams"]:
            ls, _ = generate_wavy_cut_line(
                seam["bounds"],
                orientation=seam["orientation"],
                style="wavy",
                amplitude=6.0 * PIXELS_PER_MM,
                wavelength=25.0 * PIXELS_PER_MM,
                margin=12.0 * PIXELS_PER_MM,
            )
            if seam["orientation"] == "vertical":
                v_cuts.append(ls)
            else:
                h_cuts.append(ls)

        return {
            "cols": cols,
            "rows": rows,
            "v_cuts": v_cuts,
            "h_cuts": h_cuts,
            "grid_boxes": grid_boxes,
            "hoops": layout["hoops"],
            "pair_overlaps": layout["pair_overlaps"],
        }

    def _collect_design_elements(self, guides_layer):
        """Identify curved gradient groups and standalone elements in exact document z-order."""
        def _is_guide_or_backup(node: inkex.BaseElement) -> bool:
            nid = node.get("id", "")
            if nid.startswith("multi_hoop_") or nid.startswith("reg_crosshair_"):
                return True
            curr = node
            while curr is not None:
                cid = curr.get("id", "")
                if guides_layer is not None and curr == guides_layer:
                    return True
                if cid == "multi_hoop_guides" or cid.startswith("original_design_backup"):
                    return True
                curr = curr.getparent()
            return False

        design_sel = None
        if self.svg.selection:
            filtered = [n for n in self.svg.selection if not _is_guide_or_backup(n)]
            if filtered:
                design_sel = filtered

        if not design_sel and self.options.only_selected and guides_layer is not None:
            target_ids_str = guides_layer.get("data-target-ids", "")
            if target_ids_str:
                ids = [tid.strip() for tid in target_ids_str.split(",") if tid.strip()]
                found_nodes = [self.svg.getElementById(tid) for tid in ids]
                valid_nodes = [n for n in found_nodes if n is not None and not _is_guide_or_backup(n)]
                if valid_nodes:
                    design_sel = valid_nodes

        # If a selected node in design_sel is inside a curved-gradient subgroup <g>
        # (where parent.tag in (SVG_GROUP_TAG, "g") and parent.get(INKSCAPE_GROUPMODE) != "layer"
        # and parent has a child with gradient_type == "1"), include parent in design_sel
        # so its sibling guide curves are included with it!
        if design_sel is not None:
            expanded = set(design_sel)
            for n in design_sel:
                curr = n
                while curr is not None:
                    parent = curr.getparent()
                    if (
                        parent is not None
                        and parent.tag in (SVG_GROUP_TAG, "g")
                        and parent.get(INKSCAPE_GROUPMODE) != "layer"
                    ):
                        has_cg = False
                        for ch in parent:
                            g_type = (
                                ch.get(INKSTITCH_ATTRIBS.get("gradient_type", "inkstitch:gradient_type"))
                                or ch.get("{https://inkstitch.org/namespace}gradient_type")
                                or ch.get("inkstitch:gradient_type")
                            )
                            if str(g_type) == "1":
                                has_cg = True
                                break
                        if has_cg:
                            expanded.add(parent)
                            for ch in parent:
                                expanded.add(ch)
                    curr = parent
            design_sel = list(expanded)

        nodes = iterate_nodes(self.document.getroot(), selection=design_sel, troubleshoot=True)
        elements = nodes_to_elements(nodes)
        if not elements:
            return [], [], [], None

        design_items = []
        curved_groups = []
        curved_group_nodes: Set[inkex.BaseElement] = set()
        standalone_elements = []

        minx, miny, maxx, maxy = float("inf"), float("inf"), float("-inf"), float("-inf")
        found_bounds = False

        # Pass 1: Detect curved gradient groups so we know all nodes belonging to them
        cg_by_group_node: Dict[inkex.BaseElement, Dict] = {}
        for elem in elements:
            node = elem.node
            if _is_guide_or_backup(node):
                continue

            parent = node.getparent()
            if (
                parent is not None
                and parent.tag in (SVG_GROUP_TAG, "g")
                and parent.get(INKSCAPE_GROUPMODE) != "layer"
                and parent not in cg_by_group_node
            ):
                fill_node = None
                guide_nodes = []
                for child in parent:
                    if child.tag in EMBROIDERABLE_TAGS:
                        f_method = (
                            child.get(INKSTITCH_ATTRIBS.get("fill_method", "inkstitch:fill_method"))
                            or child.get("{https://inkstitch.org/namespace}fill_method")
                            or child.get("inkstitch:fill_method")
                        )
                        g_type = (
                            child.get(INKSTITCH_ATTRIBS.get("gradient_type", "inkstitch:gradient_type"))
                            or child.get("{https://inkstitch.org/namespace}gradient_type")
                            or child.get("inkstitch:gradient_type")
                        )
                        if f_method == "linear_gradient_fill" and str(g_type) == "1":
                            fill_node = child
                        else:
                            guide_nodes.append(child)

                if fill_node is not None and guide_nodes:
                    cg_by_group_node[parent] = {
                        "group_node": parent,
                        "fill_node": fill_node,
                        "guide_nodes": guide_nodes,
                    }

        # Pass 2: Build ordered design_items preserving original bottom-to-top stitching order
        for elem in elements:
            node = elem.node
            if _is_guide_or_backup(node):
                continue

            # Update overall bounds from embroiderable shapes (excluding sibling gradient guide lines)
            matched_cg = None
            curr = node
            while curr is not None:
                if curr in cg_by_group_node:
                    matched_cg = curr
                    break
                curr = curr.getparent()

            if matched_cg is not None:
                cg_info = cg_by_group_node[matched_cg]
                if matched_cg not in curved_group_nodes:
                    curved_group_nodes.add(matched_cg)
                    curved_groups.append(cg_info)
                    design_items.append({"type": "curved_group", "data": cg_info})
                    try:
                        b = FillStitch(cg_info["fill_node"]).shape.bounds
                        minx, miny = min(minx, b[0]), min(miny, b[1])
                        maxx, maxy = max(maxx, b[2]), max(maxy, b[3])
                        found_bounds = True
                    except Exception:
                        pass
            else:
                standalone_elements.append(elem)
                design_items.append({"type": "element", "data": elem})
                try:
                    b = elem.shape.bounds
                    minx, miny = min(minx, b[0]), min(miny, b[1])
                    maxx, maxy = max(maxx, b[2]), max(maxy, b[3])
                    found_bounds = True
                except Exception:
                    pass

        bounds = (minx, miny, maxx, maxy) if found_bounds and minx != float("inf") else None
        return design_items, curved_groups, standalone_elements, bounds

    def _create_hoop_layers(
        self, rows: int, cols: int
    ) -> Tuple[List[Group], Dict[Tuple[int, int], Group]]:
        """Create clean destination layers ('Hoop 1', 'Hoop 2', ...) in document user space."""
        root = self.document.getroot()
        layers: List[Group] = []
        grid_layers: Dict[Tuple[int, int], Group] = {}
        is_grid = rows > 1 and cols > 1

        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c + 1
                layer_id = self.svg.get_unique_id(f"hoop_{idx}_layer")
                label = f"Hoop {idx}" if not is_grid else f"Hoop {idx} (R{r + 1}C{c + 1})"
                layer = Group(attrib={
                    "id": layer_id,
                    INKSCAPE_LABEL: label,
                    INKSCAPE_GROUPMODE: "layer",
                    "data-hoop-index": str(idx),
                    "data-hoop-row": str(r),
                    "data-hoop-col": str(c),
                    "style": "display:inline;",
                })
                root.append(layer)
                layers.append(layer)
                grid_layers[(r, c)] = layer

        return layers, grid_layers

    @staticmethod
    def _transform_scale(t: inkex.Transform) -> float:
        """Compute average linear scale factor of an inkex.Transform."""
        p0 = t.apply_to_point((0.0, 0.0))
        px = t.apply_to_point((1.0, 0.0))
        py = t.apply_to_point((0.0, 1.0))
        sx = math.hypot(px[0] - p0[0], px[1] - p0[1])
        sy = math.hypot(py[0] - p0[0], py[1] - p0[1])
        return (sx + sy) / 2.0 or 1.0

    @staticmethod
    def _is_identity_transform(t: inkex.Transform, eps: float = 1e-5) -> bool:
        return (
            abs(t.a - 1.0) < eps
            and abs(t.b) < eps
            and abs(t.c) < eps
            and abs(t.d - 1.0) < eps
            and abs(t.e) < eps
            and abs(t.f) < eps
        )

    def _pixel_path_to_layer_d(self, d_px: str, target_layer: Group) -> str:
        """Transform a path string from internal pixel space into `target_layer`'s SVG user space."""
        inv_t = -get_node_transform(target_layer)
        return str(Path(d_px).transform(inv_t))

    @staticmethod
    def _polygon_to_pixel_d(multi_poly: MultiPolygon) -> Tuple[str, bool]:
        """Convert a Shapely MultiPolygon (in pixel space) to an SVG path 'd' string with closed rings."""
        parts: List[str] = []
        has_holes = False
        for poly in multi_poly.geoms:
            if poly.is_empty:
                continue
            ext = list(poly.exterior.coords)
            if len(ext) >= 4:
                ring_pts = ext[:-1] if (abs(ext[0][0] - ext[-1][0]) < 1e-6 and abs(ext[0][1] - ext[-1][1]) < 1e-6) else ext
                parts.append("M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in ring_pts) + " Z")
            for hole in poly.interiors:
                h_pts = list(hole.coords)
                if len(h_pts) >= 4:
                    has_holes = True
                    ring_pts = h_pts[:-1] if (abs(h_pts[0][0] - h_pts[-1][0]) < 1e-6 and abs(h_pts[0][1] - h_pts[-1][1]) < 1e-6) else h_pts
                    parts.append("M " + " L ".join(f"{x:.4f} {y:.4f}" for x, y in ring_pts) + " Z")
        return " ".join(parts), has_holes

    def _make_split_path_element(
        self,
        orig_node: inkex.BaseElement,
        new_id: str,
        d_px: str,
        target_layer: Group,
        has_holes: bool = False,
    ) -> PathElement:
        """
        Create a clean <svg:path> element in `target_layer`'s user space from a pixel-space path `d_px`,
        copying style and Ink/Stitch attributes from `orig_node` without double-applying transforms
        or retaining <rect>/<circle>/sodipodi shape attributes.
        """
        elem = PathElement()
        for k, v in orig_node.attrib.items():
            if k in _SHAPE_GEOM_ATTRS or k in ("id", "transform") or k in _INKSCAPE_LPE_ATTRS:
                continue
            if k.startswith(_SODIPODI_PREFIX):
                continue
            elem.set(k, v)

        elem.set("id", new_id)
        elem.set("d", self._pixel_path_to_layer_d(d_px, target_layer))

        # Preserve visual stroke-width if orig_node had a scale transform relative to target_layer
        orig_scale = self._transform_scale(get_node_transform(orig_node))
        layer_scale = self._transform_scale(get_node_transform(target_layer))
        scale_ratio = orig_scale / layer_scale if layer_scale > 1e-6 else 1.0

        style_str = elem.get("style", "")
        if abs(scale_ratio - 1.0) > 0.01 and "stroke-width" in style_str:
            items = [s for s in style_str.split(";") if s.strip()]
            new_items = []
            for item in items:
                if item.strip().startswith("stroke-width:"):
                    raw_sw = item.split(":", 1)[1].strip()
                    try:
                        sw_px = convert_length(raw_sw)
                        new_sw = sw_px * scale_ratio
                        new_items.append(f"stroke-width:{new_sw:.4f}")
                    except Exception:
                        new_items.append(item)
                else:
                    new_items.append(item)
            style_str = ";".join(new_items)

        if has_holes and "fill-rule:evenodd" not in style_str:
            items = [s for s in style_str.split(";") if s.strip() and not s.strip().startswith("fill-rule:")]
            items.append("fill-rule:evenodd")
            style_str = ";".join(items)

        if style_str:
            elem.set("style", style_str)

        return elem

    def _deduplicate_ids(self, root_elem: inkex.BaseElement, suffix: str):
        """Ensure `root_elem` and all its descendants have fresh unique IDs."""
        base_id = root_elem.get("id", "elem")
        root_elem.set("id", self.svg.get_unique_id(f"{base_id}{suffix}"))
        for desc in root_elem.iterdescendants():
            did = desc.get("id")
            if did:
                desc.set("id", self.svg.get_unique_id(f"{did}{suffix}"))

    def _clone_intact_node_to_parent(
        self,
        orig_node: inkex.BaseElement,
        suffix: str,
        target_parent: Group,
    ) -> inkex.BaseElement:
        """
        Clone `orig_node` intact into `target_parent`, preserving its exact world/canvas
        transform even when moved out of transformed parent groups/layers.
        """
        orig_t = get_node_transform(orig_node)
        parent_t = get_node_transform(target_parent)
        rel_t = (-parent_t) @ orig_t

        clone = deepcopy(orig_node)
        self._deduplicate_ids(clone, suffix)

        if self._is_identity_transform(rel_t):
            if "transform" in clone.attrib:
                del clone.attrib["transform"]
        else:
            clone.set("transform", str(rel_t))

        target_parent.append(clone)
        return clone

    def _split_or_assign_curved_group(
        self,
        cg_info: Dict,
        v_cuts: List[LineString],
        h_cuts: List[LineString],
        grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]],
        grid_layers: Dict[Tuple[int, int], Group],
        cols: int,
        overlap_px: float,
        hoop_geoms: Optional[Dict[int, List]] = None,
    ):
        """Split or assign a curved gradient group across the hoop grid, keeping guide curves with each piece."""
        fill_node = cg_info["fill_node"]
        guide_nodes = cg_info["guide_nodes"]
        fs = FillStitch(fill_node)
        shape = fs.shape

        if shape is None or shape.is_empty:
            return

        cell_polys, was_split = split_polygon_grid(shape, v_cuts, h_cuts, grid_boxes, overlap_px)
        if not cell_polys:
            return

        if not was_split and len(cell_polys) == 1:
            rc = next(iter(cell_polys.keys()))
            hoop_num = rc[0] * cols + rc[1] + 1
            target_layer = grid_layers[rc]
            g_clone = self._clone_intact_node_to_parent(
                cg_info["group_node"], f"_h{hoop_num}", target_layer
            )
            if hoop_geoms is not None and hoop_num in hoop_geoms:
                try:
                    hoop_geoms[hoop_num].append(shape)
                except Exception:
                    pass
            # Mark guide curves with ignore_object so they guide the gradient without stitching outside the hoop
            for child in g_clone:
                if child.tag in EMBROIDERABLE_TAGS:
                    f_method = (
                        child.get(INKSTITCH_ATTRIBS.get("fill_method", "inkstitch:fill_method"))
                        or child.get("{https://inkstitch.org/namespace}fill_method")
                        or child.get("inkstitch:fill_method")
                    )
                    g_type = (
                        child.get(INKSTITCH_ATTRIBS.get("gradient_type", "inkstitch:gradient_type"))
                        or child.get("{https://inkstitch.org/namespace}gradient_type")
                        or child.get("inkstitch:gradient_type")
                    )
                    if not (f_method == "linear_gradient_fill" and str(g_type) == "1"):
                        child.set(INKSTITCH_ATTRIBS["ignore_object"], "true")
            return

        # Group straddles cut lines: create a bundled curved gradient group in each participating hoop
        for (r, c), poly_part in sorted(cell_polys.items()):
            if poly_part is None or poly_part.is_empty:
                continue
            hoop_num = r * cols + c + 1
            target_layer = grid_layers[(r, c)]

            d_px, has_holes = self._polygon_to_pixel_d(poly_part)
            if not d_px:
                continue

            if hoop_geoms is not None and hoop_num in hoop_geoms:
                hoop_geoms[hoop_num].append(poly_part)

            g_part = Group(attrib={
                "id": self.svg.get_unique_id(f"curved_gradient_group_part{hoop_num}"),
            })
            target_layer.append(g_part)

            f_part = self._make_split_path_element(
                fill_node,
                self.svg.get_unique_id(f"{fill_node.get('id', 'fill')}_part{hoop_num}"),
                d_px,
                target_layer,
                has_holes=has_holes,
            )
            g_part.append(f_part)

            for gn in guide_nodes:
                g_copy = self._clone_intact_node_to_parent(gn, f"_h{hoop_num}", g_part)
                g_copy.set(INKSTITCH_ATTRIBS["ignore_object"], "true")

    @staticmethod
    def _set_style_prop(elem: inkex.BaseElement, prop: str, value: str):
        style_str = elem.get("style", "")
        items = [s for s in style_str.split(";") if s.strip() and not s.strip().startswith(f"{prop}:")]
        items.append(f"{prop}:{value}")
        elem.set("style", ";".join(items))
        if prop in elem.attrib:
            elem.set(prop, value)

    def _split_or_assign_element(
        self,
        elem: EmbroideryElement,
        v_cuts: List[LineString],
        h_cuts: List[LineString],
        grid_boxes: Dict[Tuple[int, int], Tuple[float, float, float, float]],
        grid_layers: Dict[Tuple[int, int], Group],
        cols: int,
        overlap_px: float,
        cloned_intact_nodes: Set[inkex.BaseElement],
        hoop_geoms: Optional[Dict[int, List]] = None,
    ):
        """Split or assign a standalone fill, stroke, or satin element across the hoop grid."""
        node = elem.node
        if node in cloned_intact_nodes:
            return

        # 1. Fill elements (including <path>, <rect>, <circle>, <ellipse>, etc.)
        if isinstance(elem, FillStitch):
            shape = elem.shape
            if shape is None or shape.is_empty:
                return

            cell_polys, was_split = split_polygon_grid(shape, v_cuts, h_cuts, grid_boxes, overlap_px)
            if not cell_polys:
                return

            if not was_split and len(cell_polys) == 1:
                cloned_intact_nodes.add(node)
                rc = next(iter(cell_polys.keys()))
                hoop_num = rc[0] * cols + rc[1] + 1
                self._clone_intact_node_to_parent(node, f"_h{hoop_num}", grid_layers[rc])
                if hoop_geoms is not None and hoop_num in hoop_geoms:
                    hoop_geoms[hoop_num].append(shape)
                return

            has_also_stroke = elem.stroke_color is not None
            for (r, c), poly_part in sorted(cell_polys.items()):
                if poly_part is None or poly_part.is_empty:
                    continue
                d_px, has_holes = self._polygon_to_pixel_d(poly_part)
                if not d_px:
                    continue
                hoop_num = r * cols + c + 1
                if hoop_geoms is not None and hoop_num in hoop_geoms:
                    hoop_geoms[hoop_num].append(poly_part)
                target_layer = grid_layers[(r, c)]
                part_elem = self._make_split_path_element(
                    node,
                    self.svg.get_unique_id(f"{node.get('id', 'path')}_part{hoop_num}"),
                    d_px,
                    target_layer,
                    has_holes=has_holes,
                )
                # Suppress stroke on split fill pieces so no border stitches along the internal cut seam
                if has_also_stroke:
                    self._set_style_prop(part_elem, "stroke", "none")
                target_layer.append(part_elem)
            return

        # 2. Running / Ripple / ZigZag Stroke elements (including outer strokes of filled shapes)
        if isinstance(elem, Stroke):
            try:
                mls = elem.as_multi_line_string()
            except Exception:
                mls = None

            if mls is None or mls.is_empty:
                if elem.fill_color is None:
                    cloned_intact_nodes.add(node)
                    self._clone_intact_node_to_parent(node, "_h1", grid_layers[(0, 0)])
                return

            input_lines = list(ensure_multi_line_string(mls).geoms)
            cell_lines, was_split = split_linestring_grid(input_lines, v_cuts, h_cuts, grid_boxes, overlap_px)
            if not cell_lines:
                return

            if not was_split and len(cell_lines) == 1 and elem.fill_color is None:
                cloned_intact_nodes.add(node)
                rc = next(iter(cell_lines.keys()))
                hoop_num = rc[0] * cols + rc[1] + 1
                self._clone_intact_node_to_parent(node, f"_h{hoop_num}", grid_layers[rc])
                if hoop_geoms is not None and hoop_num in hoop_geoms:
                    hoop_geoms[hoop_num].append(mls)
                return

            has_also_fill = elem.fill_color is not None
            for (r, c), seg_list in sorted(cell_lines.items()):
                if not seg_list:
                    continue
                csp = line_strings_to_csp(seg_list)
                d_px = str(inkex.paths.CubicSuperPath(csp))
                hoop_num = r * cols + c + 1
                if hoop_geoms is not None and hoop_num in hoop_geoms:
                    hoop_geoms[hoop_num].extend(seg_list)
                target_layer = grid_layers[(r, c)]
                part_elem = self._make_split_path_element(
                    node,
                    self.svg.get_unique_id(f"{node.get('id', 'stroke')}_stroke_part{hoop_num}" if has_also_fill else f"{node.get('id', 'stroke')}_part{hoop_num}"),
                    d_px,
                    target_layer,
                )
                if has_also_fill:
                    self._set_style_prop(part_elem, "fill", "none")
                target_layer.append(part_elem)
            return

        # 3. SatinColumn elements: check if within single hoop box or split rails across seams
        if isinstance(elem, SatinColumn):
            try:
                c_pt = elem.shape.centroid
                rc = classify_point_in_grid((c_pt.x, c_pt.y), v_cuts, h_cuts, grid_boxes)
            except Exception:
                rc = (0, 0)

            box_rc = grid_boxes.get(rc)
            fits_inside = False
            try:
                sb = elem.shape.bounds
                if box_rc is not None:
                    fits_inside = (
                        sb[0] >= box_rc[0]
                        and sb[1] >= box_rc[1]
                        and sb[2] <= box_rc[2]
                        and sb[3] <= box_rc[3]
                    )
            except Exception:
                fits_inside = True

            if fits_inside:
                cloned_intact_nodes.add(node)
                hoop_num = rc[0] * cols + rc[1] + 1
                self._clone_intact_node_to_parent(node, f"_h{hoop_num}", grid_layers.get(rc, grid_layers[(0, 0)]))
                if hoop_geoms is not None and hoop_num in hoop_geoms:
                    try:
                        hoop_geoms[hoop_num].append(elem.shape)
                    except Exception:
                        pass
                return

            # Spans across seam: split rails / subpaths with overlap_px
            try:
                mls = elem.shape
            except Exception:
                mls = None

            if mls is not None and not mls.is_empty:
                input_lines = list(ensure_multi_line_string(mls).geoms)
                cell_lines, was_split = split_linestring_grid(input_lines, v_cuts, h_cuts, grid_boxes, overlap_px)
                if was_split and cell_lines:
                    cloned_intact_nodes.add(node)
                    for (r, c), seg_list in sorted(cell_lines.items()):
                        if not seg_list:
                            continue
                        csp = line_strings_to_csp(seg_list)
                        d_px = str(inkex.paths.CubicSuperPath(csp))
                        hoop_num = r * cols + c + 1
                        target_layer = grid_layers[(r, c)]
                        part_elem = self._make_split_path_element(
                            node,
                            self.svg.get_unique_id(f"{node.get('id', 'satin')}_part{hoop_num}"),
                            d_px,
                            target_layer,
                        )
                        target_layer.append(part_elem)
                        if hoop_geoms is not None and hoop_num in hoop_geoms:
                            hoop_geoms[hoop_num].extend(seg_list)
                    return

            # Fallback if splitting was not possible
            cloned_intact_nodes.add(node)
            hoop_num = rc[0] * cols + rc[1] + 1
            self._clone_intact_node_to_parent(node, f"_h{hoop_num}", grid_layers.get(rc, grid_layers[(0, 0)]))
            if hoop_geoms is not None and hoop_num in hoop_geoms:
                try:
                    hoop_geoms[hoop_num].append(elem.shape)
                except Exception:
                    pass
            return

        # 4. Other element types: assign to the grid cell containing its centroid
        cloned_intact_nodes.add(node)
        try:
            c_pt = elem.shape.centroid
            rc = classify_point_in_grid((c_pt.x, c_pt.y), v_cuts, h_cuts, grid_boxes)
        except Exception:
            rc = (0, 0)
        hoop_num = rc[0] * cols + rc[1] + 1
        self._clone_intact_node_to_parent(node, f"_h{hoop_num}", grid_layers.get(rc, grid_layers[(0, 0)]))
        if hoop_geoms is not None and hoop_num in hoop_geoms:
            try:
                hoop_geoms[hoop_num].append(elem.shape)
            except Exception:
                pass

    def _add_registration_marks(
        self,
        hoop_layers: List[Group],
        hoops_list: List[Dict],
        pair_overlaps: List[Dict],
        size_px: float,
        all_design_geom=None,
        hoop_geoms: Optional[Dict[int, BaseGeometry]] = None,
    ):
        """
        Add needle registration crosshair marks '+' to EVERY participating hoop at index 0
        (the bottom of the hoop group so crosshairs are ALWAYS stitched FIRST).
        """
        marks_per_hoop: Dict[int, List[Dict]] = {h["index"]: [] for h in hoops_list}
        if hoop_geoms is None:
            hoop_geoms = {}

        for p_idx, pair in enumerate(pair_overlaps):
            ha = pair["hoop_a"]
            hb = pair["hoop_b"]
            geom_a = hoop_geoms.get(ha)
            geom_b = hoop_geoms.get(hb)

            marks_a = create_registration_crosshairs(
                pair["bounds"],
                orientation=pair["orientation"],
                size_mm=size_px,
                avoid_geom=all_design_geom,
                fallback_avoid_geom=geom_a,
            )
            marks_b = create_registration_crosshairs(
                pair["bounds"],
                orientation=pair["orientation"],
                size_mm=size_px,
                avoid_geom=all_design_geom,
                fallback_avoid_geom=geom_b,
            )

            for m in marks_a:
                if ha in marks_per_hoop:
                    marks_per_hoop[ha].append({
                        "id": f"p{p_idx + 1}_{m['id']}",
                        "path_d": m["path_d"],
                    })
            for m in marks_b:
                if hb in marks_per_hoop:
                    marks_per_hoop[hb].append({
                        "id": f"p{p_idx + 1}_{m['id']}",
                        "path_d": m["path_d"],
                    })

        for idx, layer in enumerate(hoop_layers):
            hoop_num = idx + 1
            h_marks = marks_per_hoop.get(hoop_num, [])
            if not h_marks:
                continue

            layer_scale = self._transform_scale(get_node_transform(layer))
            sw_user = max(0.01, (0.35 * PIXELS_PER_MM) / layer_scale)

            reg_group = Group(attrib={
                "id": self.svg.get_unique_id(f"hoop_{hoop_num}_registration"),
                INKSCAPE_LABEL: _(f"Registration Crosshairs (Hoop {hoop_num})"),
            })
            for m in h_marks:
                d_user = self._pixel_path_to_layer_d(m["path_d"], layer)
                p = PathElement(attrib={
                    "id": self.svg.get_unique_id(f"reg_crosshair_h{hoop_num}_{m['id']}"),
                    "d": d_user,
                    "style": f"fill:none;stroke:#FF00FF;stroke-width:{sw_user:.4f};stroke-linecap:square;",
                    INKSTITCH_ATTRIBS["stroke_method"]: "running_stitch",
                    INKSTITCH_ATTRIBS["running_stitch_length_mm"]: "1.5",
                })
                reg_group.append(p)

            # Insert at index 0: lowest z-order in the hoop group -> ALWAYS stitched FIRST!
            layer.insert(0, reg_group)

    def _add_basting_box_to_layer(self, layer: Group, bounds_px: Tuple[float, float, float, float]):
        """Add a running-stitch basting box around the perimeter of a hoop (in layer user units)."""
        d_px = create_basting_box(bounds_px, margin=2.0 * PIXELS_PER_MM)
        d_user = self._pixel_path_to_layer_d(d_px, layer)
        layer_scale = self._transform_scale(get_node_transform(layer))
        sw_user = max(0.01, (0.30 * PIXELS_PER_MM) / layer_scale)

        basting_path = PathElement(attrib={
            "id": self.svg.get_unique_id("hoop_basting_box"),
            INKSCAPE_LABEL: _("Basting Box"),
            "d": d_user,
            "style": f"fill:none;stroke:#00BCD4;stroke-width:{sw_user:.4f};",
            INKSTITCH_ATTRIBS["stroke_method"]: "running_stitch",
            INKSTITCH_ATTRIBS["running_stitch_length_mm"]: "4.0",
        })
        layer.insert(0, basting_path)

    def _archive_originals(self, curved_groups, standalone_elements, guides_layer):
        """Move original objects to a hidden ignored backup layer or delete them, and hide guides."""
        if self.options.keep_original:
            backup_layer = Group(attrib={
                "id": self.svg.get_unique_id("original_design_backup"),
                INKSCAPE_LABEL: _("Original Design (Unsplit Backup)"),
                INKSCAPE_GROUPMODE: "layer",
                "style": "display:none;",
            })
            self.document.getroot().append(backup_layer)
            try:
                add_layer_commands(backup_layer, ["ignore_layer"])
            except Exception:
                pass

            for cg in curved_groups:
                g = cg["group_node"]
                if g.getparent() is not None:
                    backup_layer.append(g)

            for elem in standalone_elements:
                n = elem.node
                if n.getparent() is not None and n.getparent() != backup_layer:
                    backup_layer.append(n)
        else:
            for cg in curved_groups:
                cg["group_node"].delete()
            for elem in standalone_elements:
                elem.node.delete()

        if guides_layer is not None:
            guides_layer.set("style", "display:none;")
