"""Multi-Hoop Setup Extension.

Generates visual hoop bounding boxes (1D or 2D grid) and interactive, editable
wavy cut paths across oversized embroidery designs directly on the Inkscape canvas.
"""

# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import inkex
from inkex import Group, PathElement, Rectangle, TextElement, errormsg
from shapely import unary_union

from ..commands import add_layer_commands
from ..elements import iterate_nodes, nodes_to_elements
from ..i18n import _
from ..svg import PIXELS_PER_MM, get_correction_transform
from ..svg.tags import INKSCAPE_GROUPMODE, INKSCAPE_LABEL, INKSTITCH_ATTRIBS, SVG_GROUP_TAG
from .base import InkstitchExtension
from .utils.multi_hoop import (
    calculate_hoop_layout,
    create_registration_crosshairs,
    generate_wavy_cut_line,
    get_hoop_dimensions,
)


HOOP_COLORS = ["#1976D2", "#D32F2F", "#388E3C", "#7B1FA2", "#E65100", "#0097A7", "#5D4037", "#C2185B"]


class MultiHoopSetup(InkstitchExtension):
    """Sets up multi-hoop boundaries and editable cut lines for oversized embroidery designs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arg_parser.add_argument("--notebook")

        # Hoop size settings
        self.arg_parser.add_argument(
            "--hoop-preset", "--hoop_preset", type=str, default="brother_100x100", dest="hoop_preset",
            help="Hoop preset size"
        )
        self.arg_parser.add_argument(
            "--custom-width", "--custom_width", type=float, default=100.0, dest="custom_width",
            help="Custom hoop width (mm or in)"
        )
        self.arg_parser.add_argument(
            "--custom-height", "--custom_height", type=float, default=100.0, dest="custom_height",
            help="Custom hoop height (mm or in)"
        )
        self.arg_parser.add_argument(
            "--units", type=str, default="mm", dest="units",
            help="Units for custom size (mm or in)"
        )

        # Layout settings
        self.arg_parser.add_argument(
            "-d", "--direction", type=str, default="auto", dest="direction",
            help="Hooping orientation: auto, grid, horizontal, or vertical"
        )
        self.arg_parser.add_argument(
            "--overlap-margin", "--overlap_margin", type=float, default=15.0, dest="overlap_margin",
            help="Minimum hoop overlap margin (mm)"
        )

        # Seam cut line settings
        self.arg_parser.add_argument(
            "-s", "--seam-style", "--seam_style", type=str, default="wavy", dest="seam_style",
            help="Cut line style: wavy, jigsaw, or straight"
        )
        self.arg_parser.add_argument(
            "--wave-amplitude", "--wave_amplitude", type=float, default=6.0, dest="wave_amplitude",
            help="Wave amplitude deviation (mm)"
        )
        self.arg_parser.add_argument(
            "--wave-wavelength", "--wave_wavelength", type=float, default=25.0, dest="wave_wavelength",
            help="Wave wavelength (mm)"
        )

    def effect(self):
        # Determine design bounding box (in internal pixel space)
        bounds_res = self._get_design_bounds()
        if bounds_res is None:
            errormsg(_("No embroiderable objects found in selection or document to set up multi-hooping."))
            return
        bounds, target_ids, design_geom = bounds_res

        hoop_w_mm, hoop_h_mm = get_hoop_dimensions(
            self.options.hoop_preset,
            self.options.custom_width,
            self.options.custom_height,
            self.options.units,
        )

        # Convert mm to internal pixel units
        hoop_w_px = hoop_w_mm * PIXELS_PER_MM
        hoop_h_px = hoop_h_mm * PIXELS_PER_MM
        overlap_margin_px = self.options.overlap_margin * PIXELS_PER_MM
        wave_amp_px = self.options.wave_amplitude * PIXELS_PER_MM
        wave_len_px = self.options.wave_wavelength * PIXELS_PER_MM

        layout = calculate_hoop_layout(
            bounds,
            hoop_w_px,
            hoop_h_px,
            direction=self.options.direction,
            overlap_margin=overlap_margin_px,
        )

        guides_layer = self._get_or_create_guides_layer()
        guides_layer.set("style", "display:inline;")

        # Apply correction transform so children in pixel space align 1:1 with canvas
        corr_t = get_correction_transform(guides_layer, child=False)
        guides_layer.set("transform", corr_t)

        cols = layout["cols"]
        rows = layout["rows"]

        # Store metadata attributes on guides layer for MultiHoopSplit
        guides_layer.set("inkstitch:hoop_width_mm", str(hoop_w_mm))
        guides_layer.set("inkstitch:hoop_height_mm", str(hoop_h_mm))
        guides_layer.set("inkstitch:hoop_width_px", str(hoop_w_px))
        guides_layer.set("inkstitch:hoop_height_px", str(hoop_h_px))
        guides_layer.set("inkstitch:direction", layout["direction"])
        guides_layer.set("inkstitch:cols", str(cols))
        guides_layer.set("inkstitch:rows", str(rows))
        guides_layer.set("inkstitch:overlap_margin_mm", str(self.options.overlap_margin))
        guides_layer.set("inkstitch:overlap_margin_px", str(overlap_margin_px))
        guides_layer.set("inkstitch:hoop_count", str(len(layout["hoops"])))
        if target_ids:
            guides_layer.set("data-target-ids", ",".join(target_ids))
        else:
            guides_layer.attrib.pop("data-target-ids", None)

        is_grid = cols > 1 and rows > 1

        # Draw hoop boundary boxes
        for i, hoop in enumerate(layout["hoops"]):
            hx0, hy0, hx1, hy1 = hoop["bounds"]
            r_idx = hoop["row"]
            c_idx = hoop["col"]
            color = HOOP_COLORS[i % len(HOOP_COLORS)]

            rect = Rectangle(
                x=str(round(hx0, 2)),
                y=str(round(hy0, 2)),
                width=str(round(hx1 - hx0, 2)),
                height=str(round(hy1 - hy0, 2)),
                attrib={
                    "id": self.svg.get_unique_id(f"multi_hoop_box_{i + 1}"),
                    "class": "multi_hoop_boundary",
                    "data-hoop-index": str(hoop["index"]),
                    "data-hoop-row": str(r_idx),
                    "data-hoop-col": str(c_idx),
                    "style": f"fill:none;stroke:{color};stroke-width:1.5px;stroke-dasharray:6,4;opacity:0.85;",
                }
            )
            guides_layer.append(rect)

            # Position text label near outer corner of hoop in 2D grids so labels don't overlap
            label_y = hy1 - 5.0 if (is_grid and r_idx == rows - 1) else hy0 + 13.0
            label_x = hx0 + 4.0
            grid_tag = f" (R{r_idx + 1}C{c_idx + 1})" if is_grid else ""

            text = TextElement(
                x=str(round(label_x, 2)),
                y=str(round(label_y, 2)),
                attrib={
                    "id": self.svg.get_unique_id(f"multi_hoop_label_{i + 1}"),
                    "style": f"font-size:10px;font-family:sans-serif;font-weight:bold;fill:{color};",
                }
            )
            text.text = f"{hoop['label']}{grid_tag} [{hoop_w_mm:.0f}x{hoop_h_mm:.0f}mm]"
            guides_layer.append(text)

        # Generate editable cut lines for each vertical and horizontal seam
        created_cut_lines = []
        for seam in layout["seams"]:
            seam_idx = seam["index"]
            _, cut_d = generate_wavy_cut_line(
                seam["bounds"],
                orientation=seam["orientation"],
                style=self.options.seam_style,
                amplitude=wave_amp_px,
                wavelength=wave_len_px,
                margin=12.0 * PIXELS_PER_MM,
            )

            cut_path = PathElement(
                attrib={
                    "id": self.svg.get_unique_id(f"multi_hoop_cut_line_{seam_idx}"),
                    "class": "multi_hoop_cut_line",
                    "data-seam-orientation": seam["orientation"],
                    "data-seam-axis-index": str(seam.get("axis_index", 0)),
                    "d": cut_d,
                    "style": "fill:none;stroke:#FF9800;stroke-width:2.0px;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:8,4;",
                }
            )
            guides_layer.append(cut_path)
            created_cut_lines.append(cut_path)

        # Generate registration preview crosshairs for each adjacent hoop pair
        for p_idx, pair in enumerate(layout["pair_overlaps"]):
            reg_marks = create_registration_crosshairs(
                pair["bounds"],
                orientation=pair["orientation"],
                size_mm=6.0 * PIXELS_PER_MM,
                avoid_geom=design_geom,
            )
            for m_idx, mark in enumerate(reg_marks):
                reg_elem = PathElement(
                    attrib={
                        "id": self.svg.get_unique_id(f"multi_hoop_reg_preview_{p_idx + 1}_{m_idx + 1}"),
                        "class": "multi_hoop_reg_preview",
                        "d": mark["path_d"],
                        "style": "fill:none;stroke:#9C27B0;stroke-width:1.2px;stroke-linecap:square;",
                    }
                )
                guides_layer.append(reg_elem)

        # Select the newly created cut lines so user can edit them with Node tool
        if created_cut_lines:
            self.svg.selection.set(*created_cut_lines)

    @staticmethod
    def _is_guide_or_backup_node(node: inkex.BaseElement) -> bool:
        nid = node.get("id", "")
        if nid.startswith("multi_hoop_") or nid.startswith("reg_crosshair_"):
            return True
        curr = node
        while curr is not None:
            cid = curr.get("id", "")
            if cid == "multi_hoop_guides" or cid.startswith("original_design_backup"):
                return True
            curr = curr.getparent()
        return False

    def _get_design_bounds(self):
        """Compute the bounding box, target selection IDs, and union geometry in pixel space."""
        design_sel = None
        target_ids = []
        if self.svg.selection:
            filtered = [n for n in self.svg.selection if not self._is_guide_or_backup_node(n)]
            if filtered:
                design_sel = filtered
                for n in filtered:
                    nid = n.get("id")
                    if nid:
                        target_ids.append(nid)

                    # If child of a non-layer curved-gradient <g> group is selected, include group and its children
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
                                pid = parent.get("id")
                                if pid:
                                    target_ids.append(pid)
                                for ch in parent:
                                    cid = ch.get("id")
                                    if cid:
                                        target_ids.append(cid)
                        curr = parent

                # Also if n itself is a curved-gradient group
                for n in filtered:
                    if (
                        n.tag in (SVG_GROUP_TAG, "g")
                        and n.get(INKSCAPE_GROUPMODE) != "layer"
                    ):
                        has_cg = False
                        for ch in n:
                            g_type = (
                                ch.get(INKSTITCH_ATTRIBS.get("gradient_type", "inkstitch:gradient_type"))
                                or ch.get("{https://inkstitch.org/namespace}gradient_type")
                                or ch.get("inkstitch:gradient_type")
                            )
                            if str(g_type) == "1":
                                has_cg = True
                                break
                        if has_cg:
                            nid = n.get("id")
                            if nid:
                                target_ids.append(nid)
                            for ch in n:
                                cid = ch.get("id")
                                if cid:
                                    target_ids.append(cid)

                target_ids = list(dict.fromkeys(target_ids))

        nodes = iterate_nodes(self.document.getroot(), selection=design_sel, troubleshoot=True)
        elements = nodes_to_elements(nodes)
        if not elements:
            return None

        minx, miny, maxx, maxy = float("inf"), float("inf"), float("-inf"), float("-inf")
        found = False
        geoms = []

        for elem in elements:
            if self._is_guide_or_backup_node(elem.node):
                continue

            try:
                shape = elem.shape
                if shape is not None and not shape.is_empty:
                    b = shape.bounds
                    minx = min(minx, b[0])
                    miny = min(miny, b[1])
                    maxx = max(maxx, b[2])
                    maxy = max(maxy, b[3])
                    found = True
                    geoms.append(shape.buffer(0) if not shape.is_valid else shape)
            except Exception:
                pass

        if not found or minx == float("inf"):
            return None

        try:
            design_geom = unary_union(geoms) if geoms else None
        except Exception:
            design_geom = None

        return (minx, miny, maxx, maxy), target_ids, design_geom

    def _get_or_create_guides_layer(self):
        """Return or create a dedicated 'Multi-Hoop Guides' layer with ignore_layer command."""
        layer = self.document.xpath("//svg:g[@id='multi_hoop_guides']", namespaces=inkex.NSS)
        if layer:
            g = layer[0]
            del g[:]
            return g

        root = self.document.getroot()
        g = Group(attrib={
            "id": "multi_hoop_guides",
            INKSCAPE_LABEL: _("Multi-Hoop Guides"),
            INKSCAPE_GROUPMODE: "layer",
        })
        root.append(g)

        try:
            add_layer_commands(g, ["ignore_layer"])
        except Exception:
            pass

        return g
