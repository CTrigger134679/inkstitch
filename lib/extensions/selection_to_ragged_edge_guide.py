# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import inkex
from inkex import Group

from ..elements import EmbroideryElement, FillStitch
from ..i18n import _
from ..svg.tags import (
    EMBROIDERABLE_TAGS,
    INKSCAPE_GROUPMODE,
    INKSCAPE_LABEL,
    INKSTITCH_ATTRIBS,
    SVG_GROUP_TAG,
)
from .base import InkstitchExtension


def _is_non_layer_group(node):
    return node.tag in (SVG_GROUP_TAG, "g") and node.get(INKSCAPE_GROUPMODE) != "layer"


def _has_visible_fill(node):
    element = EmbroideryElement(node)
    if element.fill_color is None:
        return False
    fill_opacity = element.get_style("fill-opacity", "1")
    try:
        return float(fill_opacity) > 0.0
    except (TypeError, ValueError):
        return str(fill_opacity).strip() != "0"


def _is_fill_shape_in_group(node):
    if node.tag not in EMBROIDERABLE_TAGS:
        return False
    if FillStitch._is_ragged_edge_guide(node):
        return False
    if node.get(INKSTITCH_ATTRIBS["ignore_object"]) == "true":
        return False
    return _has_visible_fill(node)


def _collect_fill_shapes_in_group(group_node):
    fills = []
    for child in group_node:
        if _is_non_layer_group(child):
            fills.extend(_collect_fill_shapes_in_group(child))
        elif _is_fill_shape_in_group(child):
            fills.append(child)
    return fills


def _move_node_preserving_transform(node, target_group):
    if node.getparent() == target_group:
        return
    world_t = node.composed_transform()
    group_t = target_group.composed_transform()
    target_group.append(node)
    node.transform = (-group_t) @ world_t


class SelectionToRaggedEdgeGuide(InkstitchExtension):
    """Enable ragged edge on selected fills or mark selected strokes as ragged edge guides."""

    def effect(self):
        if not self.svg.selection:
            inkex.errormsg(_("Please select a fill shape, a guide stroke path, or both."))
            return

        fill_nodes = []
        guide_nodes = []
        seen_fills = set()
        seen_guides = set()

        for node in self.svg.selection:
            if _is_non_layer_group(node):
                for fill_child in _collect_fill_shapes_in_group(node):
                    if fill_child not in seen_fills:
                        seen_fills.add(fill_child)
                        fill_nodes.append(fill_child)
            elif node.tag in EMBROIDERABLE_TAGS:
                if FillStitch._is_ragged_edge_guide(node) or not _has_visible_fill(node):
                    if node not in seen_guides:
                        seen_guides.add(node)
                        guide_nodes.append(node)
                else:
                    if node not in seen_fills:
                        seen_fills.add(node)
                        fill_nodes.append(node)

        if not fill_nodes and not guide_nodes:
            inkex.errormsg(_("Please select a fill shape, a guide stroke path, or both."))
            return

        if fill_nodes and guide_nodes:
            self._handle_fills_and_guides(fill_nodes, guide_nodes)
        elif guide_nodes:
            self._handle_guides_only(guide_nodes)
        else:
            self._handle_fills_only(fill_nodes)

    def _mark_as_ragged_guide(self, node):
        node.set("data-ragged-edge-guide", "true")
        node.set(INKSTITCH_ATTRIBS["ignore_object"], "true")
        node.set(INKSCAPE_LABEL, _("Ragged Edge Guide"))

        spec_style = node.specified_style()
        style = node.style
        style["fill"] = "none"

        stroke = spec_style.get("stroke")
        if not stroke or str(stroke).lower() == "none":
            style["stroke"] = "#00ACC1"

        dasharray = spec_style.get("stroke-dasharray")
        if not dasharray or str(dasharray).lower() == "none":
            style["stroke-dasharray"] = "4,3"
            style["stroke-linecap"] = "round"

        if not spec_style.get("stroke-width"):
            style["stroke-width"] = "1.5"

    def _handle_fills_and_guides(self, fill_nodes, guide_nodes):
        primary_fill = fill_nodes[0]
        parent = primary_fill.getparent()
        if parent is not None and _is_non_layer_group(parent):
            target_group = parent
        else:
            target_group = Group(attrib={"id": self.svg.get_unique_id("ragged_edge_group_")})
            if parent is not None:
                idx = list(parent).index(primary_fill)
                parent.insert(idx, target_group)
            else:
                self.svg.append(target_group)
            target_group.append(primary_fill)

        for f_node in fill_nodes[1:]:
            _move_node_preserving_transform(f_node, target_group)

        for g_node in guide_nodes:
            self._mark_as_ragged_guide(g_node)
            _move_node_preserving_transform(g_node, target_group)

        for f_node in fill_nodes:
            f_node.set(INKSTITCH_ATTRIBS["ragged_edge"], "true")
            f_node.set(INKSTITCH_ATTRIBS["ragged_edge_sides"], "3")

    def _handle_guides_only(self, guide_nodes):
        for g_node in guide_nodes:
            self._mark_as_ragged_guide(g_node)
            parent = g_node.getparent()
            if parent is not None and _is_non_layer_group(parent):
                for child in parent:
                    if child != g_node and _is_fill_shape_in_group(child):
                        child.set(INKSTITCH_ATTRIBS["ragged_edge"], "true")
                        child.set(INKSTITCH_ATTRIBS["ragged_edge_sides"], "3")

    @staticmethod
    def _handle_fills_only(fill_nodes):
        for f_node in fill_nodes:
            f_node.set(INKSTITCH_ATTRIBS["ragged_edge"], "true")
