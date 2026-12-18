# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from inkex import Boolean, Group, LinearGradient, Path, PathElement, Stop, errormsg

from ..elements import node_to_elements
from ..i18n import _
from ..svg import get_node_transform
from ..svg.tags import INKSCAPE_GROUPMODE, INKSCAPE_LABEL, INKSTITCH_ATTRIBS
from .base import InkstitchExtension
from .utils.gradient_blender import GradientBlender


class GradientBlend(InkstitchExtension):
    """
    Creates a transition blend shape with a linear gradient between two adjacent or near shapes.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arg_parser.add_argument("--notebook")
        self.arg_parser.add_argument(
            "-w", "--blend-width-mm", "--blend_width_mm", type=float, default=8.0, dest="blend_width_mm",
            help="Total width of the gradient blend band (mm)"
        )
        self.arg_parser.add_argument(
            "-o", "--offset-mm", "--offset_mm", type=float, default=0.0, dest="offset_mm",
            help="Offset bias across the seam (mm)"
        )
        self.arg_parser.add_argument(
            "-s", "--shape-mode", "--shape_mode", type=str, default="band", dest="shape_mode",
            help="Shape mode: band (transition band along seam) or union (combined unified shape)"
        )
        self.arg_parser.add_argument(
            "-t", "--trim-mode", "--trim_mode", type=str, default="keep", dest="trim_mode",
            help="Original shapes: keep (underlay), trim (carve blend), or hide"
        )
        self.arg_parser.add_argument(
            "-l", "--layer-mode", "--layer_mode", type=str, default="top_of_layer", dest="layer_mode",
            help="Layer placement: top_of_layer (top of current layer) or new_layer (new layer on top)"
        )
        self.arg_parser.add_argument(
            "-a", "--auto-angle", "--auto_angle", type=Boolean, default=True, dest="auto_angle",
            help="Auto-align gradient vector perpendicular to the seam"
        )
        self.arg_parser.add_argument(
            "-m", "--manual-angle", "--manual_angle", type=float, default=0.0, dest="manual_angle",
            help="Manual gradient angle in degrees (if auto_angle is false)"
        )

    def effect(self):
        selected_nodes = list(self.svg.selection)
        if len(selected_nodes) != 2:
            errormsg(_("Please select exactly two shapes to create a gradient blend between them."))
            return

        node1, node2 = selected_nodes[0], selected_nodes[1]
        el1 = node_to_elements(node1)
        el2 = node_to_elements(node2)

        if not el1 or not el2 or not hasattr(el1[0], 'shape') or not hasattr(el2[0], 'shape'):
            errormsg(_("Both selected elements must be valid filled shapes."))
            return

        color1 = self._get_node_color(el1[0], node1, default="#ff0000")
        color2 = self._get_node_color(el2[0], node2, default="#0000ff")

        blender = GradientBlender(
            shape1=el1[0].shape,
            shape2=el2[0].shape,
            color1=color1,
            color2=color2,
            width_mm=self.options.blend_width_mm,
            offset_mm=self.options.offset_mm,
            shape_mode=self.options.shape_mode,
            trim_mode=self.options.trim_mode,
            auto_angle=self.options.auto_angle,
            manual_angle_deg=self.options.manual_angle,
        )

        result = blender.blend()
        if result is None:
            errormsg(_("Could not generate a gradient blend. Ensure the two shapes are adjacent or near each other."))
            return

        target_layer = self._get_target_layer(node1, node2)
        self._apply_blend_result(result, node1, node2, target_layer)

    def _get_node_color(self, element, node, default="#000000") -> str:
        """Extract hex/rgb color string from element or node."""
        if hasattr(element, 'color') and element.color:
            return str(element.color)
        fill = node.style.get('fill')
        if fill and not fill.startswith('url'):
            return str(fill)
        return default

    def _find_layer(self, node):
        """Find the enclosing Inkscape layer element for a node, if any."""
        curr = node
        root = self.svg if hasattr(self, 'svg') and self.svg is not None else None
        while curr is not None and curr != root:
            if getattr(curr, 'groupmode', None) == 'layer' or \
               curr.get(INKSCAPE_GROUPMODE) == 'layer' or \
               curr.get('inkscape:groupmode') == 'layer':
                return curr
            curr = curr.getparent()
        return None

    def _get_target_layer(self, node1, node2):
        """Determine target layer where the blend path will be placed on top."""
        if self.options.layer_mode == "new_layer":
            return self._get_or_create_top_layer()

        # top_of_layer: find highest layer containing either of the selected shapes
        layer1 = self._find_layer(node1)
        layer2 = self._find_layer(node2)

        if layer1 is not None and layer2 is not None:
            if layer1 == layer2:
                return layer1
            all_layers = [g for g in self.svg if g.get(INKSCAPE_GROUPMODE) == 'layer']
            idx1 = all_layers.index(layer1) if layer1 in all_layers else -1
            idx2 = all_layers.index(layer2) if layer2 in all_layers else -1
            return layer2 if idx2 > idx1 else layer1

        if layer1 is not None:
            return layer1
        if layer2 is not None:
            return layer2

        layer = self.get_current_layer()
        if layer is not None and layer is not self.document.getroot():
            return layer
        return node1.getparent() if node1.getparent() is not None else self.svg

    def _get_or_create_top_layer(self):
        """Find or create a top-level 'Gradient Blends' layer at the top of document."""
        for g in self.svg:
            if g.get(INKSCAPE_GROUPMODE) == 'layer' and (g.label == 'Gradient Blends' or g.get(INKSCAPE_LABEL) == 'Gradient Blends'):
                self.svg.append(g)
                return g

        new_layer = Group()
        new_layer.set(INKSCAPE_GROUPMODE, 'layer')
        new_layer.set(INKSCAPE_LABEL, 'Gradient Blends')
        new_layer.label = 'Gradient Blends'
        new_layer.set('id', self.svg.get_unique_id('layer_gradient_blends_'))
        self.svg.append(new_layer)
        return new_layer

    def _create_linear_gradient(self, result, inv_t) -> str:
        """Create an SVG linearGradient in defs transformed into target coordinate space."""
        grad = self.svg.defs.add(LinearGradient())
        grad_id = self.svg.get_unique_id('linearGradient_blend_')
        grad.set('id', grad_id)

        start_pt = inv_t.apply_to_point(result.start_pt)
        end_pt = inv_t.apply_to_point(result.end_pt)

        grad.set('x1', f"{start_pt[0]:.4f}")
        grad.set('y1', f"{start_pt[1]:.4f}")
        grad.set('x2', f"{end_pt[0]:.4f}")
        grad.set('y2', f"{end_pt[1]:.4f}")
        grad.set('gradientUnits', 'userSpaceOnUse')

        stop1 = grad.add(Stop())
        stop1.set('offset', '0%')
        stop1.style['stop-color'] = result.color1
        stop1.style['stop-opacity'] = '1'

        stop2 = grad.add(Stop())
        stop2.set('offset', '100%')
        stop2.style['stop-color'] = result.color2
        stop2.style['stop-opacity'] = '1'

        return grad_id

    def _apply_blend_result(self, result, node1, node2, target_layer):
        """Create SVG gradient blend path element in target_layer and update originals."""
        inv_t = -get_node_transform(target_layer)
        grad_id = self._create_linear_gradient(result, inv_t)

        transformed_path = Path(result.band_d).transform(inv_t)

        blend_path = PathElement()
        blend_path.set('id', self.svg.get_unique_id('path_gradient_blend_'))
        blend_path.set('d', str(transformed_path))
        blend_path.style['fill'] = f"url(#{grad_id})"
        blend_path.style['fill-rule'] = 'evenodd'
        blend_path.style['stroke'] = 'none'
        blend_path.set(INKSTITCH_ATTRIBS['fill_method'], 'linear_gradient_fill')
        blend_path.label = f"Gradient Blend: {result.color1} to {result.color2}"

        # Append to target_layer so it is placed at the top of the layer
        target_layer.append(blend_path)

        if self.options.trim_mode == "trim":
            if result.trimmed_d1 is not None:
                if result.trimmed_d1 == "":
                    node1.style['display'] = 'none'
                else:
                    inv_t1 = -get_node_transform(node1)
                    p1_trans = Path(result.trimmed_d1).transform(inv_t1)
                    self._update_node_path(node1, str(p1_trans))
            if result.trimmed_d2 is not None:
                if result.trimmed_d2 == "":
                    node2.style['display'] = 'none'
                else:
                    inv_t2 = -get_node_transform(node2)
                    p2_trans = Path(result.trimmed_d2).transform(inv_t2)
                    self._update_node_path(node2, str(p2_trans))
        elif self.options.trim_mode == "hide":
            node1.style['display'] = 'none'
            node2.style['display'] = 'none'

        # Select the newly created blend path
        self.svg.selection.set(blend_path)

    def _update_node_path(self, node, path_d: str):
        """Update node's path data, converting non-path shapes (rect, circle) to PathElement if needed."""
        if isinstance(node, PathElement):
            node.set('d', path_d)
            keys_to_remove = [k for k in node.attrib.keys() if 'sodipodi' in k.lower() or k in ('cx', 'cy', 'rx', 'ry', 'r', 'start', 'end')]
            for k in keys_to_remove:
                del node.attrib[k]
            return node

        new_path = PathElement()
        orig_id = node.get('id')
        for k, v in node.attrib.items():
            if k not in ('x', 'y', 'width', 'height', 'rx', 'ry', 'cx', 'cy', 'r', 'points', 'd', 'id') and 'sodipodi' not in k.lower():
                new_path.set(k, v)
        new_path.set('d', path_d)

        parent = node.getparent()
        if parent is not None:
            idx = parent.index(node)
            parent.remove(node)
            new_path.set('id', orig_id or self.svg.get_unique_id('path_'))
            parent.insert(idx, new_path)
            return new_path
        return node
