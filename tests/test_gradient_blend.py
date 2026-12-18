# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from io import BytesIO
import math
from shapely.geometry import box

import inkex
from lib.elements import node_to_elements
from lib.extensions.gradient_blend import GradientBlend
from lib.extensions.utils.gradient_blender import GradientBlender, shapely_to_svg_path_d


def test_gradient_blender_overlapping_boxes():
    """Verify GradientBlender with two overlapping adjacent boxes."""
    # Box 1: [0, 0] to [20, 20] (width 20, height 20)
    # Box 2: [18, 0] to [40, 20] (2mm overlap along x = 18..20)
    box1 = box(0, 0, 20, 20)
    box2 = box(18, 0, 40, 20)

    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#ff0000",
        color2="#0000ff",
        width_mm=8.0,
        offset_mm=0.0,
        shape_mode="band",
        trim_mode="keep",
        auto_angle=True
    )
    result = blender.blend()
    assert result is not None
    assert result.color1 == "#ff0000"
    assert result.color2 == "#0000ff"
    assert result.band_d.startswith("M")
    assert result.band_d.endswith("Z")

    # The gradient direction vector should point mainly in +x direction (from box1 toward box2)
    start_x, start_y = result.start_pt
    end_x, end_y = result.end_pt
    assert end_x > start_x
    # Gradient distance in document units converted to mm should be approximately width_mm (8mm)
    dist_px = ((end_x - start_x)**2 + (end_y - start_y)**2)**0.5
    dist_mm = dist_px / (96.0 / 25.4)
    assert abs(dist_mm - 8.0) < 1.0


def test_gradient_blender_near_edges_with_gap():
    """Verify GradientBlender bridges a gap between two near shapes."""
    # Box 1: [0, 0] to [20, 20]
    # Box 2: [22, 0] to [42, 20] (2mm gap between x=20 and x=22)
    box1 = box(0, 0, 20, 20)
    box2 = box(22, 0, 42, 20)

    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#112233",
        color2="#445566",
        width_mm=10.0,
        offset_mm=0.0,
        shape_mode="band",
        trim_mode="keep",
        auto_angle=True
    )
    result = blender.blend()
    assert result is not None
    assert result.band_d.startswith("M")
    assert result.band_d.endswith("Z")
    start_x, _ = result.start_pt
    end_x, _ = result.end_pt
    assert end_x > start_x


def test_gradient_blender_union_shape_mode():
    """Verify shape_mode='union' combines the shapes fully."""
    box1 = box(0, 0, 20, 20)
    box2 = box(19, 0, 40, 20)

    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#ff0000",
        color2="#00ff00",
        width_mm=6.0,
        offset_mm=0.0,
        shape_mode="union",
        trim_mode="keep",
        auto_angle=True
    )
    result = blender.blend()
    assert result is not None
    assert result.band_d.startswith("M")
    # Union area should cover the full combined bounding box approximately [0, 0] to [40, 20]
    # Box 1 area = 400, Box 2 area = 420, Overlap = 20, Total = 800
    assert result.trimmed_d1 is None
    assert result.trimmed_d2 is None


def test_gradient_blender_trim_mode():
    """Verify trim_mode='trim' generates trimmed paths for both original shapes."""
    box1 = box(0, 0, 20, 20)
    box2 = box(18, 0, 40, 20)

    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#ff0000",
        color2="#0000ff",
        width_mm=8.0,
        offset_mm=0.0,
        shape_mode="band",
        trim_mode="trim",
        auto_angle=True
    )
    result = blender.blend()
    assert result is not None
    assert result.trimmed_d1 is not None
    assert result.trimmed_d2 is not None
    assert result.trimmed_d1.startswith("M")
    assert result.trimmed_d2.startswith("M")


def test_gradient_blender_manual_angle():
    """Verify manual gradient angle rotates start/end points properly."""
    box1 = box(0, 0, 20, 20)
    box2 = box(18, 0, 40, 20)

    # 90 degrees: vector should point in +y direction
    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#ff0000",
        color2="#0000ff",
        width_mm=10.0,
        offset_mm=0.0,
        shape_mode="band",
        trim_mode="keep",
        auto_angle=False,
        manual_angle_deg=90.0
    )
    result = blender.blend()
    assert result is not None
    start_x, start_y = result.start_pt
    end_x, end_y = result.end_pt
    assert abs(end_x - start_x) < 0.1
    assert end_y > start_y


def test_shapely_to_svg_path_d_polygon_and_multipolygon():
    """Verify conversion of shapely Polygon and MultiPolygon to SVG path string."""
    b1 = box(0, 0, 10, 10)
    b2 = box(20, 0, 30, 10)
    mp = b1.union(b2)
    path_d = shapely_to_svg_path_d(mp)
    assert path_d.count("M") == 2
    assert path_d.count("Z") == 2


def test_gradient_blend_extension_requires_two_elements():
    """Verify error reporting when selection is not exactly two shapes."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg">
        <path id="p1" d="M 0 0 L 10 0 L 10 10 L 0 10 Z" style="fill:#ff0000"/>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments([])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    p1 = ext.svg.getElementById("p1")
    ext.svg.selection.set(p1)

    # Only 1 selected: should not add any gradient or new path
    ext.effect()
    assert len(ext.svg.defs) == 0
    assert len(ext.svg.findall("{http://www.w3.org/2000/svg}path")) == 1


def test_gradient_blend_extension_success():
    """Verify end-to-end execution of GradientBlend extension."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     width="50mm" height="50mm" viewBox="0 0 50 50">
        <defs id="defs1"/>
        <g id="layer1">
            <path id="p1" d="M 0 0 L 20 0 L 20 20 L 0 20 Z" style="fill:#ff0000"/>
            <path id="p2" d="M 18 0 L 40 0 L 40 20 L 18 20 Z" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--blend_width_mm=8.0", "--shape_mode=band", "--trim_mode=keep"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    p1 = ext.svg.getElementById("p1")
    p2 = ext.svg.getElementById("p2")
    ext.svg.selection.set(p1, p2)

    ext.effect()

    # Verify defs contains a linearGradient with two stops (#ff0000 and #0000ff)
    grads = ext.svg.defs.findall("{http://www.w3.org/2000/svg}linearGradient")
    assert len(grads) == 1
    grad = grads[0]
    stops = grad.findall("{http://www.w3.org/2000/svg}stop")
    assert len(stops) == 2
    assert stops[0].style.get("stop-color") == "#ff0000"
    assert stops[1].style.get("stop-color") == "#0000ff"

    # Verify a new path was added with inkstitch:fill_method="linear_gradient_fill"
    paths = ext.svg.findall(".//{http://www.w3.org/2000/svg}path")
    assert len(paths) == 3
    blend_path = paths[-1]
    assert blend_path.get("inkstitch:fill_method") == "linear_gradient_fill"
    assert f"url(#{grad.get('id')})" in blend_path.style.get("fill")

    # Verify Ink/Stitch element creation and stitch plan generation for the blend path
    elements = node_to_elements(blend_path)
    assert len(elements) == 1
    el = elements[0]
    assert el.fill_method == "linear_gradient_fill"
    stitch_groups = el.to_stitch_groups(previous_stitch_group=None)
    assert len(stitch_groups) >= 2
    # Both thread colors should be represented in stitch groups
    colors = [f"#{sg.color[0]:02x}{sg.color[1]:02x}{sg.color[2]:02x}" for sg in stitch_groups]
    assert "#ff0000" in colors
    assert "#0000ff" in colors
    assert all(len(sg.stitches) > 0 for sg in stitch_groups)


def test_gradient_blend_extension_trim_and_hide_modes():
    """Verify trim_mode='trim' updates path 'd' and trim_mode='hide' hides original elements."""
    # Test trim
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     width="50mm" height="50mm" viewBox="0 0 50 50">
        <defs id="defs1"/>
        <g id="layer1">
            <path id="p1" d="M 0 0 L 20 0 L 20 20 L 0 20 Z" style="fill:#ff0000"/>
            <path id="p2" d="M 18 0 L 40 0 L 40 20 L 18 20 Z" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--trim_mode=trim"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()
    p1 = ext.svg.getElementById("p1")
    p2 = ext.svg.getElementById("p2")
    orig_d1 = p1.get("d")
    ext.svg.selection.set(p1, p2)
    ext.effect()
    # Path d should have changed after trimming
    assert p1.get("d") != orig_d1

    # Test hide
    ext2 = GradientBlend()
    ext2.parse_arguments(["--trim_mode=hide"])
    doc2 = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext2.document = doc2
    ext2.svg = doc2.getroot()
    p1_2 = ext2.svg.getElementById("p1")
    p2_2 = ext2.svg.getElementById("p2")
    ext2.svg.selection.set(p1_2, p2_2)
    ext2.effect()
    assert p1_2.style.get("display") == "none"
    assert p2_2.style.get("display") == "none"


def test_gradient_blend_viewbox_scaling_and_placement():
    """Verify generated blend path has exact coordinates and size matching A4 mm viewBox."""
    # Standard Inkscape A4 document: width 210mm, height 297mm, viewBox="0 0 210 297"
    # In such a document, 1 viewBox unit = 1 mm, whereas stitch space has 3.7795 px/mm.
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                     width="210mm" height="297mm" viewBox="0 0 210 297">
        <defs id="defs1"/>
        <g id="layer1" inkscape:groupmode="layer">
            <rect id="r1" x="20" y="20" width="30" height="30" style="fill:#ff0000"/>
            <rect id="r2" x="48" y="20" width="30" height="30" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--blend_width_mm=8.0", "--shape_mode=band", "--trim_mode=keep", "--layer_mode=top_of_layer"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    r1 = ext.svg.getElementById("r1")
    r2 = ext.svg.getElementById("r2")
    ext.svg.selection.set(r1, r2)
    ext.effect()

    # Verify blend path was created
    layer = ext.svg.getElementById("layer1")
    paths = layer.findall(".//{http://www.w3.org/2000/svg}path")
    assert len(paths) == 1
    blend_path = paths[0]

    # Verify bounding box is in viewBox mm coordinates, NOT scaled up by 3.78x
    bbox = blend_path.bounding_box()
    # Seam is between x=48 and x=50 (width 2mm). Band width is 8mm -> spans ~x=45 to x=53
    assert 40.0 < bbox.left < 47.0
    assert 51.0 < bbox.right < 58.0
    assert bbox.width < 15.0  # Must be approximately 8-10mm, NOT 30-40mm!
    assert 18.0 < bbox.top < 22.0
    assert 48.0 < bbox.bottom < 52.0

    # Verify linearGradient coordinates match viewBox units
    grads = ext.svg.defs.findall("{http://www.w3.org/2000/svg}linearGradient")
    assert len(grads) == 1
    grad = grads[0]
    x1 = float(grad.get("x1"))
    x2 = float(grad.get("x2"))
    assert 40.0 < x1 < 50.0
    assert 48.0 < x2 < 60.0


def test_gradient_blend_layer_placement_top_of_layer():
    """Verify blend path is appended at the top of the layer containing the parent shapes."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                     width="100mm" height="100mm" viewBox="0 0 100 100">
        <defs id="defs1"/>
        <g id="layer1" inkscape:groupmode="layer">
            <path id="p1" d="M 10 10 L 30 10 L 30 30 L 10 30 Z" style="fill:#ff0000"/>
            <path id="p2" d="M 28 10 L 48 10 L 48 30 L 28 30 Z" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--layer_mode=top_of_layer"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    p1 = ext.svg.getElementById("p1")
    p2 = ext.svg.getElementById("p2")
    ext.svg.selection.set(p1, p2)
    ext.effect()

    layer = ext.svg.getElementById("layer1")
    # blend_path should be the last child of layer1 (on top of p1 and p2)
    children = list(layer)
    assert len(children) == 3
    blend_path = children[-1]
    assert "linearGradient_blend" in blend_path.style.get("fill", "")


def test_gradient_blend_layer_placement_new_layer():
    """Verify blend path is added into a new dedicated 'Gradient Blends' layer on top."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
                     width="100mm" height="100mm" viewBox="0 0 100 100">
        <defs id="defs1"/>
        <g id="layer1" inkscape:groupmode="layer">
            <path id="p1" d="M 10 10 L 30 10 L 30 30 L 10 30 Z" style="fill:#ff0000"/>
            <path id="p2" d="M 28 10 L 48 10 L 48 30 L 28 30 Z" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--layer_mode=new_layer"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    p1 = ext.svg.getElementById("p1")
    p2 = ext.svg.getElementById("p2")
    ext.svg.selection.set(p1, p2)
    ext.effect()

    # Find the Gradient Blends layer
    layers = [g for g in ext.svg if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"]
    assert len(layers) == 2
    top_layer = layers[-1]
    assert top_layer.label == "Gradient Blends"
    assert len(top_layer) == 1
    blend_path = top_layer[0]
    assert "linearGradient_blend" in blend_path.style.get("fill", "")


def test_gradient_blender_endpoints_clamped_on_elongated_seam():
    """Verify gradient endpoints are clamped to width_doc when projection span exceeds 1.25 * width_doc."""
    box1 = box(0, 0, 50, 100)
    box2 = box(48, 0, 98, 100)

    # 45-degree angle: the 100-height band projected onto 45 degrees has span ~ 70+ doc units
    # but blend width is only 4mm (~15 doc units)
    blender = GradientBlender(
        shape1=box1,
        shape2=box2,
        color1="#ff0000",
        color2="#0000ff",
        width_mm=4.0,
        shape_mode="band",
        auto_angle=False,
        manual_angle_deg=45.0,
    )
    result = blender.blend()
    assert result is not None
    dx = result.end_pt[0] - result.start_pt[0]
    dy = result.end_pt[1] - result.start_pt[1]
    dist = math.hypot(dx, dy)
    assert abs(dist - blender.width_doc) < 1e-3


def test_gradient_blend_trim_completely_consumed_shape():
    """Verify that when a shape is completely consumed by the blend band, its display is set to none."""
    # p1 is tiny (x: 19..20, y: 0..20)
    # p2 is large (x: 20..50, y: 0..20)
    # Blend band width is 10mm (~38 units), which completely consumes p1
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:inkstitch="https://inkstitch.org/namespace"
                     width="50mm" height="50mm" viewBox="0 0 50 50">
        <defs id="defs1"/>
        <g id="layer1">
            <path id="p1" d="M 19 0 L 20 0 L 20 20 L 19 20 Z" style="fill:#ff0000"/>
            <path id="p2" d="M 20 0 L 50 0 L 50 20 L 20 20 Z" style="fill:#0000ff"/>
        </g>
    </svg>"""
    ext = GradientBlend()
    ext.parse_arguments(["--blend_width_mm=10.0", "--trim_mode=trim"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    p1 = ext.svg.getElementById("p1")
    p2 = ext.svg.getElementById("p2")
    ext.svg.selection.set(p1, p2)
    ext.effect()

    assert p1.style.get("display") == "none"


def test_gradient_blend_update_node_path_strips_sodipodi():
    """Verify _update_node_path removes sodipodi attributes so Inkscape does not overwrite trimmed path."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"
                     xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd">
        <path id="p1" sodipodi:type="arc" sodipodi:cx="10" sodipodi:cy="10" cx="10" cy="10"
              d="M 0 0 L 20 0 L 20 20 L 0 20 Z" style="fill:#ff0000"/>
    </svg>"""
    ext = GradientBlend()
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()
    p1 = ext.svg.getElementById("p1")

    new_d = "M 5 5 L 15 5 L 15 15 L 5 15 Z"
    res = ext._update_node_path(p1, new_d)
    assert res.get("d") == new_d
    assert not any("sodipodi" in k.lower() for k in res.attrib.keys())
    assert "cx" not in res.attrib
    assert "cy" not in res.attrib


