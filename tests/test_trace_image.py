# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import base64
from io import BytesIO

import inkex
from PIL import Image, ImageDraw

from lib.extensions.trace_image import TraceImage
from lib.extensions.utils.bitmap_tracer import BitmapTracer, coords_to_smooth_bezier_path


def create_test_image_png_base64(size=(100, 100), transparent=True) -> str:
    """Create a test image with distinct colored geometric shapes."""
    mode = "RGBA" if transparent else "RGB"
    bg = (0, 0, 0, 0) if transparent else (255, 255, 255)
    img = Image.new(mode, size, bg)
    draw = ImageDraw.Draw(img)

    # Red circle
    draw.ellipse((10, 10, 90, 90), fill=(220, 30, 30, 255) if transparent else (220, 30, 30))
    # Blue square inside
    draw.rectangle((35, 35, 65, 65), fill=(30, 50, 220, 255) if transparent else (30, 50, 220))

    buf = BytesIO()
    img.save(buf, format="PNG")
    b64_data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_data}"


def create_donut_image_png_base64(size=(100, 100)) -> str:
    """Create a test image with a donut shape (exterior and transparent hole)."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    # Outer circle
    draw.ellipse((10, 10, 90, 90), fill=(50, 180, 50, 255))
    # Inner hole
    draw.ellipse((35, 35, 65, 65), fill=(0, 0, 0, 0))

    buf = BytesIO()
    img.save(buf, format="PNG")
    b64_data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_data}"


def test_coords_to_smooth_bezier_path():
    # Square (all sharp 90-degree corners)
    square_coords = [(0, 0), (50, 0), (50, 50), (0, 50), (0, 0)]
    path_str = coords_to_smooth_bezier_path(square_coords, corner_angle_deg=75.0, smoothness=0.35)
    assert path_str.startswith("M")
    assert "L" in path_str
    assert path_str.endswith("Z")

    # Circle-like polygon (gentle angles < 75 degrees)
    circle_coords = [
        (50 + 40 * __import__("math").cos(a), 50 + 40 * __import__("math").sin(a))
        for a in [i * 2 * 3.14159 / 16 for i in range(16)]
    ]
    circle_coords.append(circle_coords[0])
    circle_path_str = coords_to_smooth_bezier_path(circle_coords, corner_angle_deg=75.0, smoothness=0.35)
    assert "C" in circle_path_str
    parsed = inkex.Path(circle_path_str)
    assert len(parsed) > 0


def test_bitmap_tracer_direct():
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_test_image_png_base64()
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "10")
    img_el.set("y", "20")
    img_el.set("width", "50")
    img_el.set("height", "50")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=4,
        smoothness=0.35,
        corner_angle_deg=75.0,
        tolerance_mm=0.1,
        min_area_mm2=0.5,
        overlap_mm=0.2,
        despeckle=1,
        remove_background=True
    )

    results = tracer.trace()
    assert len(results) >= 2  # Red circle and blue square

    for res in results:
        assert res.hex_color.startswith("#")
        assert len(res.paths) > 0
        for p in res.paths:
            parsed = inkex.Path(p)
            assert len(parsed) > 0


def test_trace_image_donut_holes():
    """Verify that shapes with interior holes produce multi-subpath paths."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_donut_image_png_base64()
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "100")
    img_el.set("height", "100")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=2,
        smoothness=0.35,
        tolerance_mm=0.1,
        min_area_mm2=0.5,
        overlap_mm=0.0,
        remove_background=True
    )

    results = tracer.trace()
    assert len(results) == 1
    # Check that the path contains at least two M commands (exterior and interior ring)
    d = results[0].paths[0]
    assert d.count("M") >= 2
    assert d.count("Z") >= 2


def test_trace_image_solid_background_removal():
    """Verify that solid background without alpha channel is detected and removed."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    # Solid white background
    data_uri = create_test_image_png_base64(transparent=False)
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "100")
    img_el.set("height", "100")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=3,
        remove_background=True
    )

    results = tracer.trace()
    # White background should have been removed, leaving red and blue shapes
    assert len(results) >= 2
    # Ensure white (255, 255, 255) is not one of the traced shapes
    for res in results:
        assert res.rgb != (255, 255, 255)


def test_trace_image_extension_effect():
    # Build an SVG document with an image
    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="100mm" height="100mm">
        <image id="test_img_1" x="5" y="10" width="80" height="80"
               xlink:href="{create_test_image_png_base64()}" />
    </svg>"""

    ext = TraceImage()
    ext.parse_arguments([
        "--num-colors=3",
        "--smoothness=0.3",
        "--corner-angle=80",
        "--tolerance=0.1",
        "--overlap=0.15",
        "--min-area=0.2",
        "--layer-name=Traced Vectors",
        "--hide-original=true"
    ])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()

    # Select the image
    img = ext.svg.getElementById("test_img_1")
    ext.svg.selection.set(img)

    # Run extension
    ext.effect()

    # Verify a new layer was created
    layers = [
        g for g in ext.svg
        if g.tag == "{http://www.w3.org/2000/svg}g" and g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"
    ]
    assert len(layers) >= 1

    traced_layer = layers[-1]
    assert "Traced Vectors" in traced_layer.label

    # Verify groups inside the layer
    groups = [c for c in traced_layer if c.tag == "{http://www.w3.org/2000/svg}g"]
    assert len(groups) >= 2

    # Verify path elements
    total_paths = 0
    for grp in groups:
        paths = [p for p in grp if p.tag == "{http://www.w3.org/2000/svg}path"]
        assert len(paths) >= 1
        total_paths += len(paths)
        for p in paths:
            assert p.get("d") is not None
            assert "fill-rule:evenodd" in p.get("style", "").replace(" ", "").lower()
            assert "fill:" in p.get("style", "").lower()

    assert total_paths >= 2

    # Verify original image was hidden
    assert "display:none" in img.get("style", "").replace(" ", "").lower()


def test_trace_image_thread_palette_mapping():
    # Test mapping with a thread palette
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_test_image_png_base64()
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "60")
    img_el.set("height", "60")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        palette_name="Brother Embroidery",
        num_colors=4,
        smoothness=0.35,
        remove_background=True
    )

    results = tracer.trace()
    assert len(results) >= 2
    # Verify palette name appears in result
    for res in results:
        assert "Brother" in res.name or res.name.startswith("Color")


def test_trace_image_no_selection_warning():
    """Verify warning when no image is selected."""
    svg_xml = """<svg xmlns="http://www.w3.org/2000/svg"><rect id="r1" width="10" height="10"/></svg>"""
    ext = TraceImage()
    ext.parse_arguments([])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()
    # Select rect instead of image
    rect = ext.svg.getElementById("r1")
    ext.svg.selection.set(rect)

    # Should exit gracefully without adding any layers
    ext.effect()
    layers = [g for g in ext.svg if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"]
    assert len(layers) == 0


def test_trace_image_pipeline_modes():
    """Verify both clean and detailed pipeline modes execute and produce valid results."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_test_image_png_base64()
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "50")
    img_el.set("height", "50")

    # Clean mode (default)
    tracer_clean = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=3,
        pipeline_mode="clean"
    )
    results_clean = tracer_clean.trace()
    assert len(results_clean) >= 2

    # Detailed mode (original raw octree)
    tracer_detailed = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=3,
        pipeline_mode="detailed"
    )
    results_detailed = tracer_detailed.trace()
    assert len(results_detailed) >= 2


def test_trace_image_extension_with_pipeline_mode_arg():
    """Verify extension CLI argument parsing for --pipeline-mode."""
    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="50mm" height="50mm">
        <image id="img1" x="0" y="0" width="50" height="50" xlink:href="{create_test_image_png_base64()}" />
    </svg>"""

    ext = TraceImage()
    ext.parse_arguments(["--pipeline-mode=detailed", "--num-colors=3"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()
    img = ext.svg.getElementById("img1")
    ext.svg.selection.set(img)

    ext.effect()
    layers = [g for g in ext.svg if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"]
    assert len(layers) == 1


def test_trace_image_color_choice_small_region():
    """Verify that clean mode preserves small distinct color regions (e.g. blue on brown)."""
    img = Image.new("RGB", (100, 100), (140, 95, 60))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 90, 50), fill=(170, 120, 80))
    draw.rectangle((40, 80, 60, 95), fill=(25, 75, 210))
    buf = BytesIO()
    img.save(buf, format="PNG")
    data_uri = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "100")
    img_el.set("height", "100")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=4,
        pipeline_mode="clean",
        remove_background=False
    )
    results = tracer.trace()
    has_blue = any(res.rgb[2] > 180 and res.rgb[0] < 50 for res in results)
    assert has_blue, f"Blue color was not detected in results: {[r.rgb for r in results]}"


def test_trace_image_shape_modes():
    """Verify polygon and curve shape modes produce expected path commands."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_test_image_png_base64()
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "50")
    img_el.set("height", "50")

    # Default: polygon mode
    tracer_poly = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=3,
        shape_mode="polygon"
    )
    results_poly = tracer_poly.trace()
    assert len(results_poly) >= 2
    for res in results_poly:
        for p in res.paths:
            assert "L" in p
            assert "C" not in p

    # Curve mode
    tracer_curve = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=3,
        smoothness=0.5,
        shape_mode="curve"
    )
    results_curve = tracer_curve.trace()
    assert len(results_curve) >= 2
    # The circle shape in test image will have C commands when curved
    has_c = any("C" in p for res in results_curve for p in res.paths)
    assert has_c


def test_trace_image_extension_with_shape_mode_arg():
    """Verify extension CLI argument parsing for --shape-mode."""
    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="50mm" height="50mm">
        <image id="img1" x="0" y="0" width="50" height="50" xlink:href="{create_test_image_png_base64()}" />
    </svg>"""

    ext = TraceImage()
    ext.parse_arguments(["--shape-mode=polygon", "--num-colors=3"])
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    ext.document = doc
    ext.svg = doc.getroot()
    img = ext.svg.getElementById("img1")
    ext.svg.selection.set(img)

    ext.effect()
    layers = [g for g in ext.svg if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"]
    assert len(layers) == 1



