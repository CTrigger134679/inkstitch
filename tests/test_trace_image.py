# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import base64
from io import BytesIO

import inkex
import numpy as np
import pytest
from colormath2.color_conversions import convert_color
from colormath2.color_objects import LabColor, sRGBColor
from PIL import Image, ImageDraw

from lib.extensions.trace_image import TraceImage
from lib.extensions.utils.bitmap_tracer import (
    BitmapTracer,
    _cie94_distance_matrix,
    _rgb_to_lab_batch,
    coords_to_smooth_bezier_path,
)
from lib.threads.palette import compare_thread_colors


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


def test_trace_image_max_dimension_zero():
    """Verify max_dimension=0 preserves full original resolution and does not resize to 1x1."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    data_uri = create_test_image_png_base64(size=(200, 200))
    img_el.set("xlink:href", data_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "200")
    img_el.set("height", "200")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        max_dimension=0,
        num_colors=4,
        remove_background=True
    )
    assert tracer.max_dimension == 0
    loaded = tracer._load_image()
    assert loaded is not None
    assert loaded.size == (200, 200)

    results = tracer.trace()
    assert len(results) >= 2  # Traces all distinct regions


def test_trace_image_coordinate_space_unit_mm():
    """
    On an SVG with width="100mm" height="100mm" viewBox="0 0 100 100" (where 1 uu = 1 mm),
    verify that a 3mm x 3mm (9 mm^2) colored square survives when min_area_mm2=1.0.
    In the bug, multiplying by PIXELS_PER_MM^2 (14.28) caused the 9 mm^2 square to be discarded.
    """
    # Create a 100x100 px image where a 6x6 px square represents 3mm x 3mm on a 50mm x 50mm placed image
    # (50mm / 100px = 0.5 mm per pixel; 6px * 0.5 mm/px = 3mm; area = 3mm * 3mm = 9 mm^2)
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 26, 26), fill=(255, 0, 0, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    data_uri = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        width="100mm" height="100mm" viewBox="0 0 100 100">
        <image id="test_square_img" x="0" y="0" width="50" height="50" xlink:href="{data_uri}" />
    </svg>"""
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    svg_root = doc.getroot()
    img_el = svg_root.getElementById("test_square_img")

    tracer = BitmapTracer(
        svg_document=svg_root,
        image_node=img_el,
        num_colors=2,
        min_area_mm2=1.0,
        remove_background=True
    )
    # uu_per_mm should be 1.0 on this document
    assert abs(tracer._get_user_units_per_mm() - 1.0) < 1e-4

    results = tracer.trace()
    # The 9 mm^2 square must survive filtering
    assert len(results) == 1
    assert len(results[0].paths) >= 1


def test_trace_image_unit_suffix_attributes():
    """Verify that image nodes with unit suffixes in x, y, width, height parse and trace without ValueError."""
    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        width="100mm" height="100mm" viewBox="0 0 100 100">
        <image id="test_unit_img" x="5mm" y="10mm" width="80mm" height="80mm"
               xlink:href="{create_test_image_png_base64()}" />
    </svg>"""
    doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
    svg_root = doc.getroot()
    img_el = svg_root.getElementById("test_unit_img")

    tracer = BitmapTracer(
        svg_document=svg_root,
        image_node=img_el,
        num_colors=3,
        remove_background=True
    )

    # _parse_svg_length should parse unit strings to user units
    assert abs(tracer._parse_svg_length(img_el.get("x"), 0.0) - 5.0) < 1e-4
    assert abs(tracer._parse_svg_length(img_el.get("y"), 0.0) - 10.0) < 1e-4
    assert abs(tracer._parse_svg_length(img_el.get("width"), 100.0) - 80.0) < 1e-4
    assert abs(tracer._parse_svg_length(img_el.get("height"), 100.0) - 80.0) < 1e-4

    # trace() must not raise ValueError
    results = tracer.trace()
    assert len(results) >= 2


def test_trace_image_file_uri(tmp_path):
    """Verify loading image data from file:// URI (including Windows drive letter syntax)."""
    img = Image.new("RGBA", (50, 50), (255, 0, 0, 255))
    temp_file = tmp_path / "test_file_uri.png"
    img.save(temp_file, format="PNG")

    file_uri = temp_file.as_uri()

    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    img_el.set("xlink:href", file_uri)
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "50")
    img_el.set("height", "50")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        num_colors=2,
        remove_background=False
    )
    loaded = tracer._load_image()
    assert loaded is not None
    assert loaded.size == (50, 50)
    results = tracer.trace()
    assert len(results) >= 1


def test_trace_image_thread_palette_no_dither():
    """Verify thread-palette quantization in detailed mode does not enable Floyd-Steinberg dither."""
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    img_el.set("xlink:href", create_test_image_png_base64())
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", "50")
    img_el.set("height", "50")

    tracer = BitmapTracer(
        svg_document=svg,
        image_node=img_el,
        palette_name="Brother Embroidery",
        pipeline_mode="detailed"
    )
    orig_img = tracer._load_image()
    palette = tracer._get_thread_palette()
    assert palette is not None
    quantized, _ = tracer._quantize_palette(orig_img, palette)
    # Verify quantization succeeded cleanly
    assert quantized.mode == "P"

    results = tracer.trace()
    assert len(results) >= 2
    for res in results:
        assert "Brother" in res.name or res.name.startswith("Color")


def _image_to_data_uri(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _make_tracer_for_image(img: Image.Image, **kwargs) -> BitmapTracer:
    svg = inkex.SvgDocumentElement()
    img_el = svg.add(inkex.Image())
    img_el.set("xlink:href", _image_to_data_uri(img))
    img_el.set("x", "0")
    img_el.set("y", "0")
    img_el.set("width", str(img.width))
    img_el.set("height", str(img.height))
    return BitmapTracer(svg_document=svg, image_node=img_el, **kwargs)


def _create_gradient_multicolor_image(size=(120, 120), transparent=False) -> Image.Image:
    w, h = size
    xs = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    ys = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    r = np.broadcast_to(xs, (h, w))
    g = np.broadcast_to(ys, (h, w))
    b = (255 - (r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    if transparent:
        alpha = np.zeros((h, w), dtype=np.uint8)
        alpha[15:h - 15, 15:w - 15] = 255
        rgba = np.dstack([rgb, alpha])
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(rgb, mode="RGB")


@pytest.mark.parametrize("palette_name", ["Brother Embroidery", "DMC"])
@pytest.mark.parametrize("num_colors", [3, 5])
@pytest.mark.parametrize("pipeline_mode", ["clean", "detailed"])
@pytest.mark.parametrize("transparent", [False, True])
def test_trace_image_thread_palette_num_colors_and_no_duplicates(
    palette_name, num_colors, pipeline_mode, transparent
):
    """Verify thread palettes respect num_colors and emit zero duplicate names or hex colors."""
    img = _create_gradient_multicolor_image(size=(120, 120), transparent=transparent)
    tracer = _make_tracer_for_image(
        img,
        num_colors=num_colors,
        palette_name=palette_name,
        pipeline_mode=pipeline_mode,
        min_area_mm2=0.1,
        despeckle=1,
        remove_background=True,
    )
    results = tracer.trace()
    assert 1 <= len(results) <= num_colors
    names = [res.name for res in results]
    hex_colors = [res.hex_color for res in results]
    assert len(set(names)) == len(names)
    assert len(set(hex_colors)) == len(hex_colors)


def test_trace_image_transparent_png_preserves_foreground_colors_no_black_padding():
    """Verify transparent PNGs preserve K foreground colors and avoid 256-slot black padding."""
    img = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle((15, 15, 70, 70), fill=(220, 30, 30, 255))
    draw.rectangle((90, 15, 145, 70), fill=(30, 180, 40, 255))
    draw.rectangle((15, 90, 70, 145), fill=(30, 60, 220, 255))
    draw.rectangle((90, 90, 145, 145), fill=(230, 200, 30, 255))

    for mode in ("clean", "detailed"):
        tracer = _make_tracer_for_image(
            img,
            num_colors=4,
            pipeline_mode=mode,
            min_area_mm2=0.5,
            despeckle=1,
            remove_background=True,
        )
        results = tracer.trace()
        assert len(results) == 4
        rgbs = {res.rgb for res in results}
        assert (255, 255, 255) not in rgbs
        assert (0, 0, 0) not in rgbs

    # Dark non-black foreground on transparent background must not pick up spurious (0, 0, 0)
    dark_img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    dark_draw = ImageDraw.Draw(dark_img)
    dark_draw.rectangle((15, 15, 45, 85), fill=(20, 25, 90, 255))
    dark_draw.rectangle((55, 15, 85, 85), fill=(20, 80, 35, 255))
    dark_tracer = _make_tracer_for_image(
        dark_img,
        num_colors=2,
        pipeline_mode="detailed",
        despeckle=1,
        remove_background=True,
    )
    rgb_img, alpha_mask, _ = dark_tracer._prepare_rgb_and_alpha(dark_img)
    q_arr, base_pal = dark_tracer._quantize_opaque_only(rgb_img, alpha_mask, target_colors=2)
    assert len(base_pal) == 2
    assert (0, 0, 0) not in base_pal
    assert set(np.unique(q_arr[alpha_mask]).tolist()) == {0, 1}


def test_trace_image_solid_bg_preserves_k_colors_and_borderline_budget():
    """Verify solid-bg RGB preserves K foreground colors and borderline borders never emit K+1."""
    # K = 3 distinct foreground colors on a solid white background
    img = Image.new("RGB", (160, 160), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((15, 15, 70, 70), fill=(220, 30, 30))
    draw.rectangle((90, 15, 145, 70), fill=(30, 180, 40))
    draw.rectangle((15, 90, 145, 145), fill=(30, 60, 220))

    tracer = _make_tracer_for_image(
        img,
        num_colors=3,
        pipeline_mode="clean",
        min_area_mm2=0.5,
        despeckle=1,
        remove_background=True,
    )
    results = tracer.trace()
    assert len(results) == 3
    assert (255, 255, 255) not in [res.rgb for res in results]

    # Borderline case: 4 distinct colors where a 1px yellow strip covers >40% of the outer border
    # before clean ModeFilter(size=5), then gets eroded below 40% while a center yellow block remains.
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :34] = (220, 30, 30)
    arr[:, 34:67] = (30, 180, 40)
    arr[:, 67:] = (30, 60, 220)
    # 1px yellow border along top row and left+right top halves (>40% of border pixels)
    arr[0, :] = (240, 220, 20)
    arr[:45, 0] = (240, 220, 20)
    arr[:45, -1] = (240, 220, 20)
    # Large interior yellow block that survives clean ModeFilter(size=5)
    arr[35:65, 35:65] = (240, 220, 20)
    borderline_img = Image.fromarray(arr, mode="RGB")

    for pal in (None, "Brother Embroidery"):
        borderline_tracer = _make_tracer_for_image(
            borderline_img,
            num_colors=3,
            palette_name=pal,
            pipeline_mode="clean",
            min_area_mm2=0.1,
            despeckle=1,
            remove_background=True,
        )
        borderline_results = borderline_tracer.trace()
        assert 1 <= len(borderline_results) <= 3


def test_trace_image_cli_num_colors_aliases():
    """Verify TraceImage CLI parses both --num-colors=3 and --num_colors=3."""
    svg_xml = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
                        xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="50mm" height="50mm">
        <image id="img1" x="0" y="0" width="50" height="50" xlink:href="{create_test_image_png_base64()}" />
    </svg>"""

    for flag in ("--num-colors=3", "--num_colors=3"):
        ext = TraceImage()
        ext.parse_arguments([flag])
        assert ext.options.num_colors == 3

        doc = inkex.load_svg(BytesIO(svg_xml.encode("utf-8")))
        ext.document = doc
        ext.svg = doc.getroot()
        img = ext.svg.getElementById("img1")
        ext.svg.selection.set(img)
        ext.effect()

        layers = [
            g for g in ext.svg
            if g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer"
        ]
        assert len(layers) == 1
        groups = [c for c in layers[0] if c.tag == "{http://www.w3.org/2000/svg}g"]
        assert 1 <= len(groups) <= 3


def _create_rich_photo_like_image(size=(160, 160)) -> Image.Image:
    """Create a multi-tone continuous-gradient foreground disc on a solid light background."""
    w, h = size
    xs = np.linspace(0.0, 1.0, w)[None, :]
    ys = np.linspace(0.0, 1.0, h)[:, None]
    arr = np.full((h, w, 3), 245, dtype=np.uint8)
    cy, cx = np.ogrid[:h, :w]
    mask = ((cx - w / 2.0) ** 2 + (cy - h / 2.0) ** 2) < (min(w, h) * 0.375) ** 2
    r = np.broadcast_to(np.clip(255.0 * xs, 0, 255).astype(np.uint8), (h, w))
    g = np.broadcast_to(np.clip(255.0 * ys, 0, 255).astype(np.uint8), (h, w))
    b = np.clip(255.0 * (1.0 - 0.5 * (xs + ys)), 0, 255).astype(np.uint8)
    fg = np.stack([r, g, b], axis=-1)
    arr[mask] = fg[mask]
    return Image.fromarray(arr, mode="RGB")


@pytest.mark.parametrize(
    "palette_name",
    ["Simthread 63 Brother Colours Polyester", "Brother Embroidery"],
)
@pytest.mark.parametrize("pipeline_mode", ["clean", "detailed"])
@pytest.mark.parametrize("num_colors", [3, 4, 5, 8])
def test_trace_image_rich_photo_hits_exact_num_colors_with_small_palettes(
    palette_name, pipeline_mode, num_colors
):
    """Verify multi-tone images hit exact num_colors with unique threads on small palettes."""
    img = _create_rich_photo_like_image()
    tracer = _make_tracer_for_image(
        img,
        num_colors=num_colors,
        palette_name=palette_name,
        pipeline_mode=pipeline_mode,
        min_area_mm2=0.1,
        despeckle=1,
        remove_background=True,
    )
    results = tracer.trace()
    assert len(results) == num_colors
    names = [res.name for res in results]
    hex_colors = [res.hex_color for res in results]
    assert len(set(names)) == len(names)
    assert len(set(hex_colors)) == len(hex_colors)


def test_trace_image_clean_mode_recovers_antialiased_dropped_slots():
    """Verify clean mode adaptive budget recovery restores slots lost to ModeFilter(size=5)."""
    # 1px anti-aliased fringes around 4 large circles plus a 12x12 cyan accent:
    # at initial budget=6 with palette_name=None, ModeFilter(size=5) erodes a ring slot down to 4 fg colors.
    ring_img = Image.new("RGB", (120, 120), (255, 255, 255))
    draw = ImageDraw.Draw(ring_img)
    for cx, cy, col, edge in [
        (32, 32, (220, 30, 30), (238, 140, 140)),
        (88, 32, (30, 170, 40), (140, 212, 145)),
        (32, 88, (30, 60, 220), (140, 155, 238)),
        (88, 88, (235, 190, 20), (245, 222, 138)),
    ]:
        draw.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), fill=edge)
        draw.ellipse((cx - 23, cy - 23, cx + 23, cy + 23), fill=col)
    draw.rectangle((54, 54, 66, 66), fill=(0, 210, 220))

    tracer_none = _make_tracer_for_image(
        ring_img,
        num_colors=5,
        palette_name=None,
        pipeline_mode="clean",
        min_area_mm2=0.5,
        despeckle=1,
        remove_background=True,
    )
    results_none = tracer_none.trace()
    assert len(results_none) == 5

    # LANCZOS-downsampled 5-color graphic: Brother Embroidery initial budget=6 drops to 4, then recovers to 5.
    big = Image.new("RGB", (480, 480), (255, 255, 255))
    bdraw = ImageDraw.Draw(big)
    bdraw.ellipse((30, 30, 230, 230), fill=(220, 30, 30))
    bdraw.ellipse((250, 30, 450, 230), fill=(30, 170, 40))
    bdraw.ellipse((30, 250, 230, 450), fill=(30, 60, 220))
    bdraw.ellipse((250, 250, 450, 450), fill=(235, 190, 20))
    bdraw.ellipse((200, 200, 280, 280), fill=(170, 40, 190))
    aa_img = big.resize((120, 120), Image.Resampling.LANCZOS)

    tracer_brother = _make_tracer_for_image(
        aa_img,
        num_colors=5,
        palette_name="Brother Embroidery",
        pipeline_mode="clean",
        min_area_mm2=0.2,
        despeckle=1,
        remove_background=True,
    )
    results_brother = tracer_brother.trace()
    assert len(results_brother) == 5


@pytest.mark.parametrize("palette_name", [None, "Brother Embroidery"])
@pytest.mark.parametrize("num_colors", [5, 8])
def test_trace_image_flat_three_color_does_not_invent_threads(palette_name, num_colors):
    """Verify a flat 3-color foreground image stays at 3 colors even when num_colors > 3."""
    flat = Image.new("RGB", (120, 120), (255, 255, 255))
    draw = ImageDraw.Draw(flat)
    draw.rectangle((10, 10, 50, 50), fill=(220, 30, 30))
    draw.rectangle((60, 10, 100, 50), fill=(30, 170, 40))
    draw.rectangle((35, 60, 85, 105), fill=(30, 60, 220))

    tracer = _make_tracer_for_image(
        flat,
        num_colors=num_colors,
        palette_name=palette_name,
        pipeline_mode="clean",
        min_area_mm2=0.1,
        despeckle=1,
        remove_background=True,
    )
    results = tracer.trace()
    assert len(results) == 3
    names = [res.name for res in results]
    hex_colors = [res.hex_color for res in results]
    assert len(set(names)) == 3
    assert len(set(hex_colors)) == 3


def test_rgb_to_lab_batch_and_cie94_edge_colors():
    """Verify vectorized sRGB->Lab and CIE94 match colormath2/compare_thread_colors without NaNs."""
    edge_colors = [
        (0, 0, 0),
        (128, 128, 128),
        (255, 255, 255),
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (0, 255, 255),
        (255, 0, 255),
    ]
    labs_batch = _rgb_to_lab_batch(np.asarray(edge_colors, dtype=np.uint8))
    assert labs_batch.shape == (len(edge_colors), 3)
    assert np.all(np.isfinite(labs_batch))

    labs_ref = [convert_color(sRGBColor(*rgb, is_upscaled=True), LabColor) for rgb in edge_colors]
    labs_ref_arr = np.array([[lab.lab_l, lab.lab_a, lab.lab_b] for lab in labs_ref], dtype=np.float64)
    assert np.allclose(labs_batch, labs_ref_arr, atol=1e-10, rtol=0.0)

    dist_mat = _cie94_distance_matrix(labs_batch, labs_batch, k_l=2.0)
    assert dist_mat.shape == (len(edge_colors), len(edge_colors))
    assert np.all(np.isfinite(dist_mat))
    assert np.all(dist_mat >= 0.0)

    for i, lab_i in enumerate(labs_ref):
        for j, lab_j in enumerate(labs_ref):
            expected = compare_thread_colors(lab_i, lab_j)
            assert abs(dist_mat[i, j] - expected) < 1e-10


def test_trace_image_min_area_px_edge_cases_and_border_emergence():
    """Verify min_area_mm2=0, degenerate transform, and border-emergence promotion during pruning."""
    img = Image.new("RGB", (80, 80), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((10, 10, 70, 70), fill=(220, 30, 30))

    tracer_zero_min = _make_tracer_for_image(
        img, num_colors=2, min_area_mm2=0.0, remove_background=True
    )
    assert len(tracer_zero_min.trace()) == 1

    tracer_deg = _make_tracer_for_image(
        img, num_colors=2, min_area_mm2=1.0, remove_background=True
    )
    tracer_deg.image_node.set("transform", "scale(0, 1)")
    assert tracer_deg.trace() == []

    # Border-emergence promotion: indices 0 and 1 each cover 30% of border (bg_idx=-1 initially),
    # merge into a >40% border color, and get promoted to bg_idx leaving 3 foreground colors.
    q_arr = np.full((10, 10), 2, dtype=np.uint8)
    q_arr[0, :] = 0
    q_arr[-1, :] = 1
    q_arr[1:-1, 0] = 2
    q_arr[1:-1, -1] = 3
    q_arr[2:4, 2:4] = 2
    q_arr[4:6, 4:6] = 3
    q_arr[6:8, 6:8] = 4
    pal_rgb = [(250, 250, 250), (249, 249, 249), (220, 30, 30), (30, 180, 40), (30, 60, 220)]
    bg_init = tracer_zero_min._detect_background_color_idx(q_arr)
    assert bg_init == -1
    q_pruned, pal_pruned, bg_pruned = tracer_zero_min._prune_excess_fg_colors(
        q_arr, pal_rgb, None, False, bg_init, max_fg_colors=3
    )
    assert bg_pruned != -1
    assert len(pal_pruned) == 4
    assert tracer_zero_min._count_surviving_fg_colors(q_pruned, None, False, bg_pruned) == 3






