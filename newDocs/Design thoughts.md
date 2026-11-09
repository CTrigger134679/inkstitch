# Adjustments wanted in inkstitch

1. option to reduce colors of an image
    - allow ability to select edges created here to become gradients
    - Be able to adjust the region that is actually part of the gradient
      - blend width doesn't appear to do anything
      - we will need to add a new method of craeting a gradient (so we can have it follow a curve)
         - And then after that we can add to the gradient block method to correctly create the stich pattern
2. convert image into sitches, either via fill or outlining (looping?)
    - the fill and outlining should be configurable for each section
    - Maybe Orientation and flow of stitches should by default follow the direction of the shape?
    - ensure layers are created (each color block gets it's own layer)
3. Want to be able to specify a hoop size and have the full image broken down so it can be done in parts no larger than that size

---

## Feature: Image Color Reduction & Vectorization (Trace Image)

### Goal

Allow the user to select an imported or embedded raster image in Inkscape, reduce/quantize its color scheme to a clean palette (or thread catalog), vectorize each distinct color into smooth organic shapes (with sharp corners where appropriate), and place the resulting vector elements organized on a separate layer.

### Workflow & Architecture

1. **Selection & Input**:
   - Target selected `<image>` element(s) in the Inkscape document.
   - Extract raw raster bytes (handling base64 data URIs and linked file paths) and map SVG coordinate/transform matrices.
2. **Color Reduction & Pre-filtering**:
   - Apply median filtering to clean up anti-aliasing fuzz and single-pixel raster noise before quantization.
   - Quantize image to $N$ colors (default 5, configurable 2–32) using Pillow, with optional background removal.
   - Optional mapping of colors to Ink/Stitch thread palettes (`ThreadPalette`) using textile CIE Delta-E ($K_L=2$).
3. **Vectorization & Organic Curve Fitting**:
   - Extract boundary contours for each color region, including exterior boundaries and interior holes.
   - Simplify contours using Douglas-Peucker to filter pixel grid stepping while detecting significant corner vertices.
   - Fit smooth cubic Bezier curves through edge points while retaining sharp corners at vertices exceeding the corner angle threshold.
   - Filter out small speckles below a minimum area threshold (in mm²) to avoid embroidery needle jams and jump stitches.
   - Apply pull compensation / overlap buffer (`shapely.buffer(overlap_mm)`) to eliminate gaps between adjacent color fills during stitching.
4. **Layer & SVG Structure**:
   - Create a dedicated new layer (`inkscape:groupmode="layer"`, named `Traced: <Image Name>`).
   - Group paths by color with `inkscape:label` displaying the hex/thread name.
   - Generate standard SVG `<path>` elements with fill color and `fill-rule="evenodd"`.
   - Provide an option to hide the original image.
5. **UI & Extension Registration**:
   - Standard Inkscape `.inx` dialog via `templates/trace_image.xml` in `Extensions > Ink/Stitch > Tools: Fill > Trace Image...`.
   - Core extension class `TraceImage` in `lib/extensions/trace_image.py`, exposed through `lib/extensions/__init__.py`.

### Finalized Implementation Details

- **Modules Created / Updated**:
  - Vectorization & Quantization Engine: [`lib/extensions/utils/bitmap_tracer.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/utils/bitmap_tracer.py)
  - Extension Class: [`lib/extensions/trace_image.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/trace_image.py)
  - INX Template: [`templates/trace_image.xml`](file:///C:/dev/code/projects/inkstitch_img/templates/trace_image.xml) & Generated [`inx/inkstitch_trace_image.inx`](file:///C:/dev/code/projects/inkstitch_img/inx/inkstitch_trace_image.inx)
  - Extension Registry: [`lib/extensions/__init__.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/__init__.py)
  - Test Suite: [`tests/test_trace_image.py`](file:///C:/dev/code/projects/inkstitch_img/tests/test_trace_image.py)
- **Key Parameters Implemented in GUI**:
  - `pipeline-mode`: Toggles between two vectorization engines:
    - **Clean / Posterized (Speckle-Free)**: Uses `MAXCOVERAGE` with $k$-means centroid refinement (`kmeans=2`) and dithering disabled. Unlike frequency-based algorithms that over-sample dominant backgrounds, Maximum Coverage spans the full color volume, guaranteeing that small distinct color regions (such as a blue shirt against a large brown background) are captured even at low color counts (e.g. 5 colors). Post-processes indexed pixels with a `ModeFilter` to dissolve isolated speckles into surrounding dominant color regions, and suppresses micro-puncture interior holes smaller than `min_area_doc`. Ideal for clean machine embroidery fill blocks and low color counts (2–10 colors).
    - **Detailed / Raw (Original)**: Uses `FASTOCTREE` quantization with dithering preserved and retains all interior holes regardless of area. Preserves fine micro-variations and texture stippling.
  - `shape-mode`: Toggles the vector contour representation style:
    - **Polygonal Shapes (Flush & Tiled)** *(Default)*: Outputs clean geometric shapes constructed from straight line segments (`L`). Adjacent shapes tile flush along shared boundaries, and with round-buffered pull compensation, adjacent fills overlap uniformly with zero empty pockets or gaps. Completely eliminates Bezier tangent oscillations and strange angle distortions.
    - **Smooth Curves (Organic Beziers)**: Fits Catmull-Rom cubic Bezier splines (`C`) through vertices, preserving sharp corners where turning angles exceed `corner-angle`.
  - `num-colors`: Target color count (2–32).
  - `palette`: Dropdown of all available thread catalogs (Madeira, Sulky, Brother, DMC, etc.) or None.
  - `max-dimension`: Maximum pixel dimension (default 1024 px, 0 for unscaled) to balance processing speed with detail.
  - `smoothness`: Organic curve tension (0.0 = sharp polygon, 0.35 = balanced, 1.0 = highly curved, active when shape-mode is curve).
  - `corner-angle`: Angle threshold in degrees (15°–165°) above which vertices remain sharp straight lines.
  - `overlap`: Pull-compensation buffer expansion (mm) between adjacent colors (uses round join style to prevent sharp triangular mitre spikes).
  - `min-area`: Minimum area threshold (mm²) to eliminate tiny thread-jamming speckles.
  - `despeckle`: Median filter kernel size to clean up anti-aliased fuzz.
  - `remove-background`: Automatically eliminates transparent alpha or dominant border background.
  - `layer-name`: Configurable layer name prefix for output shapes.
  - `hide-original`: Checkbox to toggle original image visibility off after tracing.

---

## Feature: Gradient Blend Between Shapes (Seam Transition Gradient)

### Goal

Allow the user to select two adjacent or near vector shapes (e.g. shapes produced by `Trace Image` or drawn manually in Inkscape) and automatically construct a transitional blend shape along their shared seam with an adjustable linear gradient between their colors. The resulting path seamlessly integrates into Ink/Stitch's native `Linear Gradient Fill` engine to generate interlocking, fading thread density for machine embroidery.

### Workflow & Architecture

1. **Selection & Validation**:
   - Requires selecting exactly two shapes in the active SVG document.
   - Extracts geometry (via `node_to_elements(node)[0].shape` in document coordinate space) and colors (via `el.color` or node fill attribute).
2. **Seam Detection & Contoured Band Generation**:
   - **Overlapping Shapes**: Boolean intersection $\text{seam} = P_1 \cap P_2$.
   - **Near Shapes (with gap)**: Buffers both shapes by an adaptive search radius $R = \max(W / 2, 3\,\text{mm})$ and computes their intersection $\text{seam} = \text{buffer}(P_1, R) \cap \text{buffer}(P_2, R)$ to identify the medial boundary zone between the two shapes.
   - **Direction Vector**: Calculates the unit normal vector $\hat{u}$ directed from Shape 1 toward Shape 2.
   - **Contoured Transition Band**: Expands the seam by half-width $\pm W/2$ (plus offset bias) and clips to the shapes:
     $$B = \text{buffer}(\text{seam}, W/2 + \text{offset}) \cap (P_1 \cup P_2)$$
     This guarantees the blend zone follows the exact organic curves and contours of the boundary rather than forming a generic unconstrained rectangle.
   - **Unified Shape Option**: Optionally unites the entire geometries into a single combined shape ($P_1 \cup P_2$) with a continuous gradient spanning from end to end.
3. **Coordinate Transformation & Native Canvas Alignment**:
   - Because `node_to_elements()` shapes are in global stitch units (with `viewBox` and ancestor transforms baked in), inserting raw coordinates back into an SVG document with a metric `viewBox` (e.g. `210mm x 297mm` with `viewBox="0 0 210 297"`) caused coordinates to be scaled by 3.78× and pushed off the page.
   - We now invert the target layer's composed transform: $T_{\text{inv}} = - \text{get\_node\_transform}(target\_layer)$ and transform the path $d$ and the `<linearGradient>` endpoints $(x_1, y_1)$ and $(x_2, y_2)$ into the exact coordinate system of the target layer.
   - This ensures the blend band renders precisely over the seam at 1:1 scale, with Live Preview updating immediately on canvas, and on-canvas Gradient Tool (`G`) handles appearing exactly over the boundary.
4. **Ink/Stitch Fill Engine Compatibility**:
   - Attaches `inkstitch:fill_method="linear_gradient_fill"` to the created `<path>`.
   - Ink/Stitch's stitch planner natively parses the SVG linear gradient stops and coordinates, generating:
     1. Solid underlay stitch group to stabilize fabric.
     2. Fading fill stitch group for thread color 1 with progressively widening stitch spacing.
     3. Interleaving fill stitch group for thread color 2 with inverse fading density.
5. **Layer Placement & Stacking Order**:
   - `layer_mode` option in dialog:
     - `top_of_layer` *(Default)*: Finds the highest layer containing either selected shape and appends the blend path to the very end of that layer. In SVG rendering order, this guarantees the blend shape renders on top of both parent shapes and sibling objects.
     - `new_layer`: Creates (or moves to top) a dedicated top-level layer named `Gradient Blends` (`inkscape:groupmode="layer"`) at the top of the SVG document, ensuring global visibility.
6. **Original Shape Preservation & Trimming**:
   - `keep` *(Default)*: Retains original shapes underneath the blend band as solid embroidery underlay. This is essential in textile embroidery to prevent fabric show-through and puckering along the seam.
   - `trim`: Carves the gradient band out of the original shapes using boolean difference, with a built-in 0.2mm round-join pull compensation overlap to prevent needle gap slivers. Non-path shapes (such as `<rect>` or `<circle>`) are safely converted to `<path>` elements retaining their style and ID.
   - `hide`: Sets `style="display:none"` on the two original shapes.
7. **UI & Extension Registration**:
   - Located in Inkscape under `Extensions > Ink/Stitch > Tools: Fill > Gradient Blend...`.
   - Standard Inkscape INX dialog supporting Live Preview.

### Implemented Files & Tests

- **Geometric Engine**: [`lib/extensions/utils/gradient_blender.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/utils/gradient_blender.py)
- **Extension Class**: [`lib/extensions/gradient_blend.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/gradient_blend.py)
- **GUI Template & INX**: [`templates/gradient_blend.xml`](file:///C:/dev/code/projects/inkstitch_img/templates/gradient_blend.xml) & [`inx/inkstitch_gradient_blend.inx`](file:///C:/dev/code/projects/inkstitch_img/inx/inkstitch_gradient_blend.inx)
- **Extension Registry**: [`lib/extensions/__init__.py`](file:///C:/dev/code/projects/inkstitch_img/lib/extensions/__init__.py)
- **Test Suite**: [`tests/test_gradient_blend.py`](file:///C:/dev/code/projects/inkstitch_img/tests/test_gradient_blend.py) (12 passed unit tests)
