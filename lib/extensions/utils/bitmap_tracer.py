# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import base64
import os
from io import BytesIO
from typing import List, Optional, Tuple
from urllib.parse import unquote

import numpy as np
from inkex import Transform
from PIL import Image, ImageFilter
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ...svg import PIXELS_PER_MM
from ...threads import ThreadCatalog, ThreadColor


def _detect_corners(pts: np.ndarray, corner_angle_deg: float) -> np.ndarray:
    """Identify which polygon vertices form sharp corners."""
    n = len(pts)
    is_corner = np.zeros(n, dtype=bool)
    corner_rad = np.radians(corner_angle_deg)

    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]

        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            is_corner[i] = True
            continue

        dot = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
        if np.arccos(dot) >= corner_rad:
            is_corner[i] = True

    return is_corner


def _segment_control_points(
    pts: np.ndarray, i: int, is_corner: np.ndarray, smoothness: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate cubic Bezier control points for the segment from pts[i] to pts[i+1]."""
    n = len(pts)
    p_curr = pts[i]
    p_next = pts[(i + 1) % n]
    seg_len = np.linalg.norm(p_next - p_curr)

    if is_corner[i]:
        cp1 = p_curr + (p_next - p_curr) * (smoothness * 0.333)
    else:
        p_prev = pts[(i - 1) % n]
        tangent_curr = (p_next - p_prev) * (smoothness * 0.5)
        t_len = np.linalg.norm(tangent_curr)
        if t_len > seg_len * 0.5 and t_len > 1e-6:
            tangent_curr = tangent_curr * (seg_len * 0.5 / t_len)
        cp1 = p_curr + tangent_curr

    if is_corner[(i + 1) % n]:
        cp2 = p_next - (p_next - p_curr) * (smoothness * 0.333)
    else:
        p_next2 = pts[(i + 2) % n]
        tangent_next = (p_next2 - p_curr) * (smoothness * 0.5)
        t_len = np.linalg.norm(tangent_next)
        if t_len > seg_len * 0.5 and t_len > 1e-6:
            tangent_next = tangent_next * (seg_len * 0.5 / t_len)
        cp2 = p_next - tangent_next

    return cp1, cp2


def coords_to_polygon_path(coords) -> str:
    """
    Convert a sequence of (x, y) coordinates forming a closed polygon ring
    into a clean SVG path string composed of straight line segments.
    """
    pts = np.array(coords, dtype=float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    if len(pts) < 3:
        return ""

    parts = [f"M {pts[0][0]:.3f},{pts[0][1]:.3f}"]
    for p in pts[1:]:
        parts.append(f"L {p[0]:.3f},{p[1]:.3f}")
    parts.append("Z")
    return " ".join(parts)


def coords_to_smooth_bezier_path(coords, corner_angle_deg: float = 75.0, smoothness: float = 0.35) -> str:
    """
    Convert a sequence of (x, y) coordinates forming a closed polygon ring
    into an SVG path string containing smooth cubic Bezier curves and sharp lines.
    """
    pts = np.array(coords, dtype=float)
    if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    n = len(pts)
    if n < 3:
        return ""

    if smoothness <= 0.0:
        parts = [f"M {pts[0][0]:.3f},{pts[0][1]:.3f}"]
        for p in pts[1:]:
            parts.append(f"L {p[0]:.3f},{p[1]:.3f}")
        parts.append("Z")
        return " ".join(parts)

    is_corner = _detect_corners(pts, corner_angle_deg)
    d_parts = [f"M {pts[0][0]:.3f},{pts[0][1]:.3f}"]

    for i in range(n):
        p_next = pts[(i + 1) % n]
        if is_corner[i] and is_corner[(i + 1) % n]:
            d_parts.append(f"L {p_next[0]:.3f},{p_next[1]:.3f}")
        else:
            cp1, cp2 = _segment_control_points(pts, i, is_corner, smoothness)
            d_parts.append(
                f"C {cp1[0]:.3f},{cp1[1]:.3f} {cp2[0]:.3f},{cp2[1]:.3f} {p_next[0]:.3f},{p_next[1]:.3f}"
            )

    d_parts.append("Z")
    return " ".join(d_parts)


class TracedColorResult:
    """Holds vectorization result for a single color."""
    def __init__(self, name: str, hex_color: str, paths: List[str], rgb: Tuple[int, int, int]):
        self.name = name
        self.hex_color = hex_color
        self.paths = paths
        self.rgb = rgb


class BitmapTracer:
    """
    Decodes an SVG <image> node, reduces its colors using quantization or thread palettes,
    extracts vector contours, smooths them with Bezier curves, applies pull-compensation
    overlap, and transforms coordinates into document space.
    """

    def __init__(
        self,
        svg_document,
        image_node,
        num_colors: int = 5,
        palette_name: Optional[str] = None,
        smoothness: float = 0.35,
        corner_angle_deg: float = 75.0,
        tolerance_mm: float = 0.15,
        min_area_mm2: float = 1.0,
        overlap_mm: float = 0.2,
        despeckle: int = 3,
        remove_background: bool = True,
        max_dimension: int = 1024,
        pipeline_mode: str = "clean",
        shape_mode: str = "polygon"
    ):
        self.svg = svg_document
        self.image_node = image_node
        self.num_colors = max(2, min(64, num_colors))
        self.palette_name = palette_name if (palette_name and palette_name.strip().lower() != "none") else None
        self.smoothness = max(0.0, min(1.0, smoothness))
        self.corner_angle_deg = max(10.0, min(170.0, corner_angle_deg))
        self.tolerance_mm = max(0.01, tolerance_mm)
        self.min_area_mm2 = max(0.0, min_area_mm2)
        self.overlap_mm = max(0.0, overlap_mm)
        self.despeckle = despeckle
        self.remove_background = remove_background
        self.max_dimension = max(1, max_dimension)
        self.pipeline_mode = str(pipeline_mode).lower().strip() if pipeline_mode else "clean"
        self.shape_mode = str(shape_mode).lower().strip() if shape_mode else "polygon"

    def get_image_bytes(self) -> Optional[BytesIO]:
        """Extract image binary data from href or xlink:href."""
        xlink = self.image_node.get('xlink:href') or self.image_node.get('href')
        if not xlink:
            return None

        xlink = xlink.strip()
        if xlink.startswith('data:'):
            parts = xlink.split(',', 1)
            if len(parts) == 2:
                return BytesIO(base64.b64decode(parts[1]))
        elif xlink.startswith('file://'):
            file_path = unquote(xlink[7:])
            if os.path.isfile(file_path):
                with open(file_path, 'rb') as f:
                    return BytesIO(f.read())
        elif os.path.isfile(xlink):
            with open(xlink, 'rb') as f:
                return BytesIO(f.read())
        elif hasattr(self.svg, 'filename') and self.svg.filename:
            base_dir = os.path.dirname(self.svg.filename)
            resolved = os.path.join(base_dir, xlink)
            if os.path.isfile(resolved):
                with open(resolved, 'rb') as f:
                    return BytesIO(f.read())
        return None

    def _load_image(self) -> Optional[Image.Image]:
        """Load and return PIL image from raw bytes, capping resolution to MAX_PROCESS_DIMENSION."""
        raw_data = self.get_image_bytes()
        if raw_data is None:
            return None
        try:
            with Image.open(raw_data) as img:
                loaded = img.copy()
        except Exception:
            return None

        w, h = loaded.size
        if self.max_dimension == 0:
            self.max_dimension = 1
        if self.max_dimension > 0 and max(w, h) > self.max_dimension:
            scale = self.max_dimension / max(w, h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            resample = getattr(Image, 'Resampling', Image).LANCZOS
            loaded = loaded.resize((new_w, new_h), resample)
        return loaded

    def _prepare_rgb_and_alpha(self, orig_image: Image.Image) -> Tuple[Image.Image, np.ndarray, bool]:
        """Convert image to RGB and compute alpha mask."""
        has_alpha = False
        alpha_mask = np.ones((orig_image.height, orig_image.width), dtype=bool)

        if orig_image.mode in ('RGBA', 'LA') or (orig_image.mode == 'P' and 'transparency' in orig_image.info):
            has_alpha = True
            rgba_image = orig_image.convert('RGBA')
            alpha_chan = np.array(rgba_image.getchannel('A'))
            alpha_mask = alpha_chan > 127

            rgb_image = Image.new("RGB", orig_image.size, (255, 255, 255))
            rgb_image.paste(rgba_image, mask=rgba_image.getchannel('A'))
        else:
            rgb_image = orig_image.convert('RGB')

        return rgb_image, alpha_mask, has_alpha

    def _filter_image(self, rgb_image: Image.Image) -> Image.Image:
        """Apply median despeckle filter to image."""
        if self.despeckle <= 1:
            return rgb_image
        filter_size = self.despeckle if self.despeckle % 2 != 0 else self.despeckle + 1
        return rgb_image.filter(ImageFilter.MedianFilter(size=filter_size))

    def _get_thread_palette(self):
        """Load optional thread palette."""
        if not self.palette_name:
            return None
        try:
            return ThreadCatalog().get_palette_by_name(self.palette_name)
        except Exception:
            return None

    def _quantize_palette(self, img: Image.Image, thread_palette) -> Tuple[Image.Image, List[int]]:
        """Quantize image using a thread palette."""
        palette_colors: List[int] = []
        for i, thread in enumerate(thread_palette.threads):
            if i >= 256:
                break
            palette_colors.extend(thread.rgb)
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(palette_colors)
        dither = getattr(Image, 'Dither', Image).NONE if self.pipeline_mode == "clean" else getattr(Image, 'Dither', Image).FLOYDSTEINBERG
        quantized = img.quantize(palette=pal_img, dither=dither)
        return quantized, quantized.getpalette() or palette_colors

    def _quantize(self, img: Image.Image, thread_palette) -> Tuple[np.ndarray, List[int]]:
        """Quantize image using thread palette, clean max-coverage, or detailed octree."""
        if thread_palette and len(thread_palette) > 0:
            quantized, palette_data = self._quantize_palette(img, thread_palette)
        elif self.pipeline_mode == "clean":
            quantized = img.quantize(
                colors=self.num_colors,
                method=Image.Quantize.MAXCOVERAGE,
                kmeans=2,
                dither=getattr(Image, 'Dither', Image).NONE
            )
            palette_data = quantized.getpalette() or []
        else:
            quantized = img.quantize(colors=self.num_colors, method=Image.Quantize.FASTOCTREE, kmeans=5)
            palette_data = quantized.getpalette() or []

        if self.pipeline_mode == "clean":
            # Dissolve isolated 1- to 3-pixel speckles into surrounding dominant colors
            quantized = quantized.filter(ImageFilter.ModeFilter(size=5))

        return np.array(quantized), palette_data

    def _detect_background_color_idx(self, q_array: np.ndarray) -> int:
        """Sample border pixels to detect dominant background color."""
        border_pixels = np.concatenate([
            q_array[0, :], q_array[-1, :],
            q_array[:, 0], q_array[:, -1]
        ])
        counts = np.bincount(border_pixels)
        dominant_idx = int(np.argmax(counts))
        if counts[dominant_idx] > 0.4 * len(border_pixels):
            return dominant_idx
        return -1

    def _compute_shapely_transform(self, img_w: int, img_h: int) -> List[float]:
        """Compute the affine transform matrix from image pixel space to SVG document space."""
        x = float(self.image_node.get('x', 0.0) or 0.0)
        y = float(self.image_node.get('y', 0.0) or 0.0)
        width = float(self.image_node.get('width', img_w) or img_w)
        height = float(self.image_node.get('height', img_h) or img_h)

        local_transform = Transform().add_translate(x, y).add_scale(width / img_w, height / img_h)
        to_doc_transform = self.image_node.composed_transform() @ local_transform
        return [
            to_doc_transform.a, to_doc_transform.c,
            to_doc_transform.b, to_doc_transform.d,
            to_doc_transform.e, to_doc_transform.f
        ]

    def _mask_to_polygons(self, color_mask: np.ndarray, shapely_matrix: List[float]):
        """Convert binary mask into unified polygons in document coordinates."""
        img_h, _ = color_mask.shape
        boxes = []
        for row_y in range(img_h):
            row = color_mask[row_y]
            if not np.any(row):
                continue
            diffs = np.diff(np.pad(row.astype(np.int8), (1, 1)))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            for s, e in zip(starts, ends):
                boxes.append(box(s, row_y, e, row_y + 1))

        if not boxes:
            return None

        merged = unary_union(boxes)
        if merged.is_empty:
            return None

        return make_valid(affine_transform(merged, shapely_matrix))

    def _ring_to_path(self, coords) -> str:
        """Convert a ring sequence of (x, y) coordinates into an SVG path string."""
        if self.shape_mode == "polygon" or self.smoothness <= 0.0:
            return coords_to_polygon_path(coords)
        return coords_to_smooth_bezier_path(coords, self.corner_angle_deg, self.smoothness)

    def _polygon_to_subpaths(self, p: Polygon, min_area_doc: float) -> Optional[str]:
        """Convert a single Polygon's exterior and valid interior rings into an SVG path string."""
        ext_path = self._ring_to_path(p.exterior.coords)
        if not ext_path:
            return None

        subpaths = [ext_path]
        for interior in p.interiors:
            if self.pipeline_mode == "clean" and Polygon(interior).area < min_area_doc:
                continue
            int_path = self._ring_to_path(interior.coords)
            if int_path:
                subpaths.append(int_path)

        return " ".join(subpaths)

    def _geom_to_paths(self, geom: Polygon, min_area_doc: float, overlap_doc: float, tolerance_doc: float) -> List[str]:
        """Convert a document-space Polygon into smoothed SVG path strings."""
        if geom.area < min_area_doc:
            return []

        # Simplify FIRST to reduce raw stair-stepping vertices before buffering
        poly = geom
        if tolerance_doc > 0:
            poly = poly.simplify(tolerance_doc, preserve_topology=True)

        if overlap_doc > 0:
            poly = make_valid(poly.buffer(overlap_doc, join_style=1))

        geoms = poly.geoms if hasattr(poly, 'geoms') else [poly]
        path_strings = []

        for p in geoms:
            if isinstance(p, Polygon) and p.area >= min_area_doc:
                subpath_str = self._polygon_to_subpaths(p, min_area_doc)
                if subpath_str:
                    path_strings.append(subpath_str)

        return path_strings

    def _process_color_region(
        self,
        color_idx: int,
        color_mask: np.ndarray,
        shapely_matrix: List[float],
        palette_data: List[int],
        thread_palette,
        tolerance_doc: float,
        min_area_doc: float,
        overlap_doc: float,
        color_number: int
    ) -> Optional[TracedColorResult]:
        """Process a single color mask into a TracedColorResult."""
        geom_doc = self._mask_to_polygons(color_mask, shapely_matrix)
        if geom_doc is None:
            return None

        geoms = geom_doc.geoms if hasattr(geom_doc, 'geoms') else [geom_doc]
        path_strings: List[str] = []
        for g in geoms:
            if isinstance(g, Polygon):
                path_strings.extend(self._geom_to_paths(g, min_area_doc, overlap_doc, tolerance_doc))

        if not path_strings:
            return None

        base_rgb = (
            palette_data[color_idx * 3],
            palette_data[color_idx * 3 + 1],
            palette_data[color_idx * 3 + 2]
        )

        if thread_palette:
            thread = thread_palette.nearest_color(ThreadColor(base_rgb))
            name = f"{thread.manufacturer} {thread.number} - {thread.name}"
            hex_color = thread.to_hex_str()
        else:
            hex_color = f"#{base_rgb[0]:02x}{base_rgb[1]:02x}{base_rgb[2]:02x}"
            name = f"Color {color_number} ({hex_color})"

        return TracedColorResult(name=name, hex_color=hex_color, paths=path_strings, rgb=base_rgb)

    def _should_skip_color(self, color_idx: int, bg_color_idx: int, has_alpha: bool) -> bool:
        """Determine if a color index should be discarded as background."""
        return bool(self.remove_background and not has_alpha and color_idx == bg_color_idx)

    def trace(self) -> List[TracedColorResult]:
        """Execute color reduction and vectorization."""
        orig_image = self._load_image()
        if orig_image is None or orig_image.width == 0 or orig_image.height == 0:
            return []

        shapely_matrix = self._compute_shapely_transform(orig_image.width, orig_image.height)
        rgb_image, alpha_mask, has_alpha = self._prepare_rgb_and_alpha(orig_image)
        filtered_image = self._filter_image(rgb_image)
        thread_palette = self._get_thread_palette()

        q_array, palette_data = self._quantize(filtered_image, thread_palette)
        bg_color_idx = self._detect_background_color_idx(q_array) if (self.remove_background and not has_alpha) else -1

        tolerance_doc = self.tolerance_mm * PIXELS_PER_MM
        min_area_doc = self.min_area_mm2 * (PIXELS_PER_MM ** 2)
        overlap_doc = self.overlap_mm * PIXELS_PER_MM

        results: List[TracedColorResult] = []
        unique_colors = np.unique(q_array)

        for color_idx in unique_colors:
            if self._should_skip_color(int(color_idx), bg_color_idx, has_alpha):
                continue

            color_mask = (q_array == color_idx) & alpha_mask
            if not np.any(color_mask):
                continue

            res = self._process_color_region(
                int(color_idx), color_mask, shapely_matrix, palette_data, thread_palette,
                tolerance_doc, min_area_doc, overlap_doc, len(results) + 1
            )
            if res is not None:
                results.append(res)

        return results
