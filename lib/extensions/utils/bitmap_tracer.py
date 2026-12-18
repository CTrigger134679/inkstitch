# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import base64
import os
import re
from io import BytesIO
from typing import List, Optional, Tuple
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import numpy as np
from inkex import Transform
from PIL import Image, ImageFilter
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from ...svg import PIXELS_PER_MM
from ...threads import ThreadCatalog, ThreadColor


_SRGB_TO_XYZ_D65 = np.array([
    [0.412424, 0.357579, 0.180464],
    [0.212656, 0.715158, 0.0721856],
    [0.0193324, 0.119193, 0.950444],
], dtype=np.float64)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_CIE_E = 0.008856451679035631


def _rgb_to_lab_batch(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert an (N, 3) uint8 sRGB array to (N, 3) CIE Lab (D65)."""
    rgb = np.asarray(rgb_uint8, dtype=np.float64)
    if rgb.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    rgb = rgb.reshape(-1, 3) / 255.0
    linear = np.where(rgb <= 0.04045, rgb / 12.92, np.power((rgb + 0.055) / 1.055, 2.4))
    xyz_norm = (linear @ _SRGB_TO_XYZ_D65.T) / _D65_WHITE
    f = np.where(xyz_norm > _CIE_E, np.cbrt(xyz_norm), (7.787 * xyz_norm) + (16.0 / 116.0))
    lab_l = 116.0 * f[:, 1] - 16.0
    lab_a = 500.0 * (f[:, 0] - f[:, 1])
    lab_b = 200.0 * (f[:, 1] - f[:, 2])
    return np.column_stack([lab_l, lab_a, lab_b])


def _cie94_distance_matrix(lab1: np.ndarray, lab2: np.ndarray, k_l: float = 2.0) -> np.ndarray:
    """Compute pairwise CIE94 Delta-E distance matrix between (N, 3) and (M, 3) Lab colors."""
    if len(lab1) == 0 or len(lab2) == 0:
        return np.empty((len(lab1), len(lab2)), dtype=np.float64)
    c1 = np.sqrt(lab1[:, 1] ** 2 + lab1[:, 2] ** 2)[:, None]
    c2 = np.sqrt(lab2[:, 1] ** 2 + lab2[:, 2] ** 2)[None, :]
    d_l = lab1[:, 0:1] - lab2[:, 0][None, :]
    d_a = lab1[:, 1:2] - lab2[:, 1][None, :]
    d_b = lab1[:, 2:3] - lab2[:, 2][None, :]
    d_c = c1 - c2
    d_h_sq = np.maximum(0.0, d_a ** 2 + d_b ** 2 - d_c ** 2)
    s_c = 1.0 + 0.045 * c1
    s_h = 1.0 + 0.015 * c1
    return np.sqrt((d_l / k_l) ** 2 + (d_c / s_c) ** 2 + d_h_sq / (s_h ** 2))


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
        self.max_dimension = max(0, int(max_dimension))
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
            candidates = []
            try:
                p = url2pathname(urlparse(xlink).path)
                if p:
                    candidates.append(p)
            except Exception:
                pass
            raw_path = unquote(xlink[7:])
            candidates.append(raw_path)
            if raw_path.startswith('/') and len(raw_path) > 2 and raw_path[2] == ':':
                candidates.append(raw_path[1:])

            for file_path in candidates:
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

    def _run_pil_quantize(self, img: Image.Image, target_colors: int) -> Image.Image:
        """Quantize an RGB image without dithering using the configured pipeline mode."""
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        dither = getattr(Image, 'Dither', Image).NONE
        if self.pipeline_mode == "clean":
            return img.quantize(
                colors=target_colors,
                method=Image.Quantize.MAXCOVERAGE,
                kmeans=2,
                dither=dither
            )
        return img.quantize(
            colors=target_colors,
            method=Image.Quantize.FASTOCTREE,
            kmeans=5,
            dither=dither
        )

    def _compact_quantized(self, quantized: Image.Image) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Compact a PIL P-mode image's palette to only its actually used colors."""
        arr = np.array(quantized, dtype=np.uint8)
        raw_palette = quantized.getpalette() or []
        used_indices = np.unique(arr)
        lut = np.zeros(256, dtype=np.uint8)
        palette_rgb: List[Tuple[int, int, int]] = []
        for new_idx, old_idx in enumerate(used_indices):
            old_i = int(old_idx)
            lut[old_i] = new_idx
            if old_i * 3 + 2 < len(raw_palette):
                palette_rgb.append((
                    int(raw_palette[old_i * 3]),
                    int(raw_palette[old_i * 3 + 1]),
                    int(raw_palette[old_i * 3 + 2]),
                ))
            else:
                palette_rgb.append((0, 0, 0))
        return lut[arr], palette_rgb

    def _quantize_opaque_only(
        self, img: Image.Image, alpha_mask: np.ndarray, target_colors: int
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Quantize only opaque pixels so transparent backgrounds never consume color slots."""
        rgb_img = img.convert("RGB")
        rgb_arr = np.asarray(rgb_img)
        opaque_px = rgb_arr[alpha_mask]

        n_opaque = len(opaque_px)
        max_samples = 200000
        if n_opaque > max_samples:
            sample_idx = np.linspace(0, n_opaque - 1, max_samples, dtype=int)
            sampled = opaque_px[sample_idx]
        else:
            sampled = opaque_px

        n_samples = len(sampled)
        w_s = max(1, int(np.ceil(np.sqrt(n_samples))))
        h_s = max(1, int(np.ceil(n_samples / w_s)))
        total_s = h_s * w_s
        if total_s > n_samples:
            sampled_2d = sampled[np.arange(total_s) % n_samples].reshape(h_s, w_s, 3)
        else:
            sampled_2d = sampled.reshape(h_s, w_s, 3)

        opaque_img = Image.fromarray(sampled_2d, mode="RGB")
        q_opaque = self._run_pil_quantize(opaque_img, target_colors)
        _, base_palette_rgb = self._compact_quantized(q_opaque)

        flat_pal: List[int] = []
        for r, g, b in base_palette_rgb:
            flat_pal.extend([r, g, b])
        first_rgb = base_palette_rgb[0]
        # Pad unused slots up to 256 with a valid palette color instead of (0, 0, 0) black.
        padded_pal = flat_pal + list(first_rgb) * (256 - len(base_palette_rgb))
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(padded_pal)

        dither = getattr(Image, 'Dither', Image).NONE
        quantized = rgb_img.quantize(palette=pal_img, dither=dither)
        q_arr = np.array(quantized, dtype=np.uint8)
        q_arr[q_arr >= len(base_palette_rgb)] = 0
        return q_arr, base_palette_rgb

    def _map_to_thread_palette(
        self,
        q_arr: np.ndarray,
        base_palette_rgb: List[Tuple[int, int, int]],
        thread_palette,
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        target_colors: Optional[int] = None
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Select up to target_colors distinct threads in Lab CIE94 space and map clusters."""
        if has_alpha and alpha_mask is not None:
            if not np.any(alpha_mask):
                return np.zeros_like(q_arr, dtype=np.uint8), [(0, 0, 0)]
            relevant = q_arr[alpha_mask]
        else:
            relevant = q_arr.ravel()

        used_indices, raw_counts = np.unique(relevant, return_counts=True)
        valid_mask = used_indices < len(base_palette_rgb)
        used_indices = used_indices[valid_mask]
        raw_counts = raw_counts[valid_mask]

        if len(used_indices) == 0:
            return np.zeros_like(q_arr, dtype=np.uint8), [base_palette_rgb[0] if base_palette_rgb else (0, 0, 0)]

        old_to_cluster = np.zeros(max(256, len(base_palette_rgb)), dtype=np.uint8)
        cluster_rgbs: List[Tuple[int, int, int]] = []
        for cluster_i, old_idx in enumerate(used_indices):
            old_to_cluster[int(old_idx)] = cluster_i
            cluster_rgbs.append(base_palette_rgb[int(old_idx)])
        cluster_weights = raw_counts.astype(np.float64)

        unique_thread_rgbs: List[Tuple[int, int, int]] = []
        seen_rgb = set()
        for thread in thread_palette:
            t_rgb = (int(thread.rgb[0]), int(thread.rgb[1]), int(thread.rgb[2]))
            if t_rgb not in seen_rgb:
                seen_rgb.add(t_rgb)
                unique_thread_rgbs.append(t_rgb)

        if not unique_thread_rgbs:
            q_out = old_to_cluster[q_arr]
            if has_alpha and alpha_mask is not None:
                q_out[~alpha_mask] = 0
            return q_out, cluster_rgbs

        k_target = self.num_colors if target_colors is None else max(1, int(target_colors))
        max_threads = min(k_target, len(cluster_rgbs), len(unique_thread_rgbs))

        cluster_lab = _rgb_to_lab_batch(np.asarray(cluster_rgbs, dtype=np.uint8))
        thread_lab = _rgb_to_lab_batch(np.asarray(unique_thread_rgbs, dtype=np.uint8))
        dist_mat = _cie94_distance_matrix(cluster_lab, thread_lab, k_l=2.0)

        # Weighted Greedy Forward Selection
        first_t = int(np.argmin(cluster_weights @ dist_mat))
        chosen: List[int] = [first_t]
        used_thread_mask = np.zeros(len(unique_thread_rgbs), dtype=bool)
        used_thread_mask[first_t] = True
        best_d = dist_mat[:, first_t].copy()

        for _ in range(1, max_threads):
            gains = cluster_weights @ np.maximum(0.0, best_d[:, None] - dist_mat)
            gains[used_thread_mask] = -1.0
            next_t = int(np.argmax(gains))
            if float(gains[next_t]) <= 1e-6:
                break
            chosen.append(next_t)
            used_thread_mask[next_t] = True
            best_d = np.minimum(best_d, dist_mat[:, next_t])

        # Up to 2 passes of non-collapsing medoid refinement
        n_clusters = len(cluster_weights)
        cluster_rows = np.arange(n_clusters)
        if 1 < len(chosen) < len(unique_thread_rgbs):
            for _ in range(2):
                improved = False
                for slot_idx in range(len(chosen)):
                    chosen_arr = np.array(chosen, dtype=int)
                    assign = np.argmin(dist_mat[:, chosen_arr], axis=1)
                    slot_mask = assign == slot_idx
                    if not np.any(slot_mask):
                        continue

                    current_err = float(np.sum(cluster_weights * dist_mat[cluster_rows, chosen_arr[assign]]))
                    slot_errors = cluster_weights[slot_mask] @ dist_mat[slot_mask, :]
                    used_in_chosen = np.zeros(len(unique_thread_rgbs), dtype=bool)
                    used_in_chosen[chosen_arr] = True
                    slot_errors[used_in_chosen] = np.inf
                    best_u = int(np.argmin(slot_errors))
                    if not np.isfinite(slot_errors[best_u]):
                        continue

                    cand_chosen = list(chosen)
                    cand_chosen[slot_idx] = best_u
                    cand_arr = np.array(cand_chosen, dtype=int)
                    cand_assign = np.argmin(dist_mat[:, cand_arr], axis=1)
                    if not np.all(np.bincount(cand_assign, minlength=len(cand_arr)) > 0):
                        continue

                    cand_err = float(np.sum(cluster_weights * dist_mat[cluster_rows, cand_arr[cand_assign]]))
                    if cand_err < current_err - 1e-9:
                        chosen[slot_idx] = best_u
                        improved = True

                if not improved:
                    break

        chosen_arr = np.array(chosen, dtype=int)
        final_assign = np.argmin(dist_mat[:, chosen_arr], axis=1)
        used_slots = np.unique(final_assign)
        slot_remap = np.zeros(len(chosen), dtype=np.uint8)
        final_palette_rgb: List[Tuple[int, int, int]] = []
        for new_i, old_s in enumerate(used_slots):
            old_slot = int(old_s)
            slot_remap[old_slot] = new_i
            final_palette_rgb.append(unique_thread_rgbs[chosen[old_slot]])

        cluster_to_final = slot_remap[final_assign]
        q_out = cluster_to_final[old_to_cluster[q_arr]]
        if has_alpha and alpha_mask is not None:
            q_out[~alpha_mask] = 0
        return q_out, final_palette_rgb

    def _apply_clean_mode_filter(
        self,
        q_arr: np.ndarray,
        num_palette_colors: int,
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool
    ) -> np.ndarray:
        """Dissolve isolated 1- to 3-pixel speckles into surrounding dominant colors."""
        if self.pipeline_mode != "clean":
            return q_arr
        if has_alpha and alpha_mask is not None and np.any(alpha_mask) and num_palette_colors < 255:
            bg_sentinel = num_palette_colors
            q_for_filter = q_arr.copy()
            q_for_filter[~alpha_mask] = bg_sentinel
            filtered = np.array(
                Image.fromarray(q_for_filter, mode="P").filter(ImageFilter.ModeFilter(size=5)),
                dtype=np.uint8
            )
            fix_mask = alpha_mask & (filtered == bg_sentinel)
            filtered[fix_mask] = q_arr[fix_mask]
            filtered[~alpha_mask] = 0
            return filtered
        return np.array(
            Image.fromarray(q_arr, mode="P").filter(ImageFilter.ModeFilter(size=5)),
            dtype=np.uint8
        )

    def _quantize_for_budget(
        self,
        img: Image.Image,
        thread_palette,
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        target_colors: int
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
        """Quantize, optionally map to distinct threads, and apply clean mode filter."""
        use_thread_palette = bool(thread_palette and len(thread_palette) > 0)
        quant_colors = min(64, max(target_colors * 4, 32)) if use_thread_palette else target_colors

        if has_alpha and alpha_mask is not None:
            if np.any(alpha_mask):
                q_arr, base_palette_rgb = self._quantize_opaque_only(img, alpha_mask, quant_colors)
            else:
                return np.zeros((img.height, img.width), dtype=np.uint8), [(0, 0, 0)]
        else:
            quantized = self._run_pil_quantize(img, quant_colors)
            q_arr, base_palette_rgb = self._compact_quantized(quantized)

        if use_thread_palette:
            q_arr, final_palette_rgb = self._map_to_thread_palette(
                q_arr, base_palette_rgb, thread_palette, alpha_mask, has_alpha, target_colors=target_colors
            )
        else:
            final_palette_rgb = base_palette_rgb

        q_arr = self._apply_clean_mode_filter(q_arr, len(final_palette_rgb), alpha_mask, has_alpha)
        return q_arr, final_palette_rgb

    def _count_surviving_fg_colors(
        self,
        q_arr: np.ndarray,
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        bg_idx: int,
        min_area_px: int = 1
    ) -> int:
        """Count unique foreground color indices meeting the minimum pixel count threshold."""
        if has_alpha and alpha_mask is not None:
            if not np.any(alpha_mask):
                return 0
            vals, counts = np.unique(q_arr[alpha_mask], return_counts=True)
            return int(np.sum(counts >= min_area_px))

        vals, counts = np.unique(q_arr, return_counts=True)
        mask = counts >= min_area_px
        if bg_idx != -1:
            mask &= vals != bg_idx
        return int(np.sum(mask))

    def _prune_excess_fg_colors(
        self,
        q_arr: np.ndarray,
        palette_rgb: List[Tuple[int, int, int]],
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        bg_idx: int,
        max_fg_colors: int
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]], int]:
        """Iteratively merge lowest weighted-perceptual-cost foreground pairs down to max_fg_colors."""
        if has_alpha and alpha_mask is not None:
            if not np.any(alpha_mask):
                return q_arr, palette_rgb, -1
            relevant = q_arr[alpha_mask]
        else:
            relevant = q_arr.ravel()

        vals, cnts = np.unique(relevant, return_counts=True)
        counts = {int(v): int(c) for v, c in zip(vals, cnts)}
        active_fg = [
            idx for idx in sorted(counts)
            if not (not has_alpha and bg_idx != -1 and idx == bg_idx)
        ]

        if len(active_fg) <= max_fg_colors:
            return q_arr, palette_rgb, bg_idx

        pal_lab = _rgb_to_lab_batch(np.asarray(palette_rgb, dtype=np.uint8))
        cie94_mat = _cie94_distance_matrix(pal_lab, pal_lab, k_l=2.0)
        lut = np.arange(max(256, len(palette_rgb)), dtype=np.uint8)
        border_raw = (
            np.concatenate([q_arr[0, :], q_arr[-1, :], q_arr[:, 0], q_arr[:, -1]])
            if (not has_alpha and self.remove_background and bg_idx == -1)
            else None
        )

        while len(active_fg) > max_fg_colors:
            best_cost = float("inf")
            best_pair: Optional[Tuple[int, int]] = None
            for i in range(len(active_fg)):
                idx_a = active_fg[i]
                for j in range(i + 1, len(active_fg)):
                    idx_b = active_fg[j]
                    if counts[idx_a] <= counts[idx_b]:
                        u, v = idx_a, idx_b
                    else:
                        u, v = idx_b, idx_a
                    cost = counts[u] * float(cie94_mat[u, v])
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (u, v)

            if best_pair is None:
                break
            u, v = best_pair
            counts[v] += counts.pop(u)
            lut[lut == u] = v
            active_fg.remove(u)
            if border_raw is not None and bg_idx == -1:
                if int(np.count_nonzero(lut[border_raw] == v)) > 0.4 * len(border_raw):
                    bg_idx = v
                    active_fg.remove(v)

        q_merged = lut[q_arr]
        used_indices = np.unique(q_merged[alpha_mask]) if (has_alpha and alpha_mask is not None) else np.unique(q_merged)
        compact_lut = np.zeros(max(256, len(palette_rgb)), dtype=np.uint8)
        new_palette_rgb: List[Tuple[int, int, int]] = []
        new_bg_idx = -1
        for new_i, old_i in enumerate(used_indices):
            old_idx = int(old_i)
            compact_lut[old_idx] = new_i
            new_palette_rgb.append(palette_rgb[old_idx])
            if not has_alpha and bg_idx != -1 and old_idx == bg_idx:
                new_bg_idx = new_i

        q_compacted = compact_lut[q_merged]
        if has_alpha and alpha_mask is not None:
            q_compacted[~alpha_mask] = 0
        return q_compacted, new_palette_rgb, new_bg_idx

    def _enforce_fg_budget(
        self,
        q_arr: np.ndarray,
        palette_rgb: List[Tuple[int, int, int]],
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        bg_idx: int
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int]], int]:
        """Ensure total unique foreground colors never exceed self.num_colors."""
        total_fg = self._count_surviving_fg_colors(
            q_arr, alpha_mask, has_alpha, bg_idx, min_area_px=1
        )
        if total_fg <= self.num_colors:
            return q_arr, palette_rgb, bg_idx

        q_arr, palette_rgb, bg_idx = self._prune_excess_fg_colors(
            q_arr, palette_rgb, alpha_mask, has_alpha, bg_idx, self.num_colors
        )
        if self.pipeline_mode == "clean":
            q_arr = self._apply_clean_mode_filter(q_arr, len(palette_rgb), alpha_mask, has_alpha)
            if not has_alpha and self.remove_background:
                bg_idx = self._detect_background_color_idx(q_arr)
                total_fg = self._count_surviving_fg_colors(
                    q_arr, alpha_mask, has_alpha, bg_idx, min_area_px=1
                )
                if total_fg > self.num_colors:
                    q_arr, palette_rgb, bg_idx = self._prune_excess_fg_colors(
                        q_arr, palette_rgb, alpha_mask, has_alpha, bg_idx, self.num_colors
                    )
        elif not has_alpha and self.remove_background:
            bg_idx = self._detect_background_color_idx(q_arr)
        return q_arr, palette_rgb, bg_idx

    def _quantize_with_bg_budget(
        self,
        img: Image.Image,
        thread_palette,
        alpha_mask: Optional[np.ndarray],
        has_alpha: bool,
        min_area_px: int = 1
    ) -> Tuple[np.ndarray, List[int]]:
        """Quantize respecting num_colors, recovering lost foreground slots via budget expansion."""
        tried_budgets = set()
        if not has_alpha and self.remove_background and self.num_colors < 256:
            budget = self.num_colors + 1
            tried_budgets.add(budget)
            q_arr, final_palette_rgb = self._quantize_for_budget(
                img, thread_palette, alpha_mask, has_alpha, budget
            )
            bg_idx = self._detect_background_color_idx(q_arr)
            if bg_idx == -1:
                budget = self.num_colors
                tried_budgets.add(budget)
                q_arr, final_palette_rgb = self._quantize_for_budget(
                    img, thread_palette, alpha_mask, has_alpha, budget
                )
                bg_idx = self._detect_background_color_idx(q_arr)
        else:
            budget = self.num_colors
            tried_budgets.add(budget)
            q_arr, final_palette_rgb = self._quantize_for_budget(
                img, thread_palette, alpha_mask, has_alpha, budget
            )
            bg_idx = -1

        q_arr, final_palette_rgb, bg_idx = self._enforce_fg_budget(
            q_arr, final_palette_rgb, alpha_mask, has_alpha, bg_idx
        )
        surviving_fg = self._count_surviving_fg_colors(
            q_arr, alpha_mask, has_alpha, bg_idx, min_area_px
        )

        best_q, best_pal, best_bg, best_surviving = q_arr, final_palette_rgb, bg_idx, surviving_fg

        if best_surviving < self.num_colors and budget < 64:
            for _ in range(2):
                if best_surviving >= self.num_colors or budget >= 64:
                    break
                next_budget = min(64, budget + max(self.num_colors - best_surviving, 1))
                while next_budget in tried_budgets and next_budget < 64:
                    next_budget += 1
                if next_budget in tried_budgets:
                    break
                budget = next_budget
                tried_budgets.add(budget)

                q_try, pal_try = self._quantize_for_budget(
                    img, thread_palette, alpha_mask, has_alpha, budget
                )
                raw_palette_len = len(pal_try)
                bg_try = self._detect_background_color_idx(q_try) if (not has_alpha and self.remove_background) else -1
                q_try, pal_try, bg_try = self._enforce_fg_budget(
                    q_try, pal_try, alpha_mask, has_alpha, bg_try
                )
                surviving_try = self._count_surviving_fg_colors(
                    q_try, alpha_mask, has_alpha, bg_try, min_area_px
                )
                if surviving_try > best_surviving:
                    best_q, best_pal, best_bg, best_surviving = q_try, pal_try, bg_try, surviving_try
                if raw_palette_len < budget or best_surviving >= self.num_colors:
                    break

        best_q, best_pal, _ = self._enforce_fg_budget(
            best_q, best_pal, alpha_mask, has_alpha, best_bg
        )

        palette_data: List[int] = []
        for r, g, b in best_pal:
            palette_data.extend([r, g, b])
        return best_q, palette_data

    def _quantize_palette(
        self,
        img: Image.Image,
        thread_palette,
        alpha_mask: Optional[np.ndarray] = None,
        has_alpha: bool = False,
        min_area_px: int = 1
    ) -> Tuple[Image.Image, List[int]]:
        """Quantize image using a thread palette while respecting num_colors."""
        if alpha_mask is None and not has_alpha and (
            img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
        ):
            img, alpha_mask, has_alpha = self._prepare_rgb_and_alpha(img)

        q_arr, palette_data = self._quantize_with_bg_budget(
            img, thread_palette, alpha_mask, has_alpha, min_area_px=min_area_px
        )
        quantized = Image.fromarray(q_arr, mode="P")
        if palette_data:
            quantized.putpalette(palette_data)
        return quantized, palette_data

    def _quantize(
        self,
        img: Image.Image,
        thread_palette,
        alpha_mask: Optional[np.ndarray] = None,
        has_alpha: bool = False,
        min_area_px: int = 1
    ) -> Tuple[np.ndarray, List[int]]:
        """Quantize image using thread palette, clean max-coverage, or detailed octree."""
        return self._quantize_with_bg_budget(
            img, thread_palette, alpha_mask, has_alpha, min_area_px=min_area_px
        )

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

    def _parse_svg_length(self, val, default: float) -> float:
        """Parse SVG coordinate/dimension attribute into a float user-unit value."""
        if val is None:
            return float(default)
        try:
            return float(val)
        except (ValueError, TypeError):
            pass

        val_str = str(val).strip()
        if not val_str:
            return float(default)

        if self.svg is not None and hasattr(self.svg, 'unittouu'):
            try:
                res = float(self.svg.unittouu(val_str))
                if np.isfinite(res):
                    return res
            except Exception:
                pass

        match = re.match(r'^[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?', val_str)
        if match:
            try:
                return float(match.group(0))
            except (ValueError, TypeError):
                pass

        return float(default)

    def _get_user_units_per_mm(self) -> float:
        """Calculate the number of SVG document user units per millimeter."""
        if self.svg is not None:
            try:
                if hasattr(self.svg, 'unittouu'):
                    val = float(self.svg.unittouu("1mm"))
                    if val > 0 and np.isfinite(val):
                        return val
            except Exception:
                pass
            try:
                scale = getattr(self.svg, 'scale', 1.0) or 1.0
                if scale > 0 and np.isfinite(scale):
                    return float(PIXELS_PER_MM / scale)
            except Exception:
                pass
        return float(PIXELS_PER_MM)

    def _compute_shapely_transform(self, img_w: int, img_h: int) -> List[float]:
        """Compute the affine transform matrix from image pixel space to SVG document space."""
        x = self._parse_svg_length(self.image_node.get('x'), 0.0)
        y = self._parse_svg_length(self.image_node.get('y'), 0.0)
        width = self._parse_svg_length(self.image_node.get('width'), float(img_w))
        height = self._parse_svg_length(self.image_node.get('height'), float(img_h))

        if width <= 0:
            width = float(img_w)
        if height <= 0:
            height = float(img_h)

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

        uu_per_mm = self._get_user_units_per_mm()
        tolerance_doc = self.tolerance_mm * uu_per_mm
        min_area_doc = self.min_area_mm2 * (uu_per_mm ** 2)
        overlap_doc = self.overlap_mm * uu_per_mm

        pixel_area_doc = abs(
            shapely_matrix[0] * shapely_matrix[3] - shapely_matrix[1] * shapely_matrix[2]
        )
        if min_area_doc > 0 and pixel_area_doc > 0:
            min_area_px = max(1, int(np.ceil(min_area_doc / pixel_area_doc)))
        else:
            min_area_px = 1

        q_array, palette_data = self._quantize(
            filtered_image,
            thread_palette,
            alpha_mask=alpha_mask,
            has_alpha=has_alpha,
            min_area_px=min_area_px
        )
        bg_color_idx = self._detect_background_color_idx(q_array) if (self.remove_background and not has_alpha) else -1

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
