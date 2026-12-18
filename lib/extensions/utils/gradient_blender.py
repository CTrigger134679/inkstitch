# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import math
from typing import List, Optional, Tuple

import numpy as np
from shapely import make_valid
from shapely.affinity import affine_transform
from shapely.geometry import Polygon
from shapely.ops import unary_union

from ...svg import PIXELS_PER_MM
from .bitmap_tracer import coords_to_polygon_path


def shapely_to_svg_path_d(geom) -> str:
    """Convert a Shapely Polygon or MultiPolygon into a clean SVG path d string."""
    if geom is None or geom.is_empty:
        return ""
    geoms = geom.geoms if hasattr(geom, 'geoms') else [geom]
    subpaths: List[str] = []
    for p in geoms:
        if not isinstance(p, Polygon) or p.is_empty:
            continue
        ext = coords_to_polygon_path(p.exterior.coords)
        if ext:
            subpaths.append(ext)
        for interior in p.interiors:
            hole = coords_to_polygon_path(interior.coords)
            if hole:
                subpaths.append(hole)
    return " ".join(subpaths)


class GradientBlendResult:
    """Holds the result of a gradient blend calculation."""

    def __init__(
        self,
        band_d: str,
        start_pt: Tuple[float, float],
        end_pt: Tuple[float, float],
        color1: str,
        color2: str,
        trimmed_d1: Optional[str] = None,
        trimmed_d2: Optional[str] = None,
    ):
        self.band_d = band_d
        self.start_pt = start_pt
        self.end_pt = end_pt
        self.color1 = color1
        self.color2 = color2
        self.trimmed_d1 = trimmed_d1
        self.trimmed_d2 = trimmed_d2


class GradientBlender:
    """
    Computes a transition blend shape and gradient vector between two adjacent or near shapes.
    """

    def __init__(
        self,
        shape1,
        shape2,
        color1: str,
        color2: str,
        width_mm: float = 8.0,
        offset_mm: float = 0.0,
        shape_mode: str = "band",
        trim_mode: str = "keep",
        auto_angle: bool = True,
        manual_angle_deg: float = 0.0,
        overlap_mm: float = 0.2,
    ):
        self.shape1 = make_valid(shape1)
        self.shape2 = make_valid(shape2)
        self.color1 = color1
        self.color2 = color2
        self.width_doc = max(0.5, width_mm) * PIXELS_PER_MM
        self.offset_doc = offset_mm * PIXELS_PER_MM
        self.shape_mode = str(shape_mode).lower().strip()
        self.trim_mode = str(trim_mode).lower().strip()
        self.auto_angle = auto_angle
        self.manual_angle_deg = manual_angle_deg
        self.overlap_doc = max(0.0, overlap_mm) * PIXELS_PER_MM

    def _detect_seam(self) -> Optional[Polygon]:
        """Identify the seam or overlap region between the two shapes."""
        overlap = self.shape1.intersection(self.shape2)
        if not overlap.is_empty and overlap.area > 1e-4:
            return overlap

        # Near edges with gap: search within buffer
        search_radius = max(self.width_doc * 0.5, 3.0 * PIXELS_PER_MM)
        b1 = self.shape1.buffer(search_radius, join_style=1)
        b2 = self.shape2.buffer(search_radius, join_style=1)
        seam_zone = b1.intersection(b2)
        if seam_zone.is_empty or seam_zone.area < 1e-4:
            return None
        return seam_zone

    def _compute_direction_vector(self) -> np.ndarray:
        """Compute the 2D unit vector pointing from shape 1 toward shape 2."""
        if not self.auto_angle:
            rad = math.radians(self.manual_angle_deg)
            return np.array([math.cos(rad), math.sin(rad)])

        c1 = np.array([self.shape1.centroid.x, self.shape1.centroid.y])
        c2 = np.array([self.shape2.centroid.x, self.shape2.centroid.y])
        vec = c2 - c1
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            return vec / norm
        return np.array([1.0, 0.0])

    def _build_band_geometry(self, seam_zone, unit_vec: np.ndarray):
        """Construct the transition band geometry aligned with the seam."""
        shifted_seam = seam_zone
        if abs(self.offset_doc) > 1e-4:
            dx = float(unit_vec[0] * self.offset_doc)
            dy = float(unit_vec[1] * self.offset_doc)
            shifted_seam = affine_transform(seam_zone, [1.0, 0.0, 0.0, 1.0, dx, dy])

        expanded = shifted_seam.buffer(self.width_doc * 0.5, join_style=1)
        combined_coverage = self.shape1.union(self.shape2)
        overlap = self.shape1.intersection(self.shape2)

        if not overlap.is_empty and overlap.area > 1e-4:
            clipped = expanded.intersection(combined_coverage)
        else:
            search_radius = max(self.width_doc * 0.5, 3.0 * PIXELS_PER_MM)
            clipped = expanded.intersection(combined_coverage.buffer(search_radius, join_style=1))

        return make_valid(clipped)

    def _compute_gradient_endpoints(self, geom, unit_vec: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Calculate start and end points of the linear gradient vector across the geometry."""
        coords = []
        geoms = geom.geoms if hasattr(geom, 'geoms') else [geom]
        for g in geoms:
            if isinstance(g, Polygon) and not g.is_empty:
                coords.extend(g.exterior.coords)

        c = np.array([geom.centroid.x, geom.centroid.y])
        if not coords:
            p1 = c - unit_vec * (self.width_doc * 0.5)
            p2 = c + unit_vec * (self.width_doc * 0.5)
            return (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))

        pts = np.array(coords)
        projections = np.dot(pts, unit_vec)
        center_proj = np.dot(c, unit_vec)
        t_min = float(np.min(projections) - center_proj)
        t_max = float(np.max(projections) - center_proj)

        ux = float(unit_vec[0])
        uy = float(unit_vec[1])
        mid_pt = geom.centroid

        if (t_max - t_min) > self.width_doc * 1.25:
            half_span = self.width_doc / 2.0
            start_pt = (mid_pt.x - ux * half_span, mid_pt.y - uy * half_span)
            end_pt = (mid_pt.x + ux * half_span, mid_pt.y + uy * half_span)
        else:
            start_pt = (c[0] + ux * t_min, c[1] + uy * t_min)
            end_pt = (c[0] + ux * t_max, c[1] + uy * t_max)

        return (float(start_pt[0]), float(start_pt[1])), (float(end_pt[0]), float(end_pt[1]))

    def _trim_shapes(self, band_geom) -> Tuple[Optional[str], Optional[str]]:
        """Trim the original shapes back so they cleanly abut the gradient band."""
        if self.trim_mode != "trim":
            return None, None

        p1_trimmed = make_valid(self.shape1.difference(band_geom))
        p2_trimmed = make_valid(self.shape2.difference(band_geom))

        if self.overlap_doc > 0:
            p1_trimmed = make_valid(p1_trimmed.buffer(self.overlap_doc, join_style=1))
            p2_trimmed = make_valid(p2_trimmed.buffer(self.overlap_doc, join_style=1))

        d1 = shapely_to_svg_path_d(p1_trimmed)
        d2 = shapely_to_svg_path_d(p2_trimmed)
        return d1, d2

    def blend(self) -> Optional[GradientBlendResult]:
        """Perform the gradient blend calculation and return the result."""
        if self.shape1.is_empty or self.shape2.is_empty:
            return None

        unit_vec = self._compute_direction_vector()

        if self.shape_mode == "union":
            band_geom = make_valid(self.shape1.union(self.shape2))
        else:
            seam_zone = self._detect_seam()
            if seam_zone is None:
                return None
            band_geom = self._build_band_geometry(seam_zone, unit_vec)

        if band_geom.is_empty:
            return None

        start_pt, end_pt = self._compute_gradient_endpoints(band_geom, unit_vec)
        band_d = shapely_to_svg_path_d(band_geom)
        trimmed_d1, trimmed_d2 = self._trim_shapes(band_geom)

        return GradientBlendResult(
            band_d=band_d,
            start_pt=start_pt,
            end_pt=end_pt,
            color1=self.color1,
            color2=self.color2,
            trimmed_d1=trimmed_d1,
            trimmed_d2=trimmed_d2,
        )
