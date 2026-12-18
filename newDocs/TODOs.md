# Ink/Stitch Feature Improvements & Known TODOs

This document tracks items that are partially implemented, have known limitations, or have planned enhancements.

---

Want to be able to have a 'ragged' edge of a fill object - this woudl entail some randomness in making the border edge
Would like to be able to specify (as an option, not required) a direction for the gradient fill lines to all flow so they dont curve

## 1. Curved Gradient: Two Shapes / Combined Union Object

- **Current Behavior**: When two shapes are selected, `Curved Gradient Setup` extracts the overlapping seam line and end lines as guide curves, but bundles them with only the first shape.
- **Problem**: The second shape is left out, and the resulting stitch group only covers the first shape rather than the full combined region between the two colors.
- **Improvement Plan**:
  - Automatically compute the union of the two shapes (or a transition band spanning the overlap).
  - Use the unified shape as the fill object with `linear_gradient_fill` and `gradient_type=1`.
  - Bundle the unified shape and guide curves in a group, and preserve the original shapes as reference underlays or optionally trim them.

---

## 2. Gradient Blend: Layer Placement on Same Layer

- **Current Behavior**: The `Gradient Blend` extension offers two placement options: *New layer on top* and *Top of current layer*.
- **Problem**: When both shapes are on different layers, the *Top of current layer* placement can fail to position the blend object above both shapes due to group indexing inconsistencies.
- **Improvement Plan**:
  - Locate the common ancestor container of both shapes.
  - Determine which of the two shapes appears later in document order (the topmost of the two).
  - Insert the generated blend path directly above that topmost element in the DOM tree, guaranteeing it appears visually on top regardless of nesting.

---

## 3. Curved Gradient: High Curvature & Complex Contours

- **Current Behavior**: Row morphing in `curved_gradient_follow_curves` interpolates row shapes between successive guide curves across the shape using perpendicular normal projection and exact geometric distance. Minimum row spacing is strictly maintained across curves and bends ($\ge 99\%$ of setting).
- **Status**: Row spacing calculation resolved (perpendicular projection onto curve normals prevents crowding on slopes, and raw parallel offset preserves smooth extrapolated rows without chord chopping).
- **Remaining Improvements**:
  - Add guide curve validation to warn the user if guide curves physically self-intersect or intersect each other.
  - Implement adaptive curvature relaxation for extreme multi-loop curves.

---

## 4. Curved Gradient: Multi-Part Shapes and Holes

- **Current Behavior**: Guide curves are projected across the overall shape bounding box and clipped against the shape polygon.
- **Problem**: For shapes with large interior cutouts (doughnuts) or multiple disconnected islands, row travel between separate segments can introduce extra jump/travel stitches.
- **Improvement Plan**:
  - Detect multi-polygon geometries and route stitch paths to minimize travel stitching across voids.
  - Support independent guide curve sets for separate islands within the same composite element.

---

## 5. Trace Image: Shared-Edge Bézier Curve Tiling

- **Current Behavior**:
  - *Polygonal Shapes* tiles flush with zero gaps by directly extracting shared polygon borders.
  - *Smooth Curves* smooths each color boundary independently using Bézier spline approximation.
- **Problem**: In *Smooth Curves* mode, tiny hairline gaps or small overlaps can occasionally appear between neighboring color patches because each patch's curve is smoothed independently.
- **Improvement Plan**:
  - Implement topological boundary tracing where shared edges between two color regions are extracted as a single shared path, smoothed once, and shared by both adjoining shapes.
  - Alternatively, recommend the *Polygonal Shapes* style with pull-compensation overlap for zero-gap embroidery production.

---

## 6. Live Canvas Interaction for Params

- **Current Behavior**: Ink/Stitch's `Params` tool runs as a modal wxPython dialog that blocks the Inkscape canvas until closed.
- **Problem**: The user cannot use Inkscape's Node tool (`N`) or color palette to adjust guide curves while simultaneously viewing stitch simulation.
- **Improvement Plan**:
  - Investigate lightweight live canvas renderers or Inkscape canvas overlays for stitch paths to allow real-time preview during interactive node adjustments.

## 7. Color Pallette Selection for Curved Gradient Generation

- **Current Behavior**: In the curved gradient setup, colors are defined by a start and an end, only using hex values
- **Problem**: The user must manually input hex values for the colors instead of using the dropper or a visual color selection, additionally colors for the individual curves aree unable to be chosen (only fills the gradient)
- **Improvement Plan**:
  - Investigate ability to add visual color selection into the setup menu. Also look into method to allow selecting color for each of the curves.
