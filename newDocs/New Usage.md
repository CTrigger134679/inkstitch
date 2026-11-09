# Usage of the newly added features

## Trace image

1. Select the image to 'trace'
2. Go Extensions -> Ink/Stitch -> Tools: Fill -> Trace Image...
3. Adjust settings (It takes a few seconds to generate for each change if live) and apply

### Controllable settings

- **Tracing pipeline (`pipeline-mode`)**: Switches between Clean (posterized, speckle-free) and Detailed (preserves raw pixel variations).
- **Shape style (`shape-mode`)**: Chooses between Polygonal Shapes (straight-edged, flush-tiled shapes with zero gaps) and Smooth Curves (organic Bézier curves).
- **Number of colors (`num-colors`)**: Sets how many distinct colors the image is reduced to.
- **Thread Palette (`palette`)**: Maps the reduced colors to real thread shades from a selected embroidery thread brand catalog.
- **Remove Background (`remove-background`)**: Automatically detects and discards the image's background color so it is not stitched.
- **Noise reduction / Despeckle (`despeckle`)**: Controls the filter radius used to clean up digital noise, compression artifacts, and pixel dithering.
- **Max resolution cap (`max-dimension`)**: Limits the maximum image dimension during processing to balance speed against fine detail.
- **Smoothness (`smoothness`)**: Controls how rounded curve segments are when using smooth curves (0 is angular, 1 is fully rounded).
- **Corner angle threshold (`corner-angle`)**: Sets the angle threshold where sharp corners are preserved rather than smoothed out.
- **Curve tolerance (`tolerance`)**: Sets how aggressively curve paths are simplified to eliminate pixel stair-stepping.
- **Pull compensation overlap (`overlap`)**: Expands adjacent color boundaries so they slightly overlap, preventing fabric gaps when stitched.
- **Minimum shape area (`min-area`)**: Discards tiny color specks smaller than this area in mm² to keep the design clean.
- **New layer name prefix (`layer-name`)**: Sets the name for the new layer where the generated vector shapes are placed.
- **Hide original image (`hide-original`)**: Toggles whether the source bitmap image is hidden after tracing finishes.

## Curved gradient

1. Select the object to apply gradient stitching to
2. Go Extensions -> Ink/Stitch -> Tools: Fill -> Curved Gradient Setup...
3. Adjust settings
    - Select how many colors wanted to be used on the gradient - you can change the colors of the gradient later
4. When generated, you should see the lines generated that you can then adjust
5. When you have the shapes right, go Extensions -> Ink/Stitch -> Params
    - Here you can see the stitch for the object (don't have the lines selected)

### Controllable settings

#### Setup Dialog (Extensions > Ink/Stitch > Tools: Fill > Curved Gradient Setup)

- **Number of guide curves (`line_count`)**: Sets how many colored guide curves to place across the shape when no existing SVG gradient is present.
- **Initial direction (`direction`)**: Controls whether guide curves are initially laid out horizontally, vertically, or automatically along the primary shape axis.
- **Initial curve shape (`curve_style`)**: Chooses between curved arcs with handles (easy to bend with the Node tool) or straight lines.
- **Start color (`start_color`)**: Sets the hex color used for the first guide curve when the shape does not already have an SVG gradient.
- **End color (`end_color`)**: Sets the hex color used for the last guide curve when the shape does not already have an SVG gradient.
- **Stitch direction (`stitch_strategy`)**: Chooses whether stitch rows morph and curve along the guide lines ("Follow Curves") or stay straight at a fixed angle ("Fixed Angle").

#### Params Dialog (Extensions > Ink/Stitch > Params)

- **Gradient Type**: Chooses between standard Linear (SVG Gradient) and Curved Guide Lines.
- **Curved gradient stitch direction**: Selects whether rows curve along the guide curves ("Follow Curves") or stay straight ("Fixed Angle").
- **Reverse gradient**: Flips the start and end direction of the gradient color flow.
- **End handling**: Controls whether regions outside the guide curves stay as solid end colors ("Clamp") or fade into the shape's original fill color.
