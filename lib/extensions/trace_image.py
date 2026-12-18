# Authors: see git history
#
# Copyright (c) 2026 Authors
# Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

from inkex import Boolean, Group, Image as InkexImage, Layer, PathElement, errormsg

from ..i18n import _
from .base import InkstitchExtension
from .utils.bitmap_tracer import BitmapTracer


class TraceImage(InkstitchExtension):
    """
    Traces an image into simplified color vector shapes on a dedicated layer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arg_parser.add_argument("--notebook")
        self.arg_parser.add_argument(
            "-c", "--num-colors", "--num_colors", type=int, default=5, dest="num_colors",
            help="Number of colors to reduce the image to"
        )
        self.arg_parser.add_argument(
            "-p", "--palette", type=str, default="None", dest="palette",
            help="Thread palette to map colors to"
        )
        self.arg_parser.add_argument(
            "-s", "--smoothness", type=float, default=0.35, dest="smoothness",
            help="Smoothness factor for organic curves (0 = angular, 1 = curved)"
        )
        self.arg_parser.add_argument(
            "-a", "--corner-angle", "--corner_angle", type=float, default=75.0, dest="corner_angle",
            help="Corner angle threshold in degrees for sharp corners"
        )
        self.arg_parser.add_argument(
            "-t", "--tolerance", type=float, default=0.15, dest="tolerance",
            help="Simplification tolerance in mm"
        )
        self.arg_parser.add_argument(
            "-m", "--min-area", "--min_area", type=float, default=1.0, dest="min_area",
            help="Minimum area in mm² for shapes to keep"
        )
        self.arg_parser.add_argument(
            "-o", "--overlap", type=float, default=0.2, dest="overlap",
            help="Pull compensation overlap buffer in mm"
        )
        self.arg_parser.add_argument(
            "-d", "--despeckle", type=int, default=3, dest="despeckle",
            help="Despeckle median filter size (pixels)"
        )
        self.arg_parser.add_argument(
            "-b", "--remove-background", "--remove_background", type=Boolean, default=True, dest="remove_background",
            help="Automatically remove image background"
        )
        self.arg_parser.add_argument(
            "-x", "--max-dimension", "--max_dimension", type=int, default=1024, dest="max_dimension",
            help="Maximum pixel dimension for processing (0 for full original resolution)"
        )
        self.arg_parser.add_argument(
            "--pipeline-mode", "--pipeline_mode", type=str, default="clean", dest="pipeline_mode",
            help="Tracing pipeline mode (clean or detailed)"
        )
        self.arg_parser.add_argument(
            "--shape-mode", "--shape_mode", type=str, default="polygon", dest="shape_mode",
            help="Shape style: polygon (clean polygonal shapes) or curve (organic Bezier curves)"
        )
        self.arg_parser.add_argument(
            "-l", "--layer-name", "--layer_name", type=str, default="Traced Image", dest="layer_name",
            help="Name of the new layer for traced vectors"
        )
        self.arg_parser.add_argument(
            "-k", "--hide-original", "--hide_original", type=Boolean, default=False, dest="hide_original",
            help="Hide the original image after tracing"
        )

    def effect(self):
        images = [
            el for el in self.svg.selection
            if isinstance(el, InkexImage) or el.tag_name == 'image'
        ]

        if not images:
            errormsg(_("Please select at least one image to trace into vector shapes."))
            return

        for image in images:
            self._trace_single_image(image)

    def _trace_single_image(self, image):
        image_label = image.label or image.get('id', 'image')

        tracer = BitmapTracer(
            svg_document=self.svg,
            image_node=image,
            num_colors=self.options.num_colors,
            palette_name=self.options.palette,
            smoothness=self.options.smoothness,
            corner_angle_deg=self.options.corner_angle,
            tolerance_mm=self.options.tolerance,
            min_area_mm2=self.options.min_area,
            overlap_mm=self.options.overlap,
            despeckle=self.options.despeckle,
            remove_background=self.options.remove_background,
            max_dimension=self.options.max_dimension,
            pipeline_mode=self.options.pipeline_mode,
            shape_mode=self.options.shape_mode
        )

        results = tracer.trace()
        if not results:
            errormsg(_("Could not trace vector paths from image '{image_label}'.").format(
                image_label=image_label
            ))
            return

        # Create new dedicated layer on top of document
        layer_title = f"{self.options.layer_name}: {image_label}"
        new_layer = Layer()
        new_layer.label = layer_title
        new_layer.set('id', self.svg.get_unique_id('layer_traced_'))
        self.svg.add(new_layer)

        for result in results:
            color_group = Group()
            color_group.label = result.name
            color_group.set('id', self.svg.get_unique_id('color_group_'))
            new_layer.add(color_group)

            for path_d in result.paths:
                path_el = PathElement()
                path_el.set('d', path_d)
                path_el.style['fill'] = result.hex_color
                path_el.style['fill-rule'] = 'evenodd'
                path_el.style['stroke'] = 'none'
                path_el.set('id', self.svg.get_unique_id('traced_path_'))
                color_group.add(path_el)

        if self.options.hide_original:
            image.style['display'] = 'none'
