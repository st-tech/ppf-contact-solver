"""Look straight at the Flow View's slice, as its button does, from
``PPF_CAPTURE_BACK`` times as far, to show more of the air."""

import os

import bpy

space = bpy.context.area.spaces.active
space.show_region_ui = False
bpy.ops.flow.look_at_slice()
space.region_3d.view_distance *= float(os.environ.get("PPF_CAPTURE_BACK", "1"))
