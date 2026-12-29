# File: __init__.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Custom icon set of the Tailor interface.

The PNGs under ``png/`` are drawn by ``make_icons.py`` (64 px, plus ``@32``).
Panels ask for ``icon_value=icon_id("sew")``; GPU-drawn toolbars ask for
``icon_texture("sew")``. An unknown name or a missing file raises, naming it.
"""

import os

ICON_NAMES = (
    "tailor_mode", "sew", "seam", "run_a", "run_b", "reverse", "swap",
    "notch", "notch_auto", "ease_uniform", "ease_middle", "ease_start",
    "ease_end", "stride", "find_seams", "bring_together", "undo", "clear",
    "leave", "tie", "gap_close", "gap_far", "warn", "ok", "eye_on", "eye_off",
    "trash", "select", "rename", "rebuild", "firm_edge", "fasten", "fasten_bend", "topstitch", "bar_tack", "buttonhole", "turned_edge", "allowance", "tack", "piece", "pair", "ease_matched",
    "ease_ok", "ease_heavy", "ease_mismatch", "group_add", "help", "finished",
    "fold", "fold_flip", "fold_pose", "pleat", "make_cloth", "make_body", "fabric", "check", "arrange", "weld", "weld_closed", "bend_one", "hold", "slides",
    "start_here", "first_start", "sew_first",
)

PNG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png")

# The preview collection and the GPU textures live between register and
# unregister; no file describes them.
_previews = {}
_gpu_images = {}


def icon_names():
    """Every icon name, in the order the contact sheet shows them."""
    return ICON_NAMES


def icon_path(name, small=False):
    """Path of the PNG of ``name`` (64 px, or the 32 px one)."""
    if name not in ICON_NAMES:
        raise KeyError("unknown Tailor icon %r; known: %s" % (name, ", ".join(ICON_NAMES)))
    return os.path.join(PNG_DIR, name + ("@32.png" if small else ".png"))


def icon_id(name):
    """The ``icon_value`` of ``name`` for ``layout.operator(text="", ...)``."""
    path = icon_path(name)
    if not _previews:
        raise RuntimeError("Tailor icons are not registered (asked for %r)" % name)
    return _previews["icons"][name].icon_id


def _read_pixels(name):
    import bpy
    path = icon_path(name)
    if not os.path.isfile(path):
        raise FileNotFoundError("Tailor icon file is missing: %s" % path)
    image = bpy.data.images.load(path, check_existing=False)
    try:
        # Raw straight-alpha sRGB values, the way the PNG stores them.
        image.alpha_mode = 'CHANNEL_PACKED'
        image.colorspace_settings.name = 'Non-Color'
        width, height = image.size
        pixels = [0.0] * (width * height * 4)
        image.pixels.foreach_get(pixels)
    finally:
        bpy.data.images.remove(image)
    return width, height, pixels


def icon_pixels(name):
    """``(width, height, floats)``: RGBA, straight alpha, bottom row first."""
    return _read_pixels(name)


def icon_texture(name):
    """Cached ``gpu.types.GPUTexture`` of ``name`` for a POST_PIXEL handler.

    Draw it with straight-alpha blending (``gpu.state.blend_set('ALPHA')``).
    """
    texture = _gpu_images.get(name)
    if texture is None:
        import gpu
        width, height, pixels = _read_pixels(name)
        buffer = gpu.types.Buffer('FLOAT', len(pixels), pixels)
        texture = gpu.types.GPUTexture((width, height), format='RGBA8', data=buffer)
        _gpu_images[name] = texture
    return texture


def register():
    import bpy.utils.previews
    unregister()
    collection = bpy.utils.previews.new()
    try:
        for name in ICON_NAMES:
            path = icon_path(name)
            if not os.path.isfile(path):
                raise FileNotFoundError("Tailor icon file is missing: %s" % path)
            preview = collection.load(name, path, 'IMAGE')
            # A preview is read lazily and draws as a loading spinner until
            # its pixels are asked for; asking here loads it before the
            # first redraw.
            preview.icon_pixels_float[:]
    except BaseException:
        bpy.utils.previews.remove(collection)
        raise
    _previews["icons"] = collection


def unregister():
    import bpy.utils.previews
    collection = _previews.pop("icons", None)
    if collection is not None:
        bpy.utils.previews.remove(collection)
    _gpu_images.clear()
