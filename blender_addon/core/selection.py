"""The selection, the active object and the mode, read without a window.

``context.selected_objects`` is supplied by the window's screen, so it is
missing from ``bpy.context`` while Blender runs without one: a headless
Blender after a file is opened has no window, and the attribute raises
``AttributeError``. A poll that read it then answered false, so every mesh
cleaning button and its MCP tool read as unavailable and refused. The view
layer is always there, and answers the same question: an object counts when it
is selected and visible, the two conditions ``selected_objects`` applies.

``context.edit_object`` is missing the same way, and ``context.mode`` is
worse: it does not raise, it answers ``OBJECT`` for an object that is in Edit
Mode, so a poll that wanted Object Mode passed while the mesh was being edited.
The active object's own mode says what it is.
"""

# ``Object.mode`` to ``Context.mode``, by the object's type for the modes that
# name it (Edit Mode is EDIT_MESH for a mesh, EDIT_CURVE for a curve).
_MODE_OF_OBJECT_MODE = {
    "OBJECT": "OBJECT",
    "POSE": "POSE",
    "SCULPT": "SCULPT",
    "VERTEX_PAINT": "PAINT_VERTEX",
    "WEIGHT_PAINT": "PAINT_WEIGHT",
    "TEXTURE_PAINT": "PAINT_TEXTURE",
    "PARTICLE_EDIT": "PARTICLE",
    "SCULPT_CURVES": "SCULPT_CURVES",
    "PAINT_GREASE_PENCIL": "PAINT_GREASE_PENCIL",
    "EDIT_GPENCIL": "EDIT_GPENCIL",
    "SCULPT_GREASE_PENCIL": "SCULPT_GREASE_PENCIL",
    "WEIGHT_GREASE_PENCIL": "WEIGHT_GREASE_PENCIL",
    "VERTEX_GREASE_PENCIL": "VERTEX_GREASE_PENCIL",
}
_EDIT_MODE_OF_TYPE = {
    "MESH": "EDIT_MESH",
    "CURVE": "EDIT_CURVE",
    "SURFACE": "EDIT_SURFACE",
    "META": "EDIT_METABALL",
    "FONT": "EDIT_TEXT",
    "ARMATURE": "EDIT_ARMATURE",
    "LATTICE": "EDIT_LATTICE",
    "CURVES": "EDIT_CURVES",
    "POINTCLOUD": "EDIT_POINTCLOUD",
    "GREASEPENCIL": "EDIT_GREASE_PENCIL",
}


def selected_objects(context) -> list:
    """The window's own answer when it has one (an operator run under
    ``temp_override(selected_objects=...)`` is read through it), else the
    view layer's."""
    # Asked once: Blender makes the list anew each time, and a poll of every
    # button of the panel comes here.
    selected = getattr(context, "selected_objects", None)
    if selected is not None:
        return list(selected)
    view_layer = context.view_layer
    return [o for o in view_layer.objects
            if o.select_get(view_layer=view_layer) and o.visible_get(view_layer=view_layer)]


def active_object(context):
    """The active object: the window's own answer when it has one, else the
    view layer's (``context.active_object`` is missing with no window)."""
    if hasattr(context, "active_object"):
        return context.active_object
    return context.view_layer.objects.active


def edit_object(context):
    """The object in Edit Mode: the window's own answer when it has one, else
    the view layer's active object when it is in Edit Mode."""
    if hasattr(context, "edit_object"):
        return context.edit_object
    active = context.view_layer.objects.active
    return active if active is not None and active.mode == "EDIT" else None


def mode(context) -> str:
    """``context.mode``: the window's own answer when it has one, else the
    active object's mode named the way ``context.mode`` names it."""
    if hasattr(context, "edit_object"):
        return context.mode
    active = context.view_layer.objects.active
    if active is None:
        return "OBJECT"
    if active.mode == "EDIT":
        return _EDIT_MODE_OF_TYPE[active.type]
    return _MODE_OF_OBJECT_MODE[active.mode]


def set_mode(mode: str):
    """``bpy.ops.object.mode_set(mode=...)``, which polls ``context.active_object``
    and so refuses ("Context missing active object") with no window. Run under
    the first window then, the way ``attach_modal`` gives a modal one; the
    window's screen supplies the active object."""
    import contextlib

    import bpy  # pyright: ignore

    context = bpy.context
    window = (contextlib.nullcontext() if hasattr(context, "edit_object")
              else context.temp_override(window=context.window_manager.windows[0]))
    with window:
        return bpy.ops.object.mode_set(mode=mode)


def objects_in_mode(context) -> list:
    """The objects being edited together: the window's own answer when it has
    one (``objects_in_mode_unique_data``), else the view layer's visible
    objects that are in Edit Mode."""
    if hasattr(context, "objects_in_mode_unique_data"):
        return list(context.objects_in_mode_unique_data)
    view_layer = context.view_layer
    return [o for o in view_layer.objects
            if o.mode == "EDIT" and o.visible_get(view_layer=view_layer)]
