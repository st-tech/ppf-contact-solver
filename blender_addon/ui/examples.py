# File: examples.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Examples panel: pick one of the Blender example scripts, edit the
# parameters of its `build()`, and populate a scene with it.
#
# The scripts are read by `core/example_catalog.py` (structure only, nothing
# executed). The panel's state lives on the window manager, not on a scene: it
# is a choice the artist is making, not part of any scene they would save, and
# Populate can make a new scene.
#
# POPULATE DOES WHAT RUNNING THE SCRIPT DOES. Each script's `__main__` calls
# `solver.clear()` and then `build()`; Populate runs the same two calls, in a
# new Blender scene by default (so nothing the artist has is touched) or in the
# current one. The script is loaded fresh from its file on every press, so an
# edited example is what gets built.
#
# THE BACKEND IS LEFT ALONE. Populate changes neither the connection nor the
# Backend Communicator panel's fields: `solver.clear()` keeps them, and a new
# scene takes them from the scene Populate was pressed in.

from __future__ import annotations

import importlib.util
import textwrap

import bpy  # pyright: ignore
from ..i18n.text import iface_
from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup  # pyright: ignore

from ..core import example_catalog as catalog
from ..core.availability import refuse_when_unavailable
from ..core.utils import get_category_name, ui_scale

# Each ERROR_ template of the example catalog, as the catalog text it is shown
# with: the catalog reads scripts where nothing translates and keeps English.
# _untangle_outcomes_are_catalog_text_ holds this table to the module.
_EXAMPLE_ERROR_TEXT = {
    catalog.ERROR_NO_BUILD: lambda: iface_("the script defines no build()"),
    catalog.ERROR_NO_DEFAULT: lambda: iface_("build() parameter '{name}' has no default"),
}


def example_error(example):
    """Why *example* cannot be populated, in the user's language where the
    catalog said it with one of its templates; its English otherwise."""
    said = example.error_said
    shown = _EXAMPLE_ERROR_TEXT.get(said.template) if said is not None else None
    if shown is None or example.error != said.template.format(**dict(said.values)):
        return example.error
    return shown().format(**dict(said.values))
from ..models.enum_props import EnumProperty, dynamic_enum_items


# The catalog, read once and again on Refresh. The enum's item tuples live
# here too, so one list serves every redraw; `dynamic_enum_items` keeps the
# returned list referenced as every dynamic enum in the add-on must.
_CATALOG: list[catalog.Example] = []
_ITEMS: list[tuple[str, str, str]] = []
_LOADED = False


def _load_catalog(force: bool = False) -> list[catalog.Example]:
    global _LOADED
    if force or not _LOADED:
        _CATALOG[:] = catalog.read_catalog()
        _ITEMS[:] = [(e.key, e.title, e.description) for e in _CATALOG]
        _LOADED = True
    return _CATALOG


# The scripts a draw left to be read, one a timer tick.
_TO_READ: list[str] = []


def _read_scripts_tick():
    """Read the next example script; then list them all, and redraw.

    Parsing the scripts takes a second or more in all, which the first draw of
    the panel held Blender for. The catalog keeps what it parsed, so the list
    made at the end reads the files and parses none again."""
    from ..core.timer_failures import report_timer_failure, timer_step_ok

    try:
        if _TO_READ and not _LOADED:
            catalog.read_example(_TO_READ.pop(0))
            return 0.0
        _TO_READ.clear()
        _load_catalog()
        from ..core.utils import redraw_all_windows

        redraw_all_windows("VIEW_3D")
    except Exception as e:
        # The next draw of the panel starts the read again.
        report_timer_failure("example scripts read", e)
    else:
        timer_step_ok("example scripts read")
    return None


def find_example(key: str) -> catalog.Example | None:
    return next((e for e in _load_catalog() if e.key == key), None)


@dynamic_enum_items
def _example_items(_self, _context):
    _load_catalog()
    return _ITEMS


def _on_example_changed(self, _context):
    load_params(self)


class EXAMPLES_PG_Param(PropertyGroup):
    """One editable `build()` parameter. Only the value field of its kind is
    shown; the others stay at their defaults."""

    # [feature] prop:EXAMPLES_PG_Param.kind
    kind: StringProperty(options={"HIDDEN"})
    # [feature] prop:EXAMPLES_PG_Param.label
    label: StringProperty(options={"HIDDEN"})
    # [feature] prop:EXAMPLES_PG_Param.optional
    optional: BoolProperty(options={"HIDDEN"})
    # [node] none: a field of the Examples form
    # [feature] prop:EXAMPLES_PG_Param.use_value
    use_value: BoolProperty(
        name="Set",
        description="Pass this value. Off leaves the parameter to the script, which picks its own",
    )
    # [feature] prop:EXAMPLES_PG_Param.int_value
    int_value: IntProperty()
    # [feature] prop:EXAMPLES_PG_Param.float_value
    float_value: FloatProperty(precision=4)
    # [feature] prop:EXAMPLES_PG_Param.bool_value
    bool_value: BoolProperty()
    # [feature] prop:EXAMPLES_PG_Param.str_value
    str_value: StringProperty()
    # [feature] prop:EXAMPLES_PG_Param.vec_value
    vec_value: FloatVectorProperty(size=3)


class EXAMPLES_PG_State(PropertyGroup):
    # [node] none: a field of the Examples form
    # [feature] prop:EXAMPLES_PG_State.example
    example: EnumProperty(
        name="Example",
        description="Example scene to populate",
        items=_example_items,
        update=_on_example_changed,
    )
    # [node] none: a field of the Examples form
    # [feature] prop:EXAMPLES_PG_State.target
    target: EnumProperty(
        name="Target",
        description="Which Blender scene receives the example",
        items=(
            ("NEW", "New Scene",
             "Populate a new Blender scene and switch to it, leaving the current scene untouched"),
            ("CURRENT", "Current Scene",
             "Clear this scene's solver setup and populate the example into it, "
             "as running the script from the Scripting workspace does"),
        ),
        default="NEW",
    )
    # [node] none: a field of the Examples form
    # [feature] prop:EXAMPLES_PG_State.setup
    setup: EnumProperty(
        name="Setup",
        description="Where the example's solver setup is edited afterwards",
        items=(
            ("PANELS", "Panels", "The sidebar panels hold the setup"),
            ("NODES", "Node Graph",
             "A Contact Solver node graph describes the setup, and Apply in the node editor writes its edits"),
        ),
        default="PANELS",
    )
    # [feature] prop:EXAMPLES_PG_State.params
    params: CollectionProperty(type=EXAMPLES_PG_Param)
    # Which example `params` was filled for.
    # [feature] prop:EXAMPLES_PG_State.loaded
    loaded: StringProperty(options={"HIDDEN"})


def get_state(context=None) -> EXAMPLES_PG_State:
    wm = (context or bpy.context).window_manager
    return wm.ppf_examples


def load_params(state: EXAMPLES_PG_State) -> None:
    """Fill ``state.params`` with the selected example's defaults."""
    state.params.clear()
    example = find_example(state.example)
    state.loaded = state.example
    if example is None:
        return
    for p in example.params:
        item = state.params.add()
        item.name = p.name
        item.kind = p.kind
        item.label = p.label
        item.optional = p.optional
        item.use_value = p.default is not None
        if p.default is None:
            continue
        if p.kind == catalog.INT:
            item.int_value = p.default
        elif p.kind == catalog.FLOAT:
            item.float_value = p.default
        elif p.kind == catalog.BOOL:
            item.bool_value = p.default
        elif p.kind == catalog.STR:
            item.str_value = p.default
        elif p.kind == catalog.VEC3:
            item.vec_value = p.default


def build_kwargs(state: EXAMPLES_PG_State) -> dict:
    """The keyword arguments the panel's fields stand for."""
    kwargs = {}
    for item in state.params:
        if item.optional and not item.use_value:
            kwargs[item.name] = None
        elif item.kind == catalog.INT:
            kwargs[item.name] = item.int_value
        elif item.kind == catalog.FLOAT:
            kwargs[item.name] = item.float_value
        elif item.kind == catalog.BOOL:
            kwargs[item.name] = item.bool_value
        elif item.kind == catalog.STR:
            kwargs[item.name] = item.str_value
        elif item.kind == catalog.VEC3:
            kwargs[item.name] = tuple(item.vec_value)
    return kwargs


def _load_module(example: catalog.Example):
    spec = importlib.util.spec_from_file_location(
        "ppf_example_" + example.key.replace("-", "_"), example.path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def populate_refusal() -> str:
    """Why Populate cannot run now, or "".

    Everything that refuses a mesh rewrite, and frames being brought onto the
    scene: the build clears the solver setup, which the engine refuses while a
    fetch or a running simulation applies frames, and the refusal then came
    after a scene had been created and removed again, as a raw error.
    """
    from ..mesh_ops.cleaning_ops import mesh_edit_refusal
    from .solver import frames_arriving_refusal

    return mesh_edit_refusal() or frames_arriving_refusal()


def build_refusal(example: catalog.Example, values: dict) -> str | None:
    """Why *values* (every parameter of *example*, by name) cannot be built,
    or None. Nothing is written, cleared or created to find out.

    The script's LIMITS and BUDGET first; then its own ``check(**values)``,
    when it defines one, which refuses what only two or more values together
    can ask for (a fabric with no yarn in it, a mode the solver has no name
    for) and that LIMITS cannot say value by value. Without this such a set
    stops the build part way, after the scene's solver setup is cleared."""
    refusal = catalog.limit_refusal(example, values)
    if refusal:
        return refusal
    # An object name past what Blender keeps is stored without its end, and
    # the script then looks the object up by the name it was given.
    name = values.get("object_name")
    if isinstance(name, str):
        longest = bpy.types.Object.bl_rna.properties["name"].length_max - 1
        if len(name.encode()) > longest:
            return f"object_name is longer than the {longest} bytes Blender keeps"
    try:
        check = getattr(_load_module(example), "check", None)
    except Exception as exc:
        return f"{example.title} cannot be loaded: {type(exc).__name__}: {exc}"
    if check is None:
        return None
    try:
        check(**values)
    except ValueError as exc:
        return str(exc)
    return None


def example_graph(title: str):
    """Hand the active scene's setup to a new node graph called *title*.

    The graph has to say all of it: a setting it left out would be one the
    artist cannot find in the graph, so that is an error."""
    from ..nodes.scene_graph import graph_from_scene
    from ..nodes.tree import scene_nodes

    made = scene_nodes().tree
    if made is not None:
        return made  # The script sets its scene up with a graph of its own.
    # Which solver and project run it is the panels' to say, as for any example.
    # Motion and captures the script recorded stay on the scene.
    tree, left = graph_from_scene(title, backend=False, recorded=False)
    if left:
        bpy.data.node_groups.remove(tree)
        raise RuntimeError(iface_("Not in the graph: {items}").format(items="; ".join(left)))
    return tree


def _unique_scene_name(base: str) -> str:
    if base not in bpy.data.scenes:
        return base
    n = 1
    while f"{base}.{n:03d}" in bpy.data.scenes:
        n += 1
    return f"{base}.{n:03d}"


def populate(context, state: EXAMPLES_PG_State) -> bpy.types.Scene:
    """Build the selected example with the parameters the panel shows.
    Returns the populated scene; raises on any failure, after removing a
    scene it created for the attempt."""
    example = find_example(state.example)
    if example is None:
        raise LookupError(f"no example named '{state.example}'")
    if state.loaded != state.example:
        load_params(state)
    return populate_example(context, example, build_kwargs(state), state.target, state.setup)


def populate_example(context, example: catalog.Example, kwargs: dict,
                     target: str, setup: str = "PANELS") -> bpy.types.Scene:
    """Build *example* with *kwargs*, into a new scene or the current one.

    What the Populate button and the MCP tool ``populate_example`` both run.
    *target* is ``"NEW"`` (a new scene, switched to) or ``"CURRENT"`` (this
    scene's solver setup is cleared first, as the script itself does).
    *setup* is ``"PANELS"``, or ``"NODES"`` to describe the setup with a node
    graph that manages it from then on (:func:`example_graph`). A
    parameter *kwargs* leaves out takes the script's own default. Returns the
    populated scene; raises on any failure, after removing a scene it created
    for the attempt.
    """
    from ..nodes.tree import scene_nodes
    from ..ops.api import solver
    from .state import carry_backend_settings

    if example.error:
        raise RuntimeError(iface_("{title}: {error}").format(
            title=example.title, error=example_error(example)))
    if target not in ("NEW", "CURRENT"):
        raise ValueError(f"target must be NEW or CURRENT, got {target!r}")
    if setup not in ("PANELS", "NODES"):
        raise ValueError(f"setup must be PANELS or NODES, got {setup!r}")
    values = {p.name: p.default for p in example.params}
    values.update(kwargs)
    refusal = build_refusal(example, values)
    if refusal:
        raise ValueError(refusal)
    # The build replaces objects and meshes by name and clears the solver
    # setup, which a bake, a capture, an encode, Render Animation or a
    # Resolve run is reading across timer ticks.
    refusal = populate_refusal()
    if refusal:
        raise RuntimeError(refusal)

    window = context.window or (
        context.window_manager.windows[0] if context.window_manager.windows else None)
    previous = window.scene if window is not None else context.scene
    if target == "NEW":
        scene = bpy.data.scenes.new(_unique_scene_name(example.title))
        carry_backend_settings(previous, scene)
    else:
        scene = context.scene
    try:
        if window is not None:
            window.scene = scene
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            module = _load_module(example)
            solver.clear()
            # A graph that managed this scene describes what was just cleared.
            # It stays in the file; the scene is no longer its to answer for.
            nodes = scene_nodes(scene)
            nodes.tree, nodes.record = None, "{}"
            module.build(**kwargs)
            if setup == "NODES":
                example_graph(example.title)
    except Exception:
        if target == "NEW":
            if window is not None:
                window.scene = previous
            bpy.data.scenes.remove(scene)
        raise
    return scene


# [node] action.populate_example
# [feature] op:examples.populate
@refuse_when_unavailable
class EXAMPLES_OT_Populate(Operator):
    """Populate a scene with the selected example and the parameters shown"""

    bl_idname = "examples.populate"
    bl_label = "Populate"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        refusal = populate_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    # A press asks first. The script writes into this .blend (it replaces any
    # data that carries its own names, in any scene), and Current Scene also
    # clears the scene's solver setup, so the artist confirms with what will
    # change in front of them and a way to save a copy first. A call from a
    # script runs `execute` directly and is not asked.
    def invoke(self, context, _event):
        state = get_state(context)
        example = find_example(state.example)
        if example is None:
            # [feature] msg:EXAMPLES_OT_Populate.no_example_selected
            self.report({"ERROR"}, iface_("No example selected"))
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(
            self, width=500, title=iface_("Populate '{example}'?").format(example=example.title),
            confirm_text=iface_("Populate"))

    def draw(self, context):
        state = get_state(context)
        example = find_example(state.example)
        layout = self.layout
        col = layout.column(align=True)
        if state.target == "NEW":
            name = _unique_scene_name(example.title) if example is not None else ""
            col.label(text=iface_("A new scene '{scene}' is created and shown.").format(scene=name),
                      icon="SCENE_DATA")
        else:
            col.label(text=iface_("Scene '{scene}' loses its solver setup: groups, pins and "
                                  "parameters reset.").format(scene=context.scene.name),
                      icon="ERROR")
            # [feature] hint:EXAMPLES_OT_Populate.the_example_is_then_built_into
            col.label(text="The example is then built into this scene.")
        # [feature] hint:EXAMPLES_OT_Populate.objects_and_meshes_with_the_example
        col.label(text="Objects and meshes with the example's names are replaced, in every scene.",
                  icon="INFO")

        layout.separator()
        col = layout.column(align=True)
        if not bpy.data.filepath:
            # [feature] hint:EXAMPLES_OT_Populate.this_file_has_never_been_saved
            col.label(text="This file has never been saved.", icon="ERROR")
        elif bpy.data.is_dirty:
            # [feature] hint:EXAMPLES_OT_Populate.this_file_has_unsaved_changes
            col.label(text="This file has unsaved changes.", icon="ERROR")
        # [feature] hint:EXAMPLES_OT_Populate.save_the_file_first_to_keep
        col.label(text="Save the file first to keep a copy of it as it is now.")
        layout.row().operator("wm.save_as_mainfile", text="Save As...", icon="FILE_TICK")

    def execute(self, context):
        state = get_state(context)
        try:
            scene = populate(context, state)
        except Exception as exc:
            self.report({"ERROR"}, f"{type(exc).__name__}: {exc}")
            return {"CANCELLED"}
        # [feature] msg:EXAMPLES_OT_Populate.populated_into_scene
        self.report(
            {"INFO"},
            iface_("Populated '{example}' into scene '{scene}'").format(
                example=find_example(state.example).title, scene=scene.name),
        )
        return {"FINISHED"}


# [node] action.list_examples
# [feature] op:examples.refresh
class EXAMPLES_OT_Refresh(Operator):
    """Read the example scripts again, picking up added or edited ones"""

    bl_idname = "examples.refresh"
    bl_label = "Refresh Examples"

    def execute(self, context):
        _load_catalog(force=True)
        state = get_state(context)
        if find_example(state.example) is None and _CATALOG:
            state.example = _CATALOG[0].key
        load_params(state)
        return {"FINISHED"}


# [node] none: resets the fields of the panel's form
# [feature] op:examples.reset_params
class EXAMPLES_OT_ResetParams(Operator):
    """Set every parameter back to the script's own default"""

    bl_idname = "examples.reset_params"
    bl_label = "Reset to Defaults"

    def execute(self, context):
        load_params(get_state(context))
        return {"FINISHED"}


_SYNC_PENDING = False


def _sync_params():
    # The selection can change without the enum's update callback (a fresh
    # window manager, a reload), and a panel's draw may not write properties,
    # so the fill is deferred to a timer.
    global _SYNC_PENDING
    _SYNC_PENDING = False
    state = get_state()
    if state.loaded != state.example:
        load_params(state)
    return None


def _draw_param(layout, item) -> None:
    row = layout.row(align=True)
    if item.optional:
        row.prop(item, "use_value", text="")
        sub = row.row(align=True)
        sub.active = item.use_value
        row = sub
    field = {
        catalog.INT: "int_value",
        catalog.FLOAT: "float_value",
        catalog.BOOL: "bool_value",
        catalog.STR: "str_value",
        catalog.VEC3: "vec_value",
    }.get(item.kind)
    if field is None:
        return
    if item.kind == catalog.VEC3:
        col = row.column(align=True)
        col.label(text=item.label, translate=False)
        col.row(align=True).prop(item, field, text="")
    else:
        row.prop(item, field, text=item.label, translate=False)


# [feature] panel:EXAMPLES_PT_Examples
class EXAMPLES_PT_Examples(Panel):
    bl_label = "Examples"
    bl_idname = "EXAMPLES_PT_Examples"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    # After Mesh Repair and before Visualization (100), as the tour lists them.
    bl_order = 90
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        global _SYNC_PENDING
        layout = self.layout
        if not _LOADED:
            if not bpy.app.timers.is_registered(_read_scripts_tick):
                _TO_READ[:] = catalog.script_paths()
                bpy.app.timers.register(
                    _read_scripts_tick, first_interval=0.0, persistent=True)
            # [feature] hint:EXAMPLES_PT_Examples.reading_the_example_scripts
            layout.label(text="Reading the example scripts...", icon="INFO")
            return
        state = get_state(context)
        examples = _load_catalog()

        row = layout.row(align=True)
        if not examples:
            # [feature] hint:EXAMPLES_PT_Examples.no_example_scripts_found
            row.label(text="No example scripts found", icon="ERROR")
            row.operator(EXAMPLES_OT_Refresh.bl_idname, text="", icon="FILE_REFRESH")
            return
        row.prop(state, "example", text="")
        row.operator(EXAMPLES_OT_Refresh.bl_idname, text="", icon="FILE_REFRESH")

        example = find_example(state.example)
        if example is None:
            return
        if state.loaded != state.example and not _SYNC_PENDING:
            _SYNC_PENDING = True
            # Persistent: one a file load dropped would leave _SYNC_PENDING
            # set, and the parameters never filled in again.
            bpy.app.timers.register(
                _sync_params, first_interval=0.0, persistent=True)

        width = max(20, int(context.region.width / (7.0 * ui_scale(context))))
        if example.description:
            col = layout.column(align=True)
            for line in textwrap.wrap(example.description.replace("``", ""), width, break_on_hyphens=False):
                col.label(text=line, translate=False)
        if example.error:
            layout.label(text=example_error(example), icon="ERROR", translate=False)
            return

        box = layout.box()
        header = box.row()
        header.label(text="Parameters")
        header.operator(EXAMPLES_OT_ResetParams.bl_idname, text="", icon="LOOP_BACK")
        col = box.column(align=True)
        for item in state.params:
            _draw_param(col, item)
        if example.skipped:
            box.label(
                text=iface_("Kept at the script's default: {names}").format(
                    names=", ".join(example.skipped)),
                icon="INFO",
            )

        layout.row().prop(state, "target", expand=True)
        layout.row().prop(state, "setup", expand=True)
        layout.operator(EXAMPLES_OT_Populate.bl_idname, icon="SCENE_DATA")


classes = (
    EXAMPLES_PG_Param,
    EXAMPLES_PG_State,
    EXAMPLES_OT_Populate,
    EXAMPLES_OT_Refresh,
    EXAMPLES_OT_ResetParams,
    EXAMPLES_PT_Examples,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.ppf_examples = PointerProperty(type=EXAMPLES_PG_State)


def unregister():
    global _LOADED, _SYNC_PENDING
    if bpy.app.timers.is_registered(_sync_params):
        bpy.app.timers.unregister(_sync_params)
    if bpy.app.timers.is_registered(_read_scripts_tick):
        bpy.app.timers.unregister(_read_scripts_tick)
    _TO_READ.clear()
    # The timer that would have cleared it is gone: left set, a re-enabled
    # add-on's draw never schedules the sync again.
    _SYNC_PENDING = False
    del bpy.types.WindowManager.ppf_examples
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    _CATALOG.clear()
    _ITEMS.clear()
    _LOADED = False
