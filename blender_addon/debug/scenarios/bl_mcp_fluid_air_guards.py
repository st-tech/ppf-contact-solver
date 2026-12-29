# File: scenarios/bl_mcp_fluid_air_guards.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools of the Fluid Simulator and its Flow View, on frames made
# without a solver. Every refusal is judged by the scene, not the reply.
#
#   A. a refused call writes nothing: a vector of another length or an unknown
#      choice beside a good setting, on a new emitter too.
#   B. an emitter's frames cannot end before they start, whichever of the two
#      the call gives.
#   C. a setting the panels do not draw is refused, the value it holds is taken
#      back, and the call that shows it may set it; a box to release tracers
#      from names an object.
#   D. get_fluid_grid follows the starting frame, the visibility and the group
#      type.
#   E. look_at_flow_slice refused while the view is turned leaves it turned; a
#      background Blender, which draws no view, refuses it.
#   F. set_viewport_preview picks the simulator Show Grid draws.
#   G. what the panels say is read back: the memory, the slice's place in
#      meters, the memory at Max Cells and an emitter that moves no air.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}

def imp(m):
    return __import__(pkg + m, fromlist=["x"])

try:
    registry = imp(".mcp.decorators").get_handler_registry()
    scene = bpy.context.scene
    state = imp(".models.groups").get_addon_data(scene).state

    def tool(tool_name, /, **args):
        return registry[tool_name]["func"](args)

    def status(tool_name, /, **args):
        return tool(tool_name, **args)["status"]

    for name, x in (("source", 0.0), ("ball", 1.0), ("late", -1.0)):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(x, 0.0, 0.0))
        bpy.context.active_object.name = name
    tool("add_fluid_sim", name="Air")
    tool("add_fluid_sim", name="Other")
    air = state.fluid_sims[0]

    # --- A
    before = air.cell_size, state.flow_view_show
    refused = [status("set_fluid_sim", name="Air", cell_size=0.05, wind=[1.0, 2.0]),
               status("set_fluid_emitter", fluid_sim="Air", object_name="source", velocity=[1.0, 0.0]),
               status("set_flow_view_settings", show=False, kind="BAD")]
    check("A_a_refused_call_writes_nothing",
          refused == ["error"] * 3 and (air.cell_size, state.flow_view_show) == before
          and len(air.emitters) == 0,
          {"refused": refused, "after": [air.cell_size, state.flow_view_show, len(air.emitters)]})

    # --- B
    new = status("set_fluid_emitter", fluid_sim="Air", object_name="late", use_frame_range=True, frame_start=90)
    none_made = len(air.emitters) == 0
    made = status("set_fluid_emitter", fluid_sim="Air", object_name="source", use_frame_range=True,
                  frame_start=10, frame_end=60)
    end = status("set_fluid_emitter", fluid_sim="Air", object_name="source", frame_end=10)
    start = status("set_fluid_emitter", fluid_sim="Air", object_name="source", frame_start=60)
    row = air.emitters[0]
    kept = row.frame_start, row.frame_end
    fine = status("set_fluid_emitter", fluid_sim="Air", object_name="source", frame_end=11)
    check("B_frames_cannot_end_before_they_start",
          (new, made, end, start, fine) == ("error", "success", "error", "error", "success")
          and none_made and kept == (10, 60) and row.frame_end == 11,
          {"replies": [new, made, end, start, fine], "kept": kept})

    # --- C
    hidden = [status("set_fluid_sim", name="Air", smallest_cell=0.01)]
    state.flow_view_kind = "STREAMLINES"
    hidden += [status("set_flow_view_settings", quantity="PRESSURE"),
               status("set_flow_view_settings", position=0.25),
               status("set_flow_view_settings", tracer_count=10),
               status("set_flow_view_settings", kind="TRACERS", tracer_frame=4)]
    held = air.smallest_cell, state.flow_view_quantity, state.flow_view_position, state.flow_view_kind
    same = [status("set_fluid_sim", name="Air", smallest_cell=held[0]),
            status("set_flow_view_settings", quantity=held[1], density=2.0),
            status("set_fluid_sim", name="Air", cell_from="TRIANGLE", smallest_cell=0.01),
            status("set_flow_view_settings", kind="SLICE", quantity="PRESSURE", position=0.25),
            status("set_flow_view_settings", show_grid=True, kind="STREAMLINES", position=0.5),
            status("set_flow_view_settings", kind="TRACERS", tracer_release="BOX", tracer_object="ball")]
    unknown = status("set_flow_view_settings", tracer_object="nothing")
    named = state.flow_tracer_object
    cleared = status("set_flow_view_settings", tracer_object="")
    check("C_a_hidden_setting_is_refused",
          hidden == ["error"] * 5 and held[1:] == ("SPEED", 0.5, "STREAMLINES")
          and abs(held[0] - 0.005) < 1e-6 and same == ["success"] * 6
          and (unknown, named, cleared, state.flow_tracer_object) == ("error", "ball", "success", ""),
          {"hidden": hidden, "held": held, "same": same, "box": [unknown, named, cleared]})
    tool("set_fluid_sim", name="Air", cell_from="VALUE")

    # --- D
    api = imp(".ops.api")
    api.solver.create_group("g", type="SOLID").add("ball")
    group = next(imp(".models.groups").iterate_active_object_groups(scene))
    imp(".models.fluid_sims").set_influence(group, "Air")
    tool("set_fluid_emitter", fluid_sim="Air", object_name="source", frame_start=10, frame_end=60)

    def cells():
        reply = tool("get_fluid_grid", name="Air")
        return reply.get("cells", reply.get("message"))

    def afresh():
        imp(".ui.dynamics.fluid_grid_preview")._forget()
        return cells()

    seen = {}
    cells()
    tool("set_scene_parameters", use_scene_frame_start=False, frame_start=20)
    seen["starting frame"] = cells(), afresh()
    ball = bpy.data.objects["ball"]
    ball.hide_viewport = True
    bpy.context.view_layer.update()
    seen["hidden"] = cells(), afresh()
    ball.hide_viewport = False
    bpy.context.view_layer.update()
    cells()
    group.object_type = "STATIC"
    seen["static"] = cells(), afresh()
    check("D_the_grid_is_of_the_scene_as_it_is",
          all(before == after for before, after in seen.values()), {"kept and afresh": seen})

    # --- E
    ff, fc, syn = imp(".core.fluid_frame"), imp(".core.fluid_cache"), imp(".debug.synthetic_fluid")
    origin = imp(".core.encoder").resolve_start_frame(state)
    fc.commit(fc.stage(fc.directory(), 1, 0, syn.session_toml(["Air"], 0.05),
                       ff.encode([syn.vortex_ring(ff, 0.1, cell=0.05, half_blocks=2)])))
    scene.frame_set(origin + 1)
    state.flow_view_show, state.flow_view_kind = True, "SLICE"
    picture = imp(".ui.dynamics.flow_picture")
    if bpy.app.background:
        # No view is drawn there: refused by name, and Blender lives on.
        turned = tool("look_at_flow_slice")
        check("E_a_refused_turn_leaves_the_view",
              turned["status"] == "error" and "3D view" in turned.get("message", ""),
              {"turned": turned})
    else:
        turned = tool("look_at_flow_slice")
        space = picture._view_area(bpy.context)
        looking = tuple(space.spaces.active.region_3d.view_rotation) if space else None
        state.flow_view_kind = "STREAMLINES"
        again = status("look_at_flow_slice")
        after = tuple(space.spaces.active.region_3d.view_rotation) if space else None
        still = picture.looks_at_slice(bpy.context)
        back = status("look_at_flow_slice", back=True)
        check("E_a_refused_turn_leaves_the_view",
              turned["status"] == "success" and again == "error" and still and looking == after
              and back == "success" and not picture.looks_at_slice(bpy.context),
              {"turned": turned, "again": again, "still": still, "back": back})

    # --- F
    state.fluid_grid_show = False
    picked = status("set_viewport_preview", fluid_sim="Air", show=True)
    report = tool("get_viewport_previews").get("fluid_grid")
    no = [status("set_viewport_preview", fluid_sim="Nope", show=True),
          status("set_viewport_preview", fluid_sim="Other")]
    check("F_the_picked_simulator",
          picked == "success" and state.fluid_sims_index == 0 and state.fluid_grid_show
          and report == {"show": True, "fluid_sim": "Air"} and no == ["error"] * 2
          and state.fluid_sims_index == 0,
          {"picked": picked, "report": report, "refused": no})

    # --- G
    state.flow_view_kind, state.flow_view_axis, state.flow_view_position = "SLICE", "Z", 0.25
    flow = imp(".ui.dynamics.overlay_geometry.flow_view")
    plane = flow.flow_arrays(scene, state)[0][0].plane
    entry = tool("get_flow_view_settings")["air"][0]
    grid = tool("get_fluid_grid", name="Air")
    idle = [tool("list_fluid_sims")["fluid_sims"][0]["emitters"][0].get("idle")]
    tool("set_fluid_emitter", fluid_sim="Air", object_name="source", velocity=[0.0, 0.0, 1.0])
    idle.append(tool("list_fluid_sims")["fluid_sims"][0]["emitters"][0].get("idle"))
    per_cell = imp(".core.fluid_grid").BYTES_PER_CELL
    check("G_what_the_panels_say_is_read_back",
          entry.get("slice_at") is not None and abs(entry["slice_at"] - plane) < 1e-5
          and entry["work"].get("memory_bytes") == entry["work"]["cells"] * per_cell
          and grid.get("memory_bytes_at_max_cells", 0) > grid["memory_bytes"] and idle == [True, False],
          {"plane": plane, "entry": entry, "grid": grid, "idle": idle})

    # --- H
    # What the slice cuts of the objects is drawn anew when the objects in the
    # air are others, whatever made them so.
    tool("set_scene_parameters", use_scene_frame_start=True)
    scene.frame_set(imp(".core.encoder").resolve_start_frame(state) + 1)
    state.flow_view_kind = "SLICE"

    def drawn():
        bpy.context.view_layer.update()
        rows = flow.objects_in_air(scene, state)
        return ([(k, len(v), [s.solid for s in v]) for k, v in rows.items()],
                flow.flow_objects_key(scene, state))

    def hide(on):
        ball.hide_viewport = on

    member = group.assigned_objects[0]
    missed, unseen = [], []
    before = drawn()
    for label, change in (
            ("no simulator", lambda: setattr(group, "fluid_sim", "")),
            ("picked again", lambda: setattr(group, "fluid_sim", "Air")),
            ("left out", lambda: setattr(member, "included", False)),
            ("included", lambda: setattr(member, "included", True)),
            ("hidden", lambda: hide(True)),
            ("shown", lambda: hide(False)),
            ("renamed", lambda: setattr(state.fluid_sims[0], "name", "Wind")),
            ("named back", lambda: setattr(state.fluid_sims[0], "name", "Air"))):
        change()
        after = drawn()
        if before[0] == after[0]:
            unseen.append(label)
        elif before[1] == after[1]:
            missed.append(label)
        before = after
    check("H_the_outlines_follow_the_objects_in_the_air",
          not missed and not unseen, {"kept": missed, "changed nothing": unseen})
except Exception as e:
    result["errors"].append(f"{type(e).__name__}: {e}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
