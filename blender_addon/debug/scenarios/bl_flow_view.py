# File: scenarios/bl_flow_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Flow View, fed with frames made without a solver, in a real Blender.
#
#   A. ``every_kind_hands_the_gpu_arrays`` -- each of the four drawings gives
#      batches inside the box of the air, and an unchanged view keeps its key.
#   B. ``a_skipped_frame_shows_the_earlier_one`` -- the timeline past a gap
#      draws the frame before it and the legend's note says so; before the
#      first frame nothing is drawn.
#   E. ``a_refetched_frame_is_not_served_stale`` -- a frame shown, then
#      fetched again with other air, shows the new air.
#   K. ``a_view_of_smoke_or_heat_opens_on_speed`` -- a scene saved with a
#      slice of what the air no longer has.
#   F. ``the_tools_read_and_write_it`` -- set_flow_view_settings lands in the
#      panel's settings, a range while automatic is refused, and the panel
#      draws in every state.
#   H. ``a_slice_shows_what_it_cuts`` -- a solid in the air is outlined and
#      filled where the slice cuts it, and followed as it moves, without the
#      air being read again; an object no simulator influences is not drawn.
#      Look at Slice and Save Flow Pictures say why they cannot run where
#      there is no window.
#   I. ``the_panel_tells_what_a_run_took`` -- iterations, residuals, cells and
#      time of the fetched frames, and a solve cut short even while closed.
#   G. ``clear_local_animation_removes_it`` -- the operator leaves no file
#      and no drawing.
#   N. ``a_frame_added_beside_rebuilds_nothing`` -- while frames arrive, the
#      drawing keeps its key until the frame shown, the box of the air or the
#      last color changes.
#   J. ``tracers_follow_the_frames``-- frames fetched without the surfaces
#      ask for one more fetch. With them the tracers are followed beside the
#      interface, those of a frame are the same after a jump, a released box is
#      read from an object that stays and refused from one that moves, and a
#      cleared run leaves none.
#
# headless-ok: the GPU calls are stood in for.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import dataclasses, os, traceback, types
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})

def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}

def imp(m):
    return __import__(pkg + m, fromlist=["x"])

try:
    ff, fc, syn = imp(".core.fluid_frame"), imp(".core.fluid_cache"), imp(".debug.synthetic_fluid")
    view = imp(".ui.dynamics.overlay_geometry.flow_view")
    panel = imp(".ui.dynamics.flow_view_panel")
    registry = imp(".mcp.decorators").get_handler_registry()
    scene = bpy.context.scene
    state = imp(".models.groups").get_addon_data(scene).state
    start = imp(".core.encoder").resolve_start_frame(state)
    scene.frame_start, scene.frame_end = start, start + 12
    toml = syn.session_toml(["Air"], 0.05)

    def ring(n):
        return syn.vortex_ring(ff, 0.1 * n, cell=0.05, half_blocks=2)

    def fetch(n, frame):
        staged = fc.stage(fc.directory(), n, 0, toml, ff.encode([frame]))
        fc.commit(staged)

    for n in (1, 2, 5):
        fetch(n, ring(n))
    ends = ff.solver_to_blender_axes(np.array([fc.extents()[0].lower, fc.extents()[0].upper]))
    low, high = ends.min(axis=0), ends.max(axis=0)

    # --- A
    handed = []
    saved = view.gpu, view.batch_for_shader
    view.gpu = types.SimpleNamespace(shader=types.SimpleNamespace(from_builtin=lambda name: None))
    view.batch_for_shader = lambda shader, kind, content, **kw: handed.append((kind, content)) or object()
    try:
        scene.frame_set(start + 2)
        seen, bad = {}, []
        for kind in ("STREAMLINES", "ARROWS", "SLICE", "CELLS"):
            state.flow_view_kind = kind
            handed.clear()
            drawing = view.build_flow_view(scene, state)
            seen[kind] = {"counts": drawing.counts, "error": drawing.error, "top": drawing.top}
            for _, content in handed:
                p = np.asarray(content["pos"])
                room = 0.05 * (high - low).max()
                if (p < low - room).any() or (p > high + room).any() or len(p) != len(content["color"]):
                    bad.append(kind)
            if drawing.error or not handed:
                bad.append(kind)
        key = view.flow_view_key(scene, state)
        same = key == view.flow_view_key(scene, state)
        scene.frame_set(start + 1)
        check("A_every_kind_hands_the_gpu_arrays",
              not bad and same and view.flow_view_key(scene, state) != key,
              {"seen": seen, "bad": bad, "same_key": same})
    finally:
        view.gpu, view.batch_for_shader = saved

    # --- B
    scene.frame_set(start + 4)
    note, shown = view.held_note(scene, state), fc.shown_frame(view.solver_frame(scene, state))
    scene.frame_set(start)
    before = view.flow_view_key(scene, state)
    scene.frame_set(start + 5)
    check("B_a_skipped_frame_shows_the_earlier_one",
          shown == 2 and str(start + 4) in note and str(start + 2) in note
          and before is None and view.held_note(scene, state) == "",
          {"note": note, "shown": shown, "before_first": before})
    # Past the run's last frame nothing is left to fetch, and the note must not
    # send the reader after it.
    scene.frame_set(start + 200)
    past = view.held_note(scene, state)
    scene.frame_set(start + 5)
    check("B_past_the_last_frame_the_note_asks_for_no_fetch",
          str(start + 200) in past and "fetch" not in past.lower(), {"note": past})

    # --- E
    scene.frame_set(start + 2)
    old_key, old = view.flow_view_key(scene, state), fc.load_frame(2)[0]
    fetch(2, ring(9))
    new = fc.load_frame(2)[0]
    check("E_a_refetched_frame_is_not_served_stale",
          view.flow_view_key(scene, state) != old_key and old.time != new.time
          and not np.array_equal(old.velocity, new.velocity),
          {"times": [old.time, new.time]})

    # --- K
    renames = imp(".core.compat.scene_renames")
    opened = {}
    for number in (2, 3):
        state["flow_view_quantity"] = number
        state.flow_view_auto_range = False
        moved = renames.migrate_retired_quantity(scene)
        opened[number] = (moved, state["flow_view_quantity"], state.flow_view_quantity,
                          state.flow_view_auto_range, renames.migrate_retired_quantity(scene))
    check("K_a_view_of_smoke_or_heat_opens_on_speed",
          [v[1:] for v in opened.values()] == [(1, "SPEED", True, "")] * 2
          and "Smoke" in opened[2][0] and "Heat" in opened[3][0], {"opened": opened})

    # --- F
    class Stub:
        def __getattr__(self, name):
            return lambda *a, **k: Stub()

    def tool(name, **args):
        return registry[name]["func"](args)

    def draw_panel():
        me = types.SimpleNamespace(layout=Stub())
        context = types.SimpleNamespace(
            scene=bpy.context.scene,
            preferences=types.SimpleNamespace(system=types.SimpleNamespace(ui_scale=1.0)),
            region=types.SimpleNamespace(width=280),
            area=None, window=None, window_manager=bpy.context.window_manager)
        panel.FLOWVIEW_PT_FlowView.draw(me, context)

    wrote = tool("set_flow_view_settings", kind="SLICE", quantity="PRESSURE", axis="Z", position=0.25,
                 auto_range=False, largest_value=60.0)
    read = tool("get_flow_view_settings")
    refused = tool("set_flow_view_settings", auto_range=True, largest_value=2.0)
    kept = state.flow_view_auto_range
    for kind in ("STREAMLINES", "ARROWS", "SLICE", "CELLS"):
        state.flow_view_kind = kind
        draw_panel()
    check("F_the_tools_read_and_write_it",
          wrote["status"] == "success" and read["settings"]["axis"] == "Z"
          and abs(state.flow_view_top - 60.0) < 1e-6 and read["settings"]["quantity"] == "PRESSURE"
          and read["fetched_frames"] == [start + n for n in (1, 2, 5)]
          and refused["status"] == "error" and kept is False,
          {"wrote": wrote, "read": read, "refused": refused})

    # --- H
    sims = imp(".models.fluid_sims")
    groups = imp(".models.groups")
    overlay = imp(".ui.dynamics.overlay")
    sims.add_sim(state, "Air")
    for name in ("ball", "beside"):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(0.1, 0.0, 0.0))
        bpy.context.active_object.name = name
        imp(".ops.api").solver.create_group(name, type="SOLID").add(name)
    for group in groups.iterate_active_object_groups(scene):
        if group.name == "ball":
            sims.set_influence(group, "Air")
    state.flow_view_kind, state.flow_view_axis = "SLICE", "Z"
    state.flow_view_position = float(-low[2] / (high[2] - low[2]))
    handed.clear()
    saved = view.gpu, view.batch_for_shader
    view.gpu = types.SimpleNamespace(shader=types.SimpleNamespace(from_builtin=lambda name: None))
    view.batch_for_shader = lambda shader, kind, content, **kw: handed.append((kind, content)) or object()
    try:
        def cut_now():
            handed.clear()
            made = view.build_flow_objects(scene, state)
            return made, {kind: np.asarray(content["pos"]) for kind, content in handed}

        bpy.context.view_layer.update()
        made, first = cut_now()
        keys = view.flow_view_key(scene, state), view.flow_objects_key(scene, state)
        bpy.data.objects["ball"].location.x += 0.3
        bpy.context.view_layer.update()
        overlay._object_update_epoch[0] += 1     # the handler's, when the event loop turns
        _, second = cut_now()
        after = view.flow_view_key(scene, state), view.flow_objects_key(scene, state)
    finally:
        view.gpu, view.batch_for_shader = saved
    outline = first["LINES"]
    round_ = np.linalg.norm(outline[:, :2] - (0.1, 0.0), axis=1)
    refusals = [tool("save_flow_pictures", animation=False)] if bpy.app.background else []
    check("H_a_slice_shows_what_it_cuts",
          len(made.insides[0]) == 1 and np.abs(outline[:, 2]).max() < 1e-5
          and abs(round_ - 0.2).max() < 0.01 and set(first) == {"LINES", "TRIS"}
          and abs((second["LINES"] - outline).mean(axis=0) - (0.3, 0.0, 0.0)).max() < 1e-5
          and keys[0] == after[0] and keys[1] != after[1]
          and all(r["status"] == "error" for r in refusals),
          {"segments": len(outline) // 2, "radius": [float(round_.min()), float(round_.max())],
           "same_air": keys[0] == after[0], "refusals": refusals})

    # --- I
    # What the solver did, as the frames tell it.
    class Words:
        def __init__(self, said):
            self.said = said

        def _sub(self, *args, **kw):
            return Words(self.said)

        box = row = column = split = _sub

        def label(self, text="", **kw):
            self.said.append(text)

        def prop(self, *args, **kw):
            pass

    worked = ff.Work(9, 200, 1e-5, 0.5, 2, 90, 0.05)
    fetch(6, dataclasses.replace(ring(6), work=worked))
    work_panel = imp(".ui.dynamics.fluid_sim_panel")
    said = {}
    for state.show_fluid_work in (False, True):
        work_panel._draw_work(Words(said.setdefault(state.show_fluid_work, [])), bpy.context, state)
    closed, opened = " ".join(said[False]), " ".join(said[True])
    air, = tool("get_flow_view_settings")["air"]
    check("I_the_panel_tells_what_a_run_took",
          "2 pressure solves stopped at the limit of 200 iterations" in closed and "46,080" not in closed
          and all(t in opened for t in ("9 in the last step, at most 200", "1.0e-05", "46,080", "50 ms"))
          and air["work"]["solves_cut_short"] == 2 and air["work"]["cells"] == 90 * 512,
          {"said": said, "air": air})

    # --- G
    # The button is offered for a solved object, so one is put in the scene.
    bpy.ops.mesh.primitive_plane_add()
    cloth = bpy.context.active_object
    imp(".ops.api").solver.create_group("cloth", type="SHELL").add(cloth.name)
    cloth.modifiers.new("ContactSolverCache", "MESH_CACHE")
    offered = bpy.ops.solver.clear_animation.poll()
    status = sorted(bpy.ops.solver.clear_animation()) if offered else []
    draw_panel()
    check("G_clear_local_animation_removes_it",
          status == ["FINISHED"] and fc.listing().frames == []
          and view.flow_view_key(scene, state) is None,
          {"offered": offered, "status": status, "left": os.listdir(fc.directory())})

    # --- J
    tracers, traces, fs = (imp(".ui.dynamics.flow_tracers"), imp(".core.fluid_traces"),
                           imp(".core.fluid_surface"))
    fetch(1, ring(1))
    state.flow_view_kind = "TRACERS"
    scene.frame_set(start + 1)
    old = view.build_flow_view(scene, state).error
    fc.clear_fluid_cache()
    # A sheet across the ring's way, and nothing at rest.
    square = np.array([[-0.2, 0.3, -0.2], [0.2, 0.3, -0.2], [0.2, 0.3, 0.2], [-0.2, 0.3, 0.2]])
    none = np.zeros((0, 3), np.int64)
    surfaces = fs.Surfaces(np.arange(4), np.array([[0, 1, 2], [0, 2, 3]]), np.zeros(2, np.int64),
                           np.zeros((0, 3)), none, np.zeros(0, np.int64))
    for n in range(1, 6):
        fc.commit(fc.stage(fc.directory(), n, 0, toml, ff.encode([ring(n)]), surfaces, square))
    state.flow_tracer_count, state.flow_tracer_life = 200, 4
    handed.clear()
    saved = tracers.gpu, tracers.batch_for_shader
    tracers.gpu = types.SimpleNamespace(shader=types.SimpleNamespace(from_builtin=lambda name: None))
    tracers.batch_for_shader = lambda shader, kind, content, **kw: handed.append((kind, content)) or object()
    try:
        def drawn_at(n):
            scene.frame_set(start + n)
            tracers.wanted(scene, state).wait()
            handed.clear()
            made = view.build_flow_view(scene, state)
            return made, {kind: np.asarray(content["pos"]) for kind, content in handed}

        made, first = drawn_at(5)
        key = view.flow_view_key(scene, state)
        drawn_at(2)
        _, again = drawn_at(5)
        row = tool("get_flow_view_settings")["tracers"]
        draw_panel()
        # From the box of an object.
        bpy.ops.object.empty_add(type="CUBE", location=(0.0, 0.0, -0.1))
        empty = bpy.context.active_object
        empty.empty_display_size = 0.1
        bpy.context.view_layer.update()
        unnamed = tool("set_flow_view_settings", tracer_release="BOX")
        missing = view.build_flow_view(scene, state).error
        boxed = tool("set_flow_view_settings", tracer_object=empty.name, tracer_steady=False,
                     tracer_frame=start + 1)
        _, box = drawn_at(1)
        empty.keyframe_insert("location", frame=1)
        animated = tool("get_flow_view_settings")["tracers"]["error"]
        fc.clear_fluid_cache()
        tracers._watch()
    finally:
        tracers.gpu, tracers.batch_for_shader = saved
    check("J_tracers_follow_the_frames",
          "once more" in old and not made.error and len(first["POINTS"]) > 100
          and all(np.array_equal(first[k], again[k]) for k in ("POINTS", "LINES"))
          and key[-1][1] == 4
          and row == {"frames_done": 5, "frames": 5, "going_on": False, "error": ""}
          and "Pick the object" in missing and boxed["status"] == "success"
          and np.abs(box["POINTS"] - (0.0, 0.0, -0.1)).max() <= 0.1 + 1e-6
          and "animated" in animated and traces.current() is None
          and view.flow_view_key(scene, state) is None,
          {"old": old, "error": made.error, "counts": made.counts, "row": row, "missing": missing,
           "animated": animated, "boxed": boxed, "in_box": len(box.get("POINTS", ()))})

    # --- L
    # A file that cannot be read is refused every time it is asked for.
    state.flow_view_kind = "SLICE"
    fetch(1, ring(1))
    with open(os.path.join(fc.directory(), "fluid_1.bin"), "r+b") as file:
        file.truncate(8)
    answers = []
    for _ in range(2):
        try:
            answers.append(sorted(fc.extents()))
        except ff.FluidFrameError as e:
            answers.append(str(e))
    check("L_an_unreadable_frame_is_refused_every_time",
          all(isinstance(a, str) for a in answers), answers)

    # --- M
    # Air that is still everywhere has no extent, so there is no slice.
    fc.clear_fluid_cache()
    fetch(1, ring(1).take(np.zeros(0, np.int64)))
    scene.frame_set(start + 1)
    picture = imp(".ui.dynamics.flow_picture")
    found = picture._view_area
    picture._view_area = lambda context: types.SimpleNamespace(spaces=types.SimpleNamespace(
        active=types.SimpleNamespace(as_pointer=lambda: 1)))
    try:
        offered = bpy.ops.flow.look_at_slice.poll()
    finally:
        picture._view_area = found
    check("M_still_air_has_no_slice_to_look_at", not offered, {"offered": offered})

    # --- N
    # A fetch adds frames one by one.
    fc.clear_fluid_cache()
    fetch(1, ring(1))
    state.flow_view_show, state.flow_view_auto_range = True, True

    def keys():
        return view.flow_view_key(scene, state), view.flow_objects_key(scene, state)

    held, same = keys(), []
    for n in (2, 3):
        fetch(n, ring(1))
        same.append(keys() == held)
    changed = []
    for n, air in (
            (4, syn.vortex_ring(ff, 0.1, cell=0.05, half_blocks=2, strength=12.0)),
            (5, syn.vortex_ring(ff, 0.1, cell=0.05, half_blocks=2, center=(1.0, 0.0, 0.0))),
            (1, ring(1))):
        fetch(n, air)
        now_keys = keys()
        changed.append(now_keys[0] != held[0])
        held = now_keys
    check("N_a_frame_added_beside_rebuilds_nothing",
          None not in held and all(same) and all(changed), {"same": same, "changed": changed})
    fc.clear_fluid_cache()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
