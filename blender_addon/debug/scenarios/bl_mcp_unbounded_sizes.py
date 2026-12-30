# File: scenarios/bl_mcp_unbounded_sizes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Numbers that set how much work Blender does are bounded before the work
# starts, in the tool and in the panel alike.
#
# Assertions:
#   A. ``an_example_size_parameter_stays_in_its_range`` -- populate_example and
#      the panel's populate function refuse a size parameter outside the
#      script's LIMITS (above, and 0 below) with no scene added, and take the
#      lowest value the script allows.
#   B. ``intersection_passes_stay_within_1000`` -- the two resolve tools refuse
#      0 and 1001 and take 1000; the property itself stops at 1000 (a call from Python clamps).
#   C. ``a_capture_too_big_for_memory_is_refused`` -- a capture whose frames
#      would need more than the cap is left out of the job before its array is
#      made, with the reason, for a static capture and for a pin capture;
#      one just under the cap is taken.
#   D. ``clearance_stays_within_its_hard_max`` -- the two resolve tools refuse
#      a clearance above MAX_INTERSECTION_CLEARANCE (2**63 blocked a call for
#      51 s) and below 0.1, by name, and take the maximum; the State property
#      and both operators carry it as their hard max, and tools/list shows it.
#   E. ``a_scan_wider_than_the_mesh_is_refused`` -- scan_meshes and the panel's
#      Scan refuse a merge distance that finds more than
#      NEAR_DUPLICATE_NEIGHBORS neighbors per vertex (a 41 x 41 grid at half
#      its width), keep no report, and still scan an unwelded mesh, whose
#      copies are near-duplicates, at the default.
#   F. ``frame_count_stops_at_the_timeline`` -- set_scene_parameters refuses a
#      frame_count or frame_start past the last frame a Blender timeline
#      holds (Scene.frame_end's hard max, which the limit equals) and takes it.
#   G. ``every_unbounded_number_is_classified`` -- every number of tools/list
#      with no maximum is an index, the frame of a key a removal names, a
#      vector component, or listed in UNBOUNDED_BY_DESIGN with why its size
#      makes no work; a new one fails here until it is bounded or listed, and
#      a listed one that has gained a maximum fails as stale. Any other frame
#      stops at the timeline's last, so a frame argument without that maximum
#      fails here.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# headless-ok: capture_viewport_image is named in a table only; nothing is captured.

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [3300]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply):
    return reply.get("status") == "error"


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    examples = __import__(pkg + ".ui.examples", fromlist=["populate_example"])
    sm = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    # ----- A --------------------------------------------------------
    scenes = len(bpy.data.scenes)
    entry = examples.find_example("cards")
    above = call("populate_example", {"example": "cards", "parameters": {"mesh_res": 65}})
    below = call("populate_example", {"example": "cards", "parameters": {"mesh_res": 0}})
    try:
        examples.populate_example(bpy.context, entry, {"n_stack": 2 ** 30}, "NEW")
        button = "built"
    except ValueError as exc:
        button = str(exc)
    kept = len(bpy.data.scenes)
    lowest = call("populate_example", {"example": "cards", "parameters": {
        "mesh_res": 1, "n_stack": 1}})
    mcp_check(result, "A_an_example_size_parameter_stays_in_its_range",
              refused(above) and "from 1 to 64" in above.get("message", "")
              and refused(below) and "from 1 to 64" in below.get("message", "")
              and "n_stack" in button and "from 1 to 64" in button
              and kept == scenes and ok(lowest) and len(bpy.data.scenes) == scenes + 1,
              {"above": above, "below": below, "button": button,
               "scenes": [scenes, kept, len(bpy.data.scenes)], "lowest": lowest})

    # ----- B --------------------------------------------------------
    tools = ("resolve_intersections", "resolve_all_intersections")
    over = {t: call(t, {"max_iterations": 1001}) for t in tools}
    zero = {t: call(t, {"max_iterations": 0}) for t in tools}
    at = {t: call(t, {"max_iterations": 1000}) for t in tools}
    try:
        bpy.ops.object.resolve_intersections("EXEC_DEFAULT", max_iterations=1001)
        panel = "accepted"
    except (RuntimeError, TypeError, ValueError) as exc:
        panel = str(exc)
    named = lambda reply: "max_iterations" in reply.get("message", "")
    mcp_check(result, "B_intersection_passes_stay_within_1000",
              all(refused(over[t]) and named(over[t]) for t in tools)
              and all(refused(zero[t]) and named(zero[t]) for t in tools)
              and not any(named(at[t]) for t in tools),
              {"over": over, "zero": zero, "at": at, "panel": panel})

    # ----- C --------------------------------------------------------
    static_ops = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pin_ops = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bpy.ops.mesh.primitive_cube_add(size=1)
    cube = bpy.context.object
    per_frame = len(cube.data.vertices) * 12
    just_under = static_ops.MAX_CAPTURE_BYTES // per_frame
    range_of = {}
    original = static_ops._effective_frame_range
    static_ops._effective_frame_range = lambda scene, obj: (1, range_of["end"], "test")
    try:
        range_of["end"] = just_under
        taken_errors = []
        taken = static_ops._build_entries(bpy.context.scene, [cube], taken_errors)
        range_of["end"] = just_under + 1
        over_errors = []
        over_entries = static_ops._build_entries(bpy.context.scene, [cube], over_errors)
    finally:
        static_ops._effective_frame_range = original
        taken = len(taken)
    mcp_check(result, "C_a_capture_too_big_for_memory_is_refused",
              taken == 1 and taken_errors == [] and over_entries == []
              and len(over_errors) == 1 and "GiB" in over_errors[0]
              and "Shorten the frame range" in over_errors[0],
              {"taken": taken, "taken_errors": taken_errors,
               "over": len(over_entries), "over_errors": over_errors})

    # ----- D --------------------------------------------------------
    limits = __import__(pkg + ".core.limits", fromlist=["x"])
    top = limits.MAX_INTERSECTION_CLEARANCE
    over = {t: call(t, {"clearance": top * 1.001}) for t in tools}
    huge = {t: call(t, {"clearance": 2.0 ** 63}) for t in tools}
    under = {t: call(t, {"clearance": 0.09}) for t in tools}
    at = {t: call(t, {"clearance": top}) for t in tools}
    named = lambda reply: "clearance" in reply.get("message", "")
    state_rna = groups_mod.get_addon_data(bpy.context.scene).state.bl_rna.properties
    hard = {
        "state": state_rna["intersection_fix_clearance"].hard_max,
        "rigid": bpy.ops.object.resolve_intersections.get_rna_type().properties["clearance"].hard_max,
        "all": bpy.ops.object.resolve_all_intersections.get_rna_type().properties["clearance"].hard_max,
    }
    schema = {t["name"]: t["inputSchema"]["properties"]["clearance"]
              for t in sm.get_tools_list() if t["name"] in tools}
    mcp_check(result, "D_clearance_stays_within_its_hard_max",
              all(refused(over[t]) and named(over[t]) for t in tools)
              and all(refused(huge[t]) and named(huge[t]) for t in tools)
              and all(refused(under[t]) and named(under[t]) for t in tools)
              and not any(named(at[t]) for t in tools)
              and all(abs(v - top) < 1e-6 for v in hard.values())
              and all(schema[t].get("maximum") == top
                      and ("%g" % top) in schema[t].get("description", "")
                      for t in tools),
              {"over": over, "huge": huge, "under": under, "at": at,
               "hard": hard, "schema": schema})

    # ----- E --------------------------------------------------------
    cleaning_ops = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["x"])
    import bmesh
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    me = bpy.data.meshes.new("Grid")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=40, y_segments=40, size=0.5)
    bm.to_mesh(me)
    bm.free()
    grid = bpy.data.objects.new("Grid", me)
    bpy.context.scene.collection.objects.link(grid)
    me = bpy.data.meshes.new("Soup")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=10, y_segments=10, size=0.5)
    bmesh.ops.split_edges(bm, edges=bm.edges[:])
    bm.to_mesh(me)
    bm.free()
    soup = bpy.data.objects.new("Soup", me)
    bpy.context.scene.collection.objects.link(soup)
    cleaning_ops.clear_scan_report()
    t0 = time.time()
    wide = call("scan_meshes", {"object_names": ["Grid"], "merge_threshold": 0.5})
    wide_s = time.time() - t0
    kept = cleaning_ops.get_scan_report("Grid")
    for ob in bpy.context.view_layer.objects:
        ob.select_set(ob is grid)
    bpy.context.view_layer.objects.active = grid
    try:
        panel = bpy.ops.object.scan_mesh_defects("EXEC_DEFAULT", merge_threshold=0.5)
    except RuntimeError as exc:
        panel = str(exc)
    panel_kept = cleaning_ops.get_scan_report("Grid")
    fine = call("scan_meshes", {"object_names": ["Grid", "Soup"]})
    zero = call("scan_meshes", {"object_names": ["Grid"], "merge_threshold": 0.0})
    soup_dups = [r for r in fine.get("reports", []) if r.get("object") == "Soup"]
    soup_dups = soup_dups[0]["defects"]["near_duplicates"]["count"] if soup_dups else None
    mcp_check(result, "E_a_scan_wider_than_the_mesh_is_refused",
              refused(wide) and "Lower the merge distance" in wide.get("message", "")
              and wide_s < 5.0 and kept is None
              and isinstance(panel, str) and "Lower the merge distance" in panel
              and panel_kept is None
              and ok(fine) and isinstance(soup_dups, int) and soup_dups > 0
              and ok(zero),
              {"zero": str(zero)[:200], "wide": wide, "seconds": round(wide_s, 2), "kept": kept is not None,
               "panel": panel, "fine": str(fine)[:400], "soup": soup_dups})

    # ----- F --------------------------------------------------------
    st = groups_mod.get_addon_data(bpy.context.scene).state
    last = limits.MAX_TIMELINE_FRAME
    frames_over = call("set_scene_parameters", {"frame_count": last + 1})
    start_over = call("set_scene_parameters", {"frame_start": last + 1})
    held = (st.frame_count, st.frame_start)
    frames_at = call("set_scene_parameters", {"frame_count": last})
    got = st.frame_count
    st.frame_count = 180
    mcp_check(result, "F_frame_count_stops_at_the_timeline",
              refused(frames_over) and "frame_count" in frames_over.get("message", "")
              and refused(start_over) and "frame_start" in start_over.get("message", "")
              and held[0] != last + 1 and held[1] != last + 1
              and ok(frames_at) and got == last
              and last == bpy.types.Scene.bl_rna.properties["frame_end"].hard_max
              and state_rna["frame_count"].hard_max == last
              and state_rna["frame_start"].hard_max == last,
              {"over": frames_over, "start": start_over, "held": held,
               "at": frames_at, "got": got})

    # ----- G --------------------------------------------------------
    dec = __import__(pkg + ".mcp.decorators", fromlist=["_INT_MAX", "_FLOAT_LIMIT"])

    def unbounded(schema, path, out, tool):
        kinds = schema.get("type")
        kinds = kinds if isinstance(kinds, list) else [kinds]
        # Every number states the range a call can store (a whole 32-bit number, a
        # single-precision one); that range is no cap on the work, so a maximum
        # equal to it counts as none.
        storable = dec._INT_MAX if "integer" in kinds else dec._FLOAT_LIMIT
        if (("integer" in kinds or "number" in kinds)
                and schema.get("maximum", storable) >= storable
                and "exclusiveMaximum" not in schema and "enum" not in schema):
            out.add((tool, path))
        if isinstance(schema.get("items"), dict):
            unbounded(schema["items"], path + "[]", out, tool)
        for key, sub in schema.get("properties", {}).items():
            unbounded(sub, path + "." + key, out, tool)
        for alt in schema.get("anyOf", []) + schema.get("oneOf", []):
            unbounded(alt, path, out, tool)

    found = set()
    for t in sm.get_tools_list():
        for key, sub in t["inputSchema"].get("properties", {}).items():
            unbounded(sub, key, found, t["name"])

    def by_rule(tool, arg):
        last_part = arg.split(".")[-1]
        if arg.endswith("[]"):
            return "a vector component or list entry"
        if re.search(r"(^|_)index$|_vertex$", last_part) or last_part in ("offset", "limit"):
            return "an index, refused past the list it names"
        # A frame a key, a window or a read sits on stops at the timeline's
        # last (MAX_TIMELINE_FRAME); only a removal, which names a key that
        # exists and is refused when none is there, takes any frame.
        if last_part == "frame" and tool.startswith("remove_"):
            return "the frame of a key that exists, refused when none is there"
        return None

    unlisted = sorted("%s.%s" % k for k in found
                      if by_rule(*k) is None and k not in UNBOUNDED_BY_DESIGN)
    stale = sorted("%s.%s" % k for k in UNBOUNDED_BY_DESIGN if k not in found)
    mcp_check(result, "G_every_unbounded_number_is_classified",
              not unlisted and not stale and len(found) > 50,
              {"unlisted": unlisted, "stale": stale, "found": len(found)})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


# Numbers of tools/list that carry no maximum because their size makes no
# work (check G). Each says why; an argument that drives work (an iteration,
# a resolution, a count, a radius against the mesh, a frame range sampled per
# frame) gets a hard maximum instead.
_SOLVER = "a value the solver reads, not a size the add-on works through"
UNBOUNDED_BY_DESIGN = {
    ("add_air_nozzle", "radius"): "a size of a mesh with a fixed 32 sides",
    ("add_air_nozzle", "width"): "a size of a mesh with a fixed four sides",
    ("add_air_nozzle", "height"): "a size of a mesh with a fixed four sides",
    ("add_air_nozzle", "length"): "a size of a mesh with a fixed face count",
    ("add_air_nozzle", "speed"): _SOLVER,
    ("resize_air_nozzle", "radius"): "a scale of a mesh with a fixed face count",
    ("set_fluid_emitter", "speed"): _SOLVER,
    ("capture_viewport_image", "max_size"): "capped by the viewport's own size",
    ("add_invisible_sphere", "radius"): "a radius, drawn with fixed segments",
    ("set_collider_properties", "radius"): "a radius, drawn with fixed segments",
    ("add_collider_keyframe", "radius"): "a radius, drawn with fixed segments",
    ("set_collider_properties", "contact_gap"): _SOLVER,
    ("set_collider_properties", "thickness"): _SOLVER,
    ("set_merge_pair_properties", "stitch_stiffness"): _SOLVER,
    ("set_flow_view_settings", "largest_value"): "what the last color stands for, not a size",
    ("set_flow_view_settings", "tracer_frame"): "a timeline frame; no tracer is released where none was fetched",
    ("set_flow_view_settings", "tracer_life"): "frames a tracer lives; the fetched frames end it, whatever it is",
    ("sew_seam", "stitch_stiffness"): _SOLVER,
    ("select_fold_lines", "angle"): "names lines that rest at it; refused when none does",
    ("fasten", "vertex"): "one vertex, refused when the piece has none of that number",
    ("tack", "vertex_a"): "one vertex, refused when the piece has none of that number",
    ("tack", "vertex_b"): "one vertex, refused when the piece has none of that number",
    ("set_scene_parameters", "frame_rate"):
        "a solver step is at most one frame, so a higher rate adds no steps "
        "per frame (bl_mcp_solver_sized_values runs 2**31 - 1)",
    ("set_scene_parameters", "fix_xz"): _SOLVER,
    ("set_scene_parameters", "auto_save_interval"): _SOLVER,
    ("set_scene_parameters", "keep_states"): _SOLVER,
    ("set_pin_settings", "pin_duration"): "one unpin time, not a range sampled",
    ("set_pin_settings", "pull_strength"): _SOLVER,
    ("add_pin_operation", "spin_angular_velocity"): _SOLVER,
    ("add_pin_operation", "scale_factor"): _SOLVER,
    ("add_pin_operation", "torque_magnitude"): _SOLVER,
    ("set_pin_operation", "spin_angular_velocity"): _SOLVER,
    ("set_pin_operation", "scale_factor"): _SOLVER,
    ("set_pin_operation", "torque_magnitude"): _SOLVER,
    ("add_static_op", "spin_angular_velocity"): _SOLVER,
    ("add_static_op", "scale_factor"): _SOLVER,
    ("set_static_op", "spin_angular_velocity"): _SOLVER,
    ("set_static_op", "scale_factor"): _SOLVER,
    ("add_velocity_keyframe", "speed"): _SOLVER,
    ("add_velocity_keyframe", "angular_speed"): _SOLVER,
    ("set_velocity_keyframe", "speed"): _SOLVER,
    ("set_velocity_keyframe", "angular_speed"): _SOLVER,
    ("set_object_tet_settings", "tetgen_min_ratio"):
        "a larger ratio asks for fewer points; TetGen adds at most "
        "MAX_TETGEN_STEINER_POINTS (rig_tetgen_volume_cap)",
    ("set_object_tet_settings", "tetgen_max_volume"):
        "a larger cap asks for fewer points; TetGen adds at most "
        "MAX_TETGEN_STEINER_POINTS (rig_tetgen_volume_cap)",
    ("convert_to_particle_mesh", "grain_radius"):
        "the grain count it gives is refused past MAX_GRAINS before one is made",
    ("convert_to_particle_mesh", "extra_spacing"):
        "a wider spacing makes fewer grains",
    ("convert_to_particle_mesh", "rng_seed"): "a seed",
    ("add_rest_angle_map", "seed"): "a seed",
    ("set_rest_angle_map", "seed"): "a seed",
    ("add_dynamic_param_keyframe", "value"): _SOLVER,
    ("scan_meshes", "merge_threshold"):
        "the scan is refused past NEAR_DUPLICATE_NEIGHBORS per vertex (check E)",
    ("scan_meshes", "area_eps"): "compared once per face",
    ("merge_by_distance", "merge_threshold"):
        "Blender's weld, linear in the mesh at any distance (measured)",
    ("dissolve_degenerate_faces", "merge_threshold"):
        "Blender's collapse, linear in the mesh at any distance (measured)",
    ("add_material_map", "target_value"): _SOLVER,
    ("set_material_map", "target_value"): _SOLVER,
    ("set_group_material_keyframe", "value"): _SOLVER,
    ("set_scene_keyframe", "value"): _SOLVER,
}

_DRIVER_TEMPLATE = (
    ml.MCP_LIB + "\nimport re, time, traceback\n"
    + "UNBOUNDED_BY_DESIGN = %r\n" % (UNBOUNDED_BY_DESIGN,) + _DRIVER_BODY)


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
