# File: scenarios/bl_mcp_authoring_writes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene authoring tools write what they report, and a refused call writes
# nothing. Every assertion reads Blender's own data, not the tool's reply.
#
# Assertions:
#   A. ``add_objects_takes_what_it_reports`` -- a hidden or unselectable
#      object refuses the whole call (the reply once listed it as added while
#      the group never held it); a visible one is added from Edit Mode and
#      the viewport selection stays as it was.
#   B. ``removed_objects_lose_their_cache`` -- both removal tools take the
#      playback modifier off, as the Remove button does, and remove_all takes
#      the object's merge pair with it.
#   C. ``refused_calls_write_nothing`` -- a tetrahedralizer, collider,
#      collider keyframe, dynamic parameter keyframe and force field call
#      that is refused leaves every value it named as it was.
#   D. ``settings_the_solver_never_gets_are_refused`` -- velocity keyframes
#      and collision windows on a STATIC group, a spin on a ROD group and a
#      tetrahedralizer value on a SHELL group are refused; their accepted
#      counterparts (a ROD velocity with no spin, clearing a tet override,
#      switching windows off on STATIC) go through.
#   E. ``releasing_a_hinge_keeps_its_axle``.
#   F. ``a_disabled_map_row_can_be_edited`` -- a row as the panel's Add
#      button leaves it takes enabled=false, and is still refused enabled
#      while it names no source.
#   G. ``scene_keyframes_round_trip`` -- set/list/remove_scene_keyframe write
#      the F-curves the encoder samples; a value out of range, the wrong value
#      kind, gravity under Take Gravity from Scene and a missing key are
#      refused.
#   H. ``a_keyframed_setting_is_not_overwritten`` -- set_scene_parameters and
#      the keyframe list refuse a setting the timeline drives.
#   I. ``static_ops_warn_about_object_keyframes``.
#   J. ``force_field_script_is_created_and_read_back`` -- new_script makes the
#      template Text, and get_force_field_settings returns its source and the
#      pickers' choices.
#   K. ``a_zero_wall_normal_is_refused``.
#   L. ``a_vertex_group_is_replaced_only_when_asked`` -- replace=true gives an
#      existing group exactly the new vertices and restates the hash of the
#      pin naming it; without it, and for a name that does not exist, the call
#      is refused.
#   N. ``pin_vertices_are_readable_and_selectable`` -- get_object_vertices
#      returns the members, positions and centroid of a vertex group and of
#      the Edit Mode selection; select_pin_vertices changes that selection
#      and is refused outside Edit Mode.
#   O. ``an_assigned_object_is_renamed`` -- the group and pin follow, a taken
#      or empty name is refused, and a merge pair's refusal line and a
#      missing pin are readable.
#   P. ``a_profile_past_a_limit_writes_nothing`` -- load_profile on an entry
#      holding one value past its limit changes no setting, and the corrected
#      entry loads.
#   Q. ``arguments_no_setting_can_hold_are_refused`` -- NaN, Infinity and a
#      number past single precision, alone or inside a vector; a string where
#      a list of names is asked; an unknown object name; an empty or fruitless
#      add; a negative scan threshold.
#   R. ``pin_coverage_is_checked_on_request`` -- refresh_full_pin_state stores
#      the answer for a partial and a full pin, and is refused off SOLID; a
#      curve pin given new indices restates its hash.
#   M. ``panel_status_lines_are_readable`` -- a zero lock axis, an allowance
#      listing nothing and an unset bending reference come back as the notes
#      the panel draws, and are gone once fixed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's in-process MCP server and never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [1300]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply):
    return reply.get("status") == "error"


def unreadable(name, args):
    # NaN and Infinity are not JSON, so such a request is refused as a whole,
    # before any tool sees it.
    _rid[0] += 1
    envelope, _raw = mcp_call(pkg, url, "tools/call",
                              {"name": name, "arguments": args},
                              request_id=_rid[0])
    code = envelope.get("error", {}).get("code")
    return {"status": "error" if code == -32700 else "accepted",
            "message": repr(envelope)[:200]}


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    def grid(name, x):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                        size=1, location=(x, 0, 0))
        bpy.context.object.name = name
        return bpy.context.object

    def cube(name, x):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
        bpy.context.object.name = name
        return bpy.context.object

    for i, name in enumerate(("Shown", "Hidden", "Locked", "Other")):
        grid(name, 3 * i)
    cube("Solid", 20)
    cube("Rigid", 23)
    cube("Wall", 26)
    grid("Strand", 29)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    scene = bpy.context.scene
    state = scene.zozo_contact_solver.state
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_active_group_by_uuid"])

    def rna(uuid):
        return groups_mod.get_active_group_by_uuid(scene, uuid)

    def names(uuid):
        return [a.name for a in rna(uuid).assigned_objects]

    def make(kind, *objects):
        uuid = call("create_group", {"type": kind})["group_uuid"]
        if objects:
            call("add_objects_to_group", {"group_uuid": uuid, "object_names": list(objects)})
        return uuid

    shell = make("SHELL")
    solid = make("SOLID", "Solid")
    pdrd = make("PDRD", "Rigid")
    static = make("STATIC", "Wall")
    rod = make("ROD", "Strand")

    # ----- A --------------------------------------------------------
    hidden = bpy.data.objects["Hidden"]
    locked = bpy.data.objects["Locked"]
    hidden.hide_set(True)
    locked.hide_select = True
    a_hidden = call("add_objects_to_group",
                    {"group_uuid": shell, "object_names": ["Shown", "Hidden"]})
    a_locked = call("add_objects_to_group",
                    {"group_uuid": shell, "object_names": ["Locked"]})
    held_after_refusals = names(shell)
    bpy.ops.object.select_all(action="DESELECT")
    other = bpy.data.objects["Other"]
    other.select_set(True)
    bpy.context.view_layer.objects.active = other
    bpy.ops.object.mode_set(mode="EDIT")
    a_edit = call("add_objects_to_group",
                  {"group_uuid": shell, "object_names": ["Shown"]})
    bpy.ops.object.mode_set(mode="OBJECT")
    selected = sorted(o.name for o in bpy.context.selected_objects)
    mcp_check(result, "A_add_objects_takes_what_it_reports",
              refused(a_hidden) and refused(a_locked) and held_after_refusals == []
              and ok(a_edit) and names(shell) == ["Shown"] and selected == ["Other"],
              {"hidden": a_hidden.get("message"), "locked": a_locked.get("message"),
               "held": held_after_refusals, "edit": a_edit.get("message"),
               "after": names(shell), "selected": selected})
    hidden.hide_set(False)
    locked.hide_select = False

    # ----- B --------------------------------------------------------
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Hidden"]})
    call("add_merge_pair", {"object_a": "Hidden", "object_b": "Solid"})
    pairs_before = len(state.merge_pairs)
    for name in ("Shown", "Hidden"):
        bpy.data.objects[name].modifiers.new("ContactSolverCache", "MESH_CACHE")
    one = call("remove_object_from_group", {"group_uuid": shell, "object_name": "Shown"})
    one_mods = [m.name for m in bpy.data.objects["Shown"].modifiers]
    every = call("remove_all_objects_from_group", {"group_uuid": shell})
    all_mods = [m.name for m in bpy.data.objects["Hidden"].modifiers]
    mcp_check(result, "B_removed_objects_lose_their_cache",
              ok(one) and ok(every) and one_mods == [] and all_mods == []
              and names(shell) == [] and pairs_before == 1 and len(state.merge_pairs) == 0,
              {"one": one_mods, "all": all_mods, "pairs_before": pairs_before,
               "pairs_after": len(state.merge_pairs)})
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Shown"]})

    # ----- C --------------------------------------------------------
    tet_item = rna(solid).assigned_objects[0]
    c_tet = call("set_object_tet_settings",
                 {"group_uuid": solid, "object_name": "Solid",
                  "tet_backend": "TETGEN", "clear_overrides": ["bogus"]})
    call("add_invisible_wall", {"position": [0, 0, -2], "normal": [0, 0, 1]})
    wall = state.invisible_colliders[0]
    wall_name = wall.name
    c_props = call("set_collider_properties",
                   {"index": 0, "name": "Renamed", "position": [1, 2]})
    c_radius = call("add_collider_keyframe", {"index": 0, "frame": 10, "radius": 1.0})
    c_pos = call("add_collider_keyframe", {"index": 0, "frame": 11, "position": [1, 2]})
    call("add_dynamic_param", {"param_type": "GRAVITY"})
    c_stray = call("add_dynamic_param_keyframe",
                   {"param_type": "GRAVITY", "frame": 10, "value": 3.0})
    c_short = call("add_dynamic_param_keyframe",
                   {"param_type": "GRAVITY", "frame": 12, "gravity": [1, 2]})
    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])

    def rows(param_type):
        return schedule.keyframes(bpy.context.scene, state, param_type)

    gravity_keys = len(rows("GRAVITY"))
    call("remove_dynamic_param", {"param_type": "GRAVITY"})
    c_ff = call("set_force_field_settings",
                {"collection": bpy.data.collections[0].name,
                 "script_text": "no such text"})
    # A wind keyframe takes the scene's wind for the part it leaves out.
    call("set_scene_parameters", {"wind_direction": [1, 0, 0], "wind_strength": 7.0})
    call("add_dynamic_param", {"param_type": "WIND"})
    c_wind = call("add_dynamic_param_keyframe", {"param_type": "WIND", "frame": 10})
    wind_kf = rows("WIND")[1]
    wind_seed = [wind_kf["wind_direction"], wind_kf["wind_strength"]]
    call("remove_dynamic_param", {"param_type": "WIND"})
    mcp_check(result, "C_refused_calls_write_nothing",
              refused(c_tet) and tet_item.tet_backend == "FTETWILD"
              and refused(c_props) and wall.name == wall_name
              and refused(c_radius) and refused(c_pos) and len(wall.keyframes) == 1
              and refused(c_stray) and refused(c_short) and gravity_keys == 1
              and refused(c_ff) and state.force_field_collection is None
              and ok(c_wind) and wind_seed == [[1.0, 0.0, 0.0], 7.0],
              {"tet": tet_item.tet_backend, "wall": wall.name,
               "wall_keys": len(wall.keyframes), "gravity_keys": gravity_keys,
               "ff": c_ff.get("message"), "wind": wind_seed})

    # ----- D --------------------------------------------------------
    d_vel = call("add_velocity_keyframe",
                 {"group_uuid": static, "object_name": "Wall", "frame": 10,
                  "direction": [1, 0, 0], "speed": 1.0})
    d_win = call("add_collision_window",
                 {"group_uuid": static, "object_name": "Wall",
                  "frame_start": 1, "frame_end": 10})
    d_use = call("set_use_collision_windows", {"group_uuid": static, "enable": True})
    d_off = call("set_use_collision_windows", {"group_uuid": static, "enable": False})
    d_spin = call("add_velocity_keyframe",
                  {"group_uuid": rod, "object_name": "Strand", "frame": 10,
                   "direction": [1, 0, 0], "speed": 1.0, "angular_speed": 90.0})
    d_rod = call("add_velocity_keyframe",
                 {"group_uuid": rod, "object_name": "Strand", "frame": 10,
                  "direction": [1, 0, 0], "speed": 1.0, "angular_speed": 0.0,
                  "enable_angular": False})
    d_spin_set = call("set_velocity_keyframe",
                      {"group_uuid": rod, "object_name": "Strand", "index": 0,
                       "enable_angular": True})
    d_tet = call("set_object_tet_settings",
                 {"group_uuid": shell, "object_name": "Shown", "tet_backend": "TETGEN"})
    d_clear = call("set_object_tet_settings",
                   {"group_uuid": shell, "object_name": "Shown",
                    "clear_overrides": ["ftetwild_epsilon"]})
    rod_keys = rna(rod).assigned_objects[0].velocity_keyframes
    wall_item = rna(static).assigned_objects[0]
    mcp_check(result, "D_settings_the_solver_never_gets_are_refused",
              refused(d_vel) and refused(d_win) and refused(d_use) and ok(d_off)
              and len(wall_item.velocity_keyframes) == 0
              and len(wall_item.collision_windows) == 0
              and not rna(static).use_collision_windows
              and refused(d_spin) and ok(d_rod) and refused(d_spin_set)
              and len(rod_keys) == 1 and not rod_keys[0].enable_angular
              and refused(d_tet) and ok(d_clear)
              and rna(shell).assigned_objects[0].tet_backend == "FTETWILD",
              {"vel": d_vel.get("message"), "spin": d_spin.get("message"),
               "rod": d_rod.get("message"), "tet": d_tet.get("message")})

    # ----- E --------------------------------------------------------
    call("set_pdrd_hinge", {"group_uuid": pdrd, "object_name": "Rigid", "pca_axis": 0})
    released = call("set_pdrd_hinge",
                    {"group_uuid": pdrd, "object_name": "Rigid", "enable": False})
    item = rna(pdrd).assigned_objects[0]
    mcp_check(result, "E_releasing_a_hinge_keeps_its_axle",
              ok(released) and item.pdrd_hinge_axis == "0" and not item.pdrd_hinge_enable
              and released.get("pdrd_hinge_axis") == "0",
              {"axis": item.pdrd_hinge_axis, "reply": released})

    # ----- F --------------------------------------------------------
    slot = groups_mod.get_group_slot_index(scene, shell)
    bpy.ops.object.ppf_add_material_map(slot=slot)
    f_off = call("set_material_map", {"group_uuid": shell, "index": 0, "enabled": False})
    row = rna(shell).material_maps[0]
    off_state = row.enabled
    f_on = call("set_material_map", {"group_uuid": shell, "index": 0, "enabled": True})
    mcp_check(result, "F_a_disabled_map_row_can_be_edited",
              ok(f_off) and off_state is False and refused(f_on) and not row.enabled,
              {"off": f_off.get("message"), "on": f_on.get("message")})

    # ----- G --------------------------------------------------------
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])

    def curve_keys(prop):
        path = "zozo_contact_solver.state." + prop
        return {c.array_index: [(round(p.co[0]), round(p.co[1], 4)) for p in c.keyframe_points]
                for c in utils.get_id_fcurves(scene) if c.data_path == path}

    g1 = call("set_scene_keyframe", {"setting": "gravity", "frame": 1, "vector": [0, 0, -9.8]})
    g2 = call("set_scene_keyframe", {"setting": "gravity", "frame": 20, "vector": [0, 0, 0]})
    g3 = call("set_scene_keyframe", {"setting": "wind_strength", "frame": 5, "value": 0.0})
    listed = call("list_scene_keyframes")
    keys = curve_keys("gravity_3d")
    bad_range = call("set_scene_keyframe", {"setting": "air_density", "frame": 5, "value": 5.0})
    bad_kind = call("set_scene_keyframe", {"setting": "gravity", "frame": 5, "value": 1.0})
    bad_name = call("set_scene_keyframe", {"setting": "frame_count", "frame": 5, "value": 1.0})
    state.use_scene_gravity = True
    bad_scene = call("set_scene_keyframe", {"setting": "gravity", "frame": 7, "vector": [0, 0, 1]})
    state.use_scene_gravity = False
    removed = call("remove_scene_keyframe", {"setting": "wind_strength", "frame": 5})
    missing = call("remove_scene_keyframe", {"setting": "wind_strength", "frame": 5})
    mcp_check(result, "G_scene_keyframes_round_trip",
              ok(g1) and ok(g2) and ok(g3)
              and keys.get(2) == [(1, -9.8), (20, 0.0)]
              and [k["frame"] for k in listed["keyframes"].get("gravity", [])] == [1.0, 20.0]
              and "step_size" in listed["keyframable"]
              and refused(bad_range) and not curve_keys("air_density")
              and refused(bad_kind) and refused(bad_name) and refused(bad_scene)
              and curve_keys("gravity_3d") == keys
              and ok(removed) and not curve_keys("wind_strength") and refused(missing),
              {"keys": keys, "listed": listed.get("keyframes"),
               "range": bad_range.get("message"), "scene": bad_scene.get("message")})

    # ----- H --------------------------------------------------------
    air_before = state.air_friction
    h_set = call("set_scene_parameters", {"gravity": [0, 0, -1], "air_friction": 0.7})
    h_add = call("add_dynamic_param", {"param_type": "GRAVITY"})
    h_keyed = call("get_scene_parameters")["keyframed"]
    h_free = call("set_scene_parameters", {"air_friction": 0.7})
    call("add_dynamic_param", {"param_type": "AIR_DENSITY"})
    call("add_dynamic_param_keyframe", {"param_type": "AIR_DENSITY", "frame": 10, "value": 0.002})
    h_shadow = call("set_scene_keyframe", {"setting": "air_density", "frame": 5, "value": 0.002})
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    try:
        api.param.dyn("gravity").time(30).change((0.0, 0.0, 1.0))
        h_api = None
    except ValueError as exc:
        h_api = str(exc)
    api.param.dyn("gravity").clear()
    mcp_check(result, "H_a_keyframed_setting_is_not_overwritten",
              refused(h_set) and refused(h_add) and h_keyed == ["gravity"]
              and abs(air_before - 0.7) > 1e-3 and ok(h_free)
              and abs(state.air_friction - 0.7) < 1e-6
              # The schedule tools and set_scene_keyframe edit one curve.
              and ok(h_shadow) and [k["frame"] for k in rows("AIR_DENSITY")] == [1, 5, 10]
              and len(state.dyn_params) == 0 and h_api is None,
              {"set": h_set.get("message"), "add": h_add.get("message"),
               "keyed": h_keyed, "shadow": h_shadow.get("message")})

    # ----- I --------------------------------------------------------
    plain = call("add_static_op",
                 {"group_uuid": static, "object_name": "Wall", "op_type": "MOVE_BY"})
    bpy.data.objects["Wall"].keyframe_insert("location", frame=1)
    warned = call("list_static_ops", {"group_uuid": static, "object_name": "Wall"})
    mcp_check(result, "I_static_ops_warn_about_object_keyframes",
              ok(plain) and plain.get("warnings") == []
              and len(warned.get("warnings") or []) == 1,
              {"plain": plain.get("warnings"), "warned": warned.get("warnings")})

    # ----- J --------------------------------------------------------
    both = call("set_force_field_settings", {"new_script": True, "script_text": ""})
    made = call("set_force_field_settings", {"new_script": True})
    info = call("get_force_field_settings")
    text = state.force_field_script
    mcp_check(result, "J_force_field_script_is_created_and_read_back",
              refused(both) and ok(made) and text is not None
              and "def eval(x, y, z, t)" in text.as_string()
              and info["settings"]["script_source"] == text.as_string()
              and text.name in info["available_texts"]
              and info.get("check_unavailable_reason")
              and info.get("preview_errors") == [],
              {"made": made, "texts": info.get("available_texts")})

    # ----- K --------------------------------------------------------
    count = len(state.invisible_colliders)
    k_add = call("add_invisible_wall", {"position": [0, 0, 0], "normal": [0, 0, 0]})
    k_set = call("set_collider_properties", {"index": 0, "normal": [0, 0, 0]})
    mcp_check(result, "K_a_zero_wall_normal_is_refused",
              refused(k_add) and refused(k_set)
              and len(state.invisible_colliders) == count
              and list(state.invisible_colliders[0].normal) == [0.0, 0.0, 1.0],
              {"add": k_add.get("message"), "set": k_set.get("message")})

    # ----- L --------------------------------------------------------
    shown = bpy.data.objects["Shown"]
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["compute_vg_hash"])

    def members(name):
        index = shown.vertex_groups[name].index
        return [v.index for v in shown.data.vertices
                if any(g.group == index for g in v.groups)]

    call("create_vertex_group", {"object_name": "Shown", "name": "hold", "indices": [0, 1]})
    call("add_pin_vertex_group",
         {"group_uuid": shell, "vertex_group_identifier": "Shown::hold"})
    first_hash = rna(shell).pin_vertex_groups[0].vg_hash
    plain = call("create_vertex_group",
                 {"object_name": "Shown", "name": "hold", "indices": [2]})
    absent = call("create_vertex_group",
                  {"object_name": "Shown", "name": "none", "indices": [2], "replace": True})
    kept = members("hold")
    swapped = call("create_vertex_group",
                   {"object_name": "Shown", "name": "hold", "indices": [2, 3],
                    "replace": True})
    new_hash = rna(shell).pin_vertex_groups[0].vg_hash
    mcp_check(result, "L_a_vertex_group_is_replaced_only_when_asked",
              refused(plain) and refused(absent) and kept == [0, 1]
              and "none" not in shown.vertex_groups
              and ok(swapped) and members("hold") == [2, 3]
              and new_hash != first_hash
              and new_hash == str(registry.compute_vg_hash(shown, "hold")),
              {"kept": kept, "after": members("hold"), "plain": plain.get("message")})

    # ----- N --------------------------------------------------------
    import bmesh

    world = [list(shown.matrix_world @ v.co) for v in shown.data.vertices]
    held = call("get_object_vertices", {"object_name": "Shown", "vertex_group": "hold"})
    none_listed = call("get_object_vertices", {"object_name": "Shown", "limit": 0})
    beyond = call("get_object_vertices", {"object_name": "Shown", "indices": [999]})
    not_edit = call("get_object_vertices", {"object_name": "Shown", "selected": True})
    pin_args = {"group_uuid": shell, "vertex_group_identifier": "Shown::hold"}
    outside = call("select_pin_vertices", pin_args)
    bpy.ops.object.select_all(action="DESELECT")
    shown.select_set(True)
    bpy.context.view_layer.objects.active = shown
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    picked = call("select_pin_vertices", pin_args)
    chosen = [i for i, v in enumerate(bmesh.from_edit_mesh(shown.data).verts) if v.select]
    read = call("get_object_vertices", {"object_name": "Shown", "selected": True})
    dropped = call("select_pin_vertices", dict(pin_args, select=False))
    left = [v for v in bmesh.from_edit_mesh(shown.data).verts if v.select]
    bpy.ops.object.mode_set(mode="OBJECT")
    middle = [(world[2][k] + world[3][k]) / 2 for k in range(3)]
    mcp_check(result, "N_pin_vertices_are_readable_and_selectable",
              [v["index"] for v in held["vertices"]] == [2, 3]
              and all(abs(held["centroid"][k] - middle[k]) < 1e-5 for k in range(3))
              and none_listed["vertices"] == [] and none_listed["count"] == len(world)
              and refused(beyond) and refused(not_edit) and refused(outside)
              and ok(picked) and chosen == [2, 3]
              and [v["index"] for v in read["vertices"]] == [2, 3]
              and ok(dropped) and left == [],
              {"held": held, "chosen": chosen, "outside": outside.get("message")})

    # ----- M --------------------------------------------------------
    def texts(rows):
        return [(n["level"], n["text"]) for n in rows]

    def object_notes():
        return texts(call("get_group_objects", {"group_uuid": shell})["objects"][0]["notes"])

    clean = object_notes()
    item = rna(shell).assigned_objects[0]
    item.lock_translation_enable = True
    item.lock_translation_axis = (0.0, 0.0, 0.0)
    rna(shell).bend_rest_angle_source = "FROM_REFERENCE"
    rna(shell).allow_self_intersection = True
    rna(shell).allow_self_intersection_all_objects = False
    flagged = object_notes()
    group_rows = texts(call("get_group_material_properties", {"group_uuid": shell})["notes"])
    item.lock_translation_enable = False
    rna(shell).bend_rest_angle_source = "FLAT"
    rna(shell).allow_self_intersection = False
    cleared = object_notes()
    pin_rows = call("list_pins", {"group_uuid": shell})["pins"][0]["notes"]
    mcp_check(result, "M_panel_status_lines_are_readable",
              clean == [] and cleared == [] and pin_rows == []
              and ("error", "Axis is zero; scene build will fail until it is non-zero") in flagged
              and ("error", "No reference set: Transfer refuses this object") in flagged
              and ("error", "No objects listed; this allowance covers none") in group_rows,
              {"object": flagged, "group": group_rows})

    # ----- O --------------------------------------------------------
    taken = call("rename_group_object",
                 {"group_uuid": shell, "object_name": "Shown", "new_name": "Solid"})
    empty = call("rename_group_object",
                 {"group_uuid": shell, "object_name": "Shown", "new_name": " "})
    renamed = call("rename_group_object",
                   {"group_uuid": shell, "object_name": "Shown", "new_name": "Banner"})
    pins = call("list_pins", {"group_uuid": shell})["pins"]
    shown.vertex_groups.remove(shown.vertex_groups["hold"])
    gone = call("list_pins", {"group_uuid": shell})["pins"][0]["notes"]
    call("add_merge_pair", {"object_a": "Banner", "object_b": "Solid"})
    sound = call("list_merge_pairs")["pairs"][0]["problem"]
    call("set_object_included",
         {"group_uuid": solid, "object_name": "Solid", "included": False})
    broken = call("list_merge_pairs")["pairs"][0]["problem"]
    mcp_check(result, "O_an_assigned_object_is_renamed",
              refused(taken) and refused(empty) and ok(renamed)
              and shown.name == "Banner" and names(shell) == ["Banner"]
              and pins[0]["object_name"] == "Banner"
              and [n["level"] for n in gone] == ["error"]
              and broken is not None and broken != sound,
              {"pins": pins, "gone": gone, "sound": sound, "broken": broken})

    # ----- P --------------------------------------------------------
    import os
    import tempfile

    profile = os.path.join(tempfile.mkdtemp(), "scene.toml")
    state.frame_count = 100
    with open(profile, "w") as handle:
        handle.write("[bad]\nframe_count = 50\nair_density = 5.0\n"
                     "[good]\nframe_count = 50\nair_density = 0.002\n")
    past = call("load_profile", {"kind": "SCENE", "name": "bad", "path": profile})
    after_past = state.frame_count
    good = call("load_profile", {"kind": "SCENE", "name": "good", "path": profile})
    mcp_check(result, "P_a_profile_past_a_limit_writes_nothing",
              refused(past) and after_past == 100 and ok(good)
              and state.frame_count == 50,
              {"past": past.get("message"), "after": after_past,
               "good": good.get("message")})

    # ----- Q --------------------------------------------------------
    nan = float("nan")
    walls = len(state.invisible_colliders)
    held_before = names(shell)
    bad = {
        "nan": unreadable("add_invisible_wall", {"position": [nan, 0, 0], "normal": [0, 0, 1]}),
        "inf": unreadable("add_invisible_sphere", {"position": [0, 0, 0], "radius": float("inf")}),
        "huge": call("add_invisible_wall", {"position": [1e40, 0, 0], "normal": [0, 0, 1]}),
        "scalar": unreadable("set_collider_properties", {"index": 0, "friction": nan}),
        "text_list": call("add_objects_to_group",
                          {"group_uuid": shell, "object_names": "Other"}),
        "numbers": call("add_objects_to_group", {"group_uuid": shell, "object_names": [3]}),
        "unknown": call("add_objects_to_group",
                        {"group_uuid": shell, "object_names": ["Other", "Nobody"]}),
        "empty": call("add_objects_to_group", {"group_uuid": shell, "object_names": []}),
        "taken": call("add_objects_to_group",
                      {"group_uuid": shell, "object_names": ["Wall"]}),
        "scan": call("scan_meshes", {"object_names": ["Other"], "merge_threshold": -1.0}),
    }
    held_again = call("add_objects_to_group",
                      {"group_uuid": shell, "object_names": [held_before[0]]})
    mcp_check(result, "Q_arguments_no_setting_can_hold_are_refused",
              all(refused(reply) for reply in bad.values())
              and len(state.invisible_colliders) == walls
              and names(shell) == held_before and ok(held_again),
              {k: v.get("message") for k, v in bad.items()
               if not refused(v)} or {"held": names(shell), "again": held_again})

    # ----- R --------------------------------------------------------
    call("set_object_included",
         {"group_uuid": solid, "object_name": "Solid", "included": True})
    for vg, count in (("part", 2), ("whole", 8)):
        call("create_vertex_group",
             {"object_name": "Solid", "name": vg, "indices": list(range(count))})
        call("add_pin_vertex_group",
             {"group_uuid": solid, "vertex_group_identifier": "Solid::" + vg})
    part = call("refresh_full_pin_state",
                {"group_uuid": solid, "vertex_group_identifier": "Solid::part"})
    whole = call("refresh_full_pin_state",
                 {"group_uuid": solid, "vertex_group_identifier": "Solid::whole"})
    off = call("refresh_full_pin_state",
               {"group_uuid": shell, "vertex_group_identifier": "Banner::hold"})
    cached = [(p.full_pin_checked, p.full_pin_cached) for p in rna(solid).pin_vertex_groups]
    curve = bpy.data.curves.new("Wire", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(3)
    for i, point in enumerate(spline.points):
        point.co = (i * 0.3, 5, 0, 1)
    wire = bpy.data.objects.new("Wire", curve)
    scene.collection.objects.link(wire)
    call("add_objects_to_group", {"group_uuid": rod, "object_names": ["Wire"]})
    end = {"group_uuid": rod, "vertex_group_identifier": "Wire::end"}
    call("add_pin_vertex_group", dict(end, indices=[0]))
    call("add_pin_vertex_group", dict(end, indices=[2, 3]))
    hashes = [p.vg_hash for p in rna(rod).pin_vertex_groups]
    # An index past the last control point would be dropped at Transfer, so
    # the tool and the Python API refuse it and keep the stored points.
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    beyond = [call("add_pin_vertex_group", dict(end, indices=bad))
              for bad in ([2, 99], [-1])]
    try:
        api.get_group(rod).create_pin("Wire", "end", indices=[4])
        api_error = None
    except ValueError as exc:
        api_error = str(exc)
    mcp_check(result, "R_curve_pin_refuses_a_point_it_lacks",
              all(refused(p) and "does not exist" in p["message"]
                  for p in beyond)
              and api_error is not None and "does not exist" in api_error
              and wire["_pin_end"] == "[2, 3]",
              {"replies": [p.get("message") for p in beyond], "api": api_error,
               "stored": wire["_pin_end"]})
    mcp_check(result, "R_pin_coverage_is_checked_on_request",
              ok(part) and part["full_pin"] is False and ok(whole)
              and whole["full_pin"] is True and refused(off)
              and cached == [(True, False), (True, True)]
              and hashes == [str(registry.compute_vg_hash(wire, "end"))],
              {"part": part, "whole": whole, "off": off.get("message"), "cached": cached})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
