# File: scenarios/bl_mcp_authoring_guards.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The authoring tools refuse what the panels do not offer and what a property
# would not store. Every assertion reads Blender's own data.
#
# Assertions:
#   A. ``a_rigid_pin_takes_only_what_pins_and_motion_offers`` -- on a PDRD
#      group, pull, SCALE, TORQUE, an ABSOLUTE or MAX_TOWARDS spin center,
#      keyframes, a capture, the clipboard, a pin profile and the Python API's
#      pull/scale/torque are refused; Release, Allow Intersections, a Move By
#      and a vertex-centered Spin are taken.
#   B. ``a_static_group_takes_no_pin`` -- refused for a new pin (and a curve's
#      points are not written) and for a pin kept from before a type change,
#      which can still be removed; adding a pin twice is refused.
#   C. ``an_excluded_object_takes_no_pulldown_setting`` -- velocity, window,
#      lock, hinge, rest shape and tetrahedralizer writes are refused while
#      the object is excluded, reads are not, and the write works once it is
#      included.
#   D. ``numbers_a_property_would_clamp_are_refused`` -- curve, particle and
#      mesh cleaning arguments past their limits, and a center vertex the mesh
#      does not have; the values at the limits are taken.
#   E. ``a_refused_curve_material_leaves_none`` -- set_curve_material with a
#      bad spline index creates no material.
#   G. ``status_lines_are_readable_as_text`` -- the scene, group, static
#      capture and pin capture lines the panel draws are in the read tools.
#   H. ``python_keyframes_keep_what_they_do_not_name`` -- a collider
#      keyframe made by the Python API keeps the position or radius in force
#      before it, move_by after a hold offsets the held position, and a wind
#      keyframe without a strength takes the scene's.
#   I. ``keyframe_lists_report_what_the_solve_uses`` -- the first keyframe of
#      a collider or dynamic parameter reports the base setting and a held one
#      the value before it, not the fields stored on the keyframe.
#   J. ``a_repair_reaches_every_user_of_the_mesh`` -- welding a mesh that two
#      objects share lists and removes the other object's display cache too,
#      and leaves a Mesh Cache modifier the artist added.
#   K. ``a_pin_needs_a_member_and_a_bake_needs_frames`` -- a pin on an object
#      outside the group is refused (MCP and Python API, writing no curve
#      points), and baking an object with no simulated animation is refused and
#      leaves it in its group.
#   L. ``a_key_between_frames_is_removed`` -- a material and a scene keyframe
#      at a fractional frame are removed by the whole frame they round to.
#   M. ``a_replaced_curve_builder_leaves_no_curve`` -- create_curve twice on
#      one pending name keeps one curve datablock, under that name.
#   F. ``unbounded_numbers_are_listed`` -- every numeric tool argument whose
#      schema states no limit is one named below, so a new one must either
#      bind to a property or say why it has none.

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

_rid = [1700]

# Numeric arguments whose tools/list schema states no minimum or maximum, each
# with what holds them instead. Frame and index arguments are not listed.
UNBOUNDED = {
    # sizes of a fixed mesh of 32 sides, refused at 0 and below
    "add_air_nozzle.radius", "add_air_nozzle.width", "add_air_nozzle.height",
    "add_air_nozzle.length",
    "resize_air_nozzle.radius",
    # a property with no limit of its own (signed quantities)
    "add_pin_operation.spin_angular_velocity", "add_pin_operation.torque_magnitude",
    "set_pin_operation.spin_angular_velocity", "set_pin_operation.torque_magnitude",
    "add_static_op.spin_angular_velocity", "set_static_op.spin_angular_velocity",
    "add_velocity_keyframe.angular_speed", "set_velocity_keyframe.angular_speed",
    # checked by the handler against the object or the setting named
    "add_pin_operation.spin_center_vertex", "add_pin_operation.scale_center_vertex",
    "set_pin_operation.spin_center_vertex", "set_pin_operation.scale_center_vertex",
    "select_fold_lines.angle",
    "fasten.vertex", "tack.vertex_a", "tack.vertex_b",
    "add_material_map.target_value", "set_material_map.target_value",
    "set_group_material_keyframe.value", "set_scene_keyframe.value",
    # a timeline frame: no tracer is released where no air was fetched
    "set_flow_view_settings.tracer_frame",
}


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply):
    return reply.get("status") == "error"


def wrong(replies, want):
    return {k: v.get("message") for k, v in replies.items() if not want(v)}


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    def cube(name, x):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        obj.vertex_groups.new(name="hold").add([0, 1, 2], 1.0, "REPLACE")
        return obj

    for i, name in enumerate(("Rigid", "Spare", "Collider", "Cloth", "Sand")):
        cube(name, 3 * i)
    curve = bpy.data.curves.new("Wire", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(3)
    wire = bpy.data.objects.new("Wire", curve)
    bpy.context.scene.collection.objects.link(wire)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    scene = bpy.context.scene
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_active_group_by_uuid"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    def rna(uuid):
        return groups_mod.get_active_group_by_uuid(scene, uuid)

    def make(kind, *objects):
        uuid = call("create_group", {"type": kind})["group_uuid"]
        call("add_objects_to_group", {"group_uuid": uuid, "object_names": list(objects)})
        return uuid

    rigid = make("PDRD", "Rigid", "Spare")
    static = make("STATIC", "Collider", "Wire")
    shell = make("SHELL", "Cloth")

    # ----- A --------------------------------------------------------
    pin = {"group_uuid": rigid, "vertex_group_identifier": "Rigid::hold"}
    call("add_pin_vertex_group", pin)
    item = rna(rigid).pin_vertex_groups[0]

    def on_pin(tool, **args):
        return call(tool, dict(pin, **args))

    bad = {
        "pull": on_pin("set_pin_settings", use_pull=True),
        "strength": on_pin("set_pin_settings", pull_strength=2.0),
        "scale": on_pin("add_pin_operation", op_type="SCALE"),
        "torque": on_pin("add_pin_operation", op_type="TORQUE"),
        "absolute": on_pin("add_pin_operation", op_type="SPIN", spin_center_mode="ABSOLUTE"),
        "position": on_pin("add_pin_operation", op_type="SPIN", spin_center=[0, 0, 0]),
        "keyframe": on_pin("add_pin_keyframe"),
        "capture": on_pin("capture_pin_deformation"),
        "animation": on_pin("set_pin_animation", positions=[[[0, 0, 0]] * 8] * 2),
        "copy": on_pin("copy_pin_operations"),
        "paste": on_pin("paste_pin_operations"),
        "profile": call("save_profile", dict(pin, kind="PIN", name="x",
                                             path="//rigid_pin.toml")),
    }
    proxy = api.get_group(rigid).get_pins()[0]
    api_took = []
    for method, args in (("pull", {}), ("scale", {}), ("torque", {}),
                         ("spin", {"center": (0, 0, 0)})):
        try:
            getattr(proxy, method)(**args)
            api_took.append(method)
        except ValueError:
            pass
    untouched = (not item.use_pull and len(item.operations) == 0
                 and not item.has_captured_anim)
    good = {
        "release": on_pin("set_pin_settings", use_pin_duration=True, use_pull=False),
        "allow": on_pin("set_pin_settings", allow_intersection=True),
        "move": on_pin("add_pin_operation", op_type="MOVE_BY", delta=[0, 0, 1]),
        "spin": on_pin("add_pin_operation", op_type="SPIN",
                       spin_center_mode="VERTEX", spin_center_vertex=7),
    }
    later = on_pin("set_pin_operation", index=0, spin_center_mode="MAX_TOWARDS")
    mcp_check(result, "A_a_rigid_pin_takes_only_what_pins_and_motion_offers",
              not wrong(bad, refused) and not api_took and untouched
              and not wrong(good, ok) and refused(later)
              and [o.op_type for o in item.operations] == ["SPIN", "MOVE_BY"]
              and item.operations[0].spin_center_mode == "VERTEX",
              {"accepted": wrong(bad, refused), "api": api_took,
               "rejected": wrong(good, ok), "ops": [o.op_type for o in item.operations]})

    # ----- B --------------------------------------------------------
    new = call("add_pin_vertex_group",
               {"group_uuid": static, "vertex_group_identifier": "Collider::hold"})
    rod_like = call("add_pin_vertex_group",
                    {"group_uuid": static, "vertex_group_identifier": "Wire::end",
                     "indices": [0, 1]})
    try:
        api.get_group(static).create_pin("Wire", "api", indices=[0])
        api_static = False
    except ValueError:
        api_static = True
    written = [k for k in wire.keys() if k.startswith("_pin_")]
    held = {"group_uuid": shell, "vertex_group_identifier": "Cloth::hold"}
    first = call("add_pin_vertex_group", held)
    again = call("add_pin_vertex_group", held)
    call("set_group_type", {"group_uuid": shell, "type": "STATIC"})
    kept = {
        "settings": call("set_pin_settings", dict(held, use_pin_duration=True)),
        "op": call("add_pin_operation", dict(held, op_type="MOVE_BY")),
        "key": call("add_pin_keyframe", held),
    }
    kept_item = rna(shell).pin_vertex_groups[0]
    unchanged = not kept_item.use_pin_duration and len(kept_item.operations) == 0
    removed = call("remove_pin_vertex_group", held)
    mcp_check(result, "B_a_static_group_takes_no_pin",
              refused(new) and refused(rod_like) and api_static and written == []
              and len(rna(static).pin_vertex_groups) == 0
              and ok(first) and refused(again)
              and not wrong(kept, refused) and unchanged and ok(removed),
              {"new": new.get("message"), "written": written, "again": again.get("message"),
               "accepted": wrong(kept, refused)})
    call("set_group_type", {"group_uuid": shell, "type": "SHELL"})

    # ----- C --------------------------------------------------------
    spare = {"group_uuid": rigid, "object_name": "Spare"}
    call("set_use_collision_windows", {"group_uuid": rigid, "enable": True})
    writes = (
        ("add_velocity_keyframe", {"frame": 5, "direction": [1, 0, 0], "speed": 1.0}),
        ("clear_velocity_keyframes", {}),
        ("add_collision_window", {"frame_start": 1, "frame_end": 9}),
        ("set_object_locks", {"lock_translation_enable": True,
                              "lock_translation_all": True}),
        ("set_pdrd_hinge", {}),
        ("set_rest_shape_source", {"source": "INITIAL"}),
        ("set_grain_angle", {"angle": 0.0}),
        # The default backend, named: an empty call is refused, and a value
        # the object already holds is no change a RIGID group refuses.
        ("set_object_tet_settings", {"tet_backend": "FTETWILD"}),
    )
    call("set_object_included", dict(spare, included=False))
    excluded = {tool: call(tool, dict(spare, **args)) for tool, args in writes}
    read = call("list_velocity_keyframes", spare)
    spare_item = next(a for a in rna(rigid).assigned_objects if a.name == "Spare")
    blank = (len(spare_item.velocity_keyframes) == 0
             and len(spare_item.collision_windows) == 0
             and not spare_item.lock_translation_enable
             and not spare_item.pdrd_hinge_enable)
    call("set_object_included", dict(spare, included=True))
    included = {tool: call(tool, dict(spare, **args)) for tool, args in writes}
    mcp_check(result, "C_an_excluded_object_takes_no_pulldown_setting",
              not wrong(excluded, refused) and ok(read) and blank
              and not wrong(included, ok) and spare_item.pdrd_hinge_enable
              and len(spare_item.collision_windows) == 1,
              {"accepted": wrong(excluded, refused), "rejected": wrong(included, ok)})

    # ----- D --------------------------------------------------------
    sand = "Sand"
    verts = len(bpy.data.objects[sand].data.vertices)
    past = {
        "resolution_u": call("create_curve", {"name": "Hose", "resolution_u": 0}),
        "bevel_resolution": call("create_curve", {"name": "Hose", "bevel_resolution": 33}),
        "spacing": call("convert_to_particle_mesh",
                        {"object_name": sand, "grain_radius": 0.2, "extra_spacing": -1.0}),
        "radius": call("convert_to_particle_mesh",
                       {"object_name": sand, "grain_radius": 0.0}),
        "seed": call("convert_to_particle_mesh",
                     {"object_name": sand, "grain_radius": 0.2, "rng_seed": -1}),
        "merge": call("merge_by_distance",
                      {"object_names": [sand], "merge_threshold": -1.0, "acknowledge": True}),
        "dissolve": call("dissolve_degenerate_faces",
                         {"object_names": [sand], "merge_threshold": -1.0,
                          "acknowledge": True}),
        "area": call("scan_meshes", {"object_names": [sand], "area_eps": -1.0}),
        "vertex": on_pin("set_pin_operation", index=0, spin_center_vertex=8),
        "below": on_pin("set_pin_operation", index=0, spin_center_vertex=-2),
    }
    at = {
        "curve": call("create_curve", {"name": "Hose", "resolution_u": 1,
                                       "bevel_resolution": 32}),
        "scan": call("scan_meshes", {"object_names": [sand], "merge_threshold": 0.0,
                                     "area_eps": 0.0}),
        "unset": on_pin("set_pin_operation", index=0, spin_center_vertex=-1),
        "last": on_pin("set_pin_operation", index=0, spin_center_vertex=7),
        "grains": call("convert_to_particle_mesh",
                       {"object_name": sand, "grain_radius": 0.2, "extra_spacing": 0.0}),
    }
    mcp_check(result, "D_numbers_a_property_would_clamp_are_refused",
              not wrong(past, refused) and not wrong(at, ok) and verts == 8,
              {"accepted": wrong(past, refused), "rejected": wrong(at, ok)})

    # ----- E --------------------------------------------------------
    call("create_curve", {"name": "Hose"})
    bad_index = call("set_curve_material",
                     {"name": "Hose", "spline_index": 0, "material_name": "Rubber",
                      "create_if_missing": True})
    absent = "Rubber" not in bpy.data.materials
    call("add_curve_spline", {"name": "Hose", "points": [[0, 0, 0], [1, 0, 0]]})
    bound = call("set_curve_material",
                 {"name": "Hose", "spline_index": 0, "material_name": "Rubber",
                  "create_if_missing": True})
    mcp_check(result, "E_a_refused_curve_material_leaves_none",
              refused(bad_index) and absent and ok(bound) and "Rubber" in bpy.data.materials,
              {"bad": bad_index.get("message"), "absent": absent})

    # ----- G --------------------------------------------------------
    def texts(reply):
        return [n["text"] for n in reply.get("notes", [])]

    call("set_scene_parameters", {"use_scene_gravity": True})
    scene.use_gravity = False
    call("set_group_material_properties",
         {"group_uuid": shell, "properties": {"enable_strain_limit": True,
                                              "shrink_x": 0.9}})
    collider = bpy.data.objects["Collider"]
    collider.keyframe_insert("location", frame=1)
    collider.keyframe_insert("location", frame=5)
    call("add_pin_vertex_group", held)
    found = {
        "scene": texts(call("get_scene_parameters")),
        "group": texts(call("get_group_material_properties", {"group_uuid": shell})),
        "static": texts(call("get_static_deformation_status",
                             {"group_uuid": static, "object_name": "Collider"})),
        "pin": texts(call("get_pin_deformation_status", held)),
        "rigid": texts(call("get_pin_deformation_status", pin)),
    }
    expected = {
        "scene": "Gravity is turned off in the Scene Settings",
        "group": "Shrink/extend disables strain limiting",
        "static": "Keyframe animation transfers automatically; capture is for deformers",
        "pin": "No deforming modifier on this pin's object",
    }
    mcp_check(result, "G_status_lines_are_readable_as_text",
              all(v in found[k] for k, v in expected.items()) and found["rigid"] == [],
              found)
    scene.use_gravity = True

    # ----- H --------------------------------------------------------
    ball = api.add_sphere((0, 0, 0), 1.0)
    ball.time(10).move_to((0, 0, 2)).time(20).radius(0.5).time(30).hold()
    ball.time(40).move_to((1, 0, 2))
    keys = scene.zozo_contact_solver.state.invisible_colliders[-1].keyframes
    got = [(k.frame, tuple(round(v, 3) for v in k.position), round(k.radius, 3))
           for k in list(keys)[1:] if not k.use_hold]
    wall = api.add_wall((0, 0, 1), (0, 0, 1))
    wall.time(10).move_to((0, 0, 3)).time(20).hold().time(30).move_by((0, 0, 1))
    moved = tuple(round(v, 3) for v in
                  scene.zozo_contact_solver.state.invisible_colliders[-1].keyframes[-1].position)
    call("set_scene_parameters", {"wind_direction": [1, 0, 0], "wind_strength": 4.0})
    api.param.dyn("wind").time(30).change((0, 1, 0))
    state = scene.zozo_contact_solver.state
    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])
    wind = schedule.keyframes(scene, state, "WIND")[-1]
    mcp_check(result, "H_python_keyframes_keep_what_they_do_not_name",
              got == [(10, (0, 0, 2), 1.0), (20, (0, 0, 2), 0.5), (40, (1, 0, 2), 0.5)]
              and moved == (0, 0, 4) and round(wind["wind_strength"], 3) == 4.0,
              {"sphere": got, "wall": moved, "wind": wind["wind_strength"]})

    # ----- I --------------------------------------------------------
    call("add_invisible_sphere", {"position": [1, 2, 3], "radius": 0.5})
    index = len(state.invisible_colliders) - 1
    call("add_collider_keyframe", {"index": index, "frame": 10, "position": [0, 0, 5]})
    call("add_collider_keyframe", {"index": index, "frame": 20, "use_hold": True})
    ball_keys = [(k["position"], k["radius"]) for k in
                 call("list_collider_keyframes", {"index": index})["keyframes"]]
    call("set_scene_parameters", {"air_density": 0.005})
    call("add_dynamic_param", {"param_type": "AIR_DENSITY"})
    call("add_dynamic_param_keyframe",
         {"param_type": "AIR_DENSITY", "frame": 10, "value": 0.002})
    call("add_dynamic_param_keyframe",
         {"param_type": "AIR_DENSITY", "frame": 20, "use_hold": True})
    listed = next(d for d in call("list_dynamic_params")["dynamic_params"]
                  if d["param_type"] == "AIR_DENSITY")
    kept = schedule.keyframes(scene, state, "AIR_DENSITY")[1]["value"]
    values = [round(k["value"], 4) for k in listed["keyframes"]]
    mcp_check(result, "I_keyframe_lists_report_what_the_solve_uses",
              ball_keys == [([1, 2, 3], 0.5), ([0, 0, 5], 0.5), ([0, 0, 5], 0.5)]
              and values[0] == 0.005 and values[1] == values[2] == round(kept, 4) and values[1] != 0.0,
              {"collider": ball_keys, "air": values})

    # ----- J --------------------------------------------------------
    mesh = bpy.data.meshes.new("Seam")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0.00001)], [],
                     [(0, 1, 2), (3, 2, 1)])
    shared = [bpy.data.objects.new(n, mesh) for n in ("SeamA", "SeamB")]
    for obj in shared:
        scene.collection.objects.link(obj)
    shared[1].modifiers.new("ContactSolverCache", "MESH_CACHE")
    shared[0].modifiers.new("MyCache", "MESH_CACHE")
    unasked = call("merge_by_distance",
                   {"object_names": ["SeamA"], "merge_threshold": 0.001})
    welded = call("merge_by_distance",
                  {"object_names": ["SeamA"], "merge_threshold": 0.001,
                   "acknowledge": True})
    left = [m.name for obj in shared for m in obj.modifiers]
    mcp_check(result, "J_a_repair_reaches_every_user_of_the_mesh",
              refused(unasked) and "SeamB" in unasked.get("message", "")
              and ok(welded) and len(mesh.vertices) == 3 and left == ["MyCache"] and "SeamA" not in unasked.get("message", "")
              and any(c.startswith("SeamB") for c in welded.get("cleared_caches", [])),
              {"unasked": unasked.get("message"), "left": left,
               "cleared": welded.get("cleared_caches")})

    # ----- K --------------------------------------------------------
    outsider = {"group_uuid": shell, "vertex_group_identifier": "Spare::hold"}
    foreign = call("add_pin_vertex_group", outsider)
    loose = bpy.data.objects.new("Loose", wire.data.copy())
    for key in list(loose.keys()):
        del loose[key]
    scene.collection.objects.link(loose)
    curve_pin = call("add_pin_vertex_group",
                     {"group_uuid": shell, "vertex_group_identifier": "Loose::end",
                      "indices": [0]})
    try:
        api.get_group(shell).create_pin("Loose", "api", indices=[0])
        api_foreign = False
    except ValueError:
        api_foreign = True
    written = [k for k in loose.keys() if k.startswith("_pin_")]
    names = [p.name for p in rna(shell).pin_vertex_groups]
    cloth = {"group_uuid": shell, "object_name": "Cloth"}
    baked = call("bake_group_animation", cloth)
    stays = [a.name for a in rna(shell).assigned_objects]
    mcp_check(result, "K_a_pin_needs_a_member_and_a_bake_needs_frames",
              refused(foreign) and refused(curve_pin) and api_foreign and written == []
              and not any("Spare" in n or "Loose" in n for n in names)
              and refused(baked) and "Cloth" in stays,
              {"foreign": foreign.get("message"), "written": written,
               "baked": baked.get("message"), "stays": stays})

    # ----- L --------------------------------------------------------
    rna(shell).keyframe_insert("friction", frame=12.4)
    state.keyframe_insert("step_size", frame=12.4)
    gone = {
        "material": call("remove_group_material_keyframe",
                         {"group_uuid": shell, "property_name": "friction", "frame": 12}),
        "scene": call("remove_scene_keyframe", {"setting": "step_size", "frame": 12}),
    }
    mcp_check(result, "L_a_key_between_frames_is_removed",
              all(ok(v) and v.get("keyframes") == [] for v in gone.values()), gone)

    # ----- M --------------------------------------------------------
    call("create_curve", {"name": "Twice"})
    call("create_curve", {"name": "Twice"})
    kept_curves = [c.name for c in bpy.data.curves if c.name.startswith("Twice")]
    mcp_check(result, "M_a_replaced_curve_builder_leaves_no_curve",
              kept_curves == ["Twice"], kept_curves)

    # ----- F --------------------------------------------------------
    tools, cursor = [], None
    while True:
        _rid[0] += 1
        envelope, _raw = mcp_call(pkg, url, "tools/list",
                                  {"cursor": cursor} if cursor else {},
                                  request_id=_rid[0])
        tools += envelope["result"]["tools"]
        cursor = envelope["result"].get("nextCursor")
        if not cursor:
            break

    def numeric(schema):
        kinds = schema.get("type")
        kinds = kinds if isinstance(kinds, list) else [kinds]
        return "number" in kinds or "integer" in kinds

    dec = __import__(pkg + ".mcp.decorators", fromlist=["_INT_MAX", "_FLOAT_LIMIT"])

    def states_a_limit(schema):
        # Every number states the range a call can store; only a bound narrower
        # than that range, or an enum, is a limit of its own.
        if "enum" in schema:
            return True
        storable = dec._INT_MAX if schema.get("type") == "integer" else dec._FLOAT_LIMIT
        return (schema.get("maximum", storable) < storable
                or schema.get("minimum", -storable) > -storable)

    open_ended = set()
    for tool in tools:
        for argument, schema in tool["inputSchema"].get("properties", {}).items():
            if argument == "frame" or "index" in argument:
                continue
            if numeric(schema) and not states_a_limit(schema):
                open_ended.add(tool["name"] + "." + argument)
    mcp_check(result, "F_unbounded_numbers_are_listed",
              open_ended == UNBOUNDED,
              {"unlisted": sorted(open_ended - UNBOUNDED),
               "stale": sorted(UNBOUNDED - open_ended)})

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
