# File: scenarios/bl_mcp_accept_readback_args.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The accepted and the refused calls of the argument-heavy write tools, over
# real MCP, read back from bpy data and diffed against the whole add-on state
# before and after.
#
# Every subtest calls the tool over HTTP, then reads what it did straight from
# bpy (never from the tool's reply or its getter alone), and diffs a snapshot
# of every scene's add-on state, the objects, the datablock names, the
# selection and the mode: a refused call changes nothing, an accepted one
# changes only the paths it names.
#
#   A. solver_gpu_picks_and_refuses: set_solver_gpu with a uuid, an index, both,
#      neither, index 0 and -1, spaces around a uuid, on an unprobed and on a
#      probed device list. A uuid beside index -1 is refused and writes
#      nothing; a uuid is stored without the spaces it was typed with.
#   B. connection_settings_limits_name_the_side: a number past a limit is
#      refused naming the limit it crossed (server_idle_timeout 2147483648 said
#      "at least 0"), nothing is written for a refused call (the other keys of
#      a multi-key call included), and the accepted extremes (0, the largest
#      integer, 1 and 3600 for the ping interval) land on the property and, for
#      the ping interval, on the running pinger.
#   C. populate_refuses_before_it_clears: a value set inside every LIMITS that
#      the build would stop on part way (yarn at its lowest res and width, a
#      five-twist cylinder with no sides, a noodle friction_mode no mode has,
#      an object with no name) is refused with the scene's groups, objects
#      and scenes exactly as they were, for the current scene and for a new
#      one; the accepted friction_mode lands on the scene. Pass 42 adds the
#      values the sweep of every example parameter found the build stopped on:
#      a negative sphere speed, a zero density, a blank group name, a negative
#      seed, a time that is no frame, a bowl with no radius, an object name
#      past 255 bytes, a motion that covers no time.
#   D. mesh_cleaning_arguments: merge_threshold 0 welds exact duplicates only;
#      clear_stale_caches true and false on the three count-changing repairs
#      against the cache modifier read from bpy; resolve_intersections and
#      resolve_all_intersections with the extremes of max_iterations and
#      clearance move the objects exactly as the operator does.
#   E. particle_conversion_matches_operator: convert_to_particle_mesh with an
#      extra_spacing and an rng_seed makes the very cloud the panel's operator
#      makes for them, a seed changes it, a larger spacing thins it, and the
#      stamps on the object (grain radius, seed count) are the cloud's.
#   F. material_map_attribute_source: set_material_map on an ATTRIBUTE source,
#      each field alone, the floor (0) of a slider that has one, a refused
#      target and an empty name leave the map as it was.
#   G. collision_windows_on_shell_and_solid: add and set with the first and
#      last frame, read back from the object's list; a STATIC group refuses
#      with nothing written.
#   H. force_field_settings: the extremes of preview_resolution, the empty
#      script_source and the clears, and a refused call that names a missing
#      collection beside a valid visualize writes nothing.
#
# No server connection, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# The macOS rig cannot bind the in-process MCP server, as every other bl_mcp_*
# scenario records, so the rig does not select this one there.
PLATFORMS = ("linux", "win32")

_DRIVER_BODY = r"""
import hashlib
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    gpu_devices = __import__(pkg + ".core.gpu_devices", fromlist=["load_devices"])
    facade = __import__(pkg + ".core.facade", fromlist=["runner"])
    clean_ops = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["x"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    def data():
        return groups_mod.get_addon_data(bpy.context.scene)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    ids = iter(range(1, 100000))

    def tool(name, args=None):
        return mcp_tool(pkg, url, name, args or {}, request_id=next(ids), timeout=120.0)[0]

    def call(name, args=None):
        # The reply either way: a refusal comes back as a payload with status
        # "error" (an isError result) or as a protocol error.
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": name, "arguments": args or {}},
                               request_id=next(ids), timeout=120.0)
        if "error" in envelope:
            return {"status": "error", "message": str(envelope["error"])}
        payload = mcp_tool_payload(envelope)
        if (envelope.get("result") or {}).get("isError") and payload.get("status") != "error":
            payload = {"status": "error", "message": str(payload)}
        return payload

    def refused(reply):
        return reply.get("status") == "error"

    # ---- a compact snapshot of what a call may change ---------------------
    def rdump(obj, depth=0):
        out = {}
        for prop in obj.bl_rna.properties:
            key = prop.identifier
            if key == "rna_type":
                continue
            try:
                value = getattr(obj, key)
            except Exception:
                continue
            if prop.type == "POINTER":
                if value is None:
                    out[key] = None
                elif isinstance(value, bpy.types.ID):
                    out[key] = "ID:" + value.name
                elif depth < 6:
                    out[key] = rdump(value, depth + 1)
            elif prop.type == "COLLECTION":
                if depth < 6:
                    out[key] = [rdump(item, depth + 1) for item in list(value)[:200]]
            elif getattr(prop, "array_length", 0):
                out[key] = [round(float(x), 6) if isinstance(x, float) else x
                            for x in (value if prop.array_length <= 16 else list(value)[:16])]
            elif isinstance(value, float):
                out[key] = round(value, 6)
            else:
                out[key] = value if isinstance(value, (int, str, bool)) else str(value)
        return out

    def snap():
        s = {"scenes": {}, "objects": {}, "data": {}}
        for sc in bpy.data.scenes:
            s["scenes"][sc.name] = rdump(groups_mod.get_addon_data(sc))
        for o in bpy.data.objects:
            d = {"type": o.type, "loc": [round(c, 5) for c in o.location],
                 "mods": [m.name for m in o.modifiers],
                 "props": {k: str(o[k]) for k in o.keys()}}
            if o.type == "MESH":
                d["mesh"] = [o.data.name, len(o.data.vertices), len(o.data.polygons)]
                d["vgroups"] = [v.name for v in o.vertex_groups]
            s["objects"][o.name] = d
        for attr in ("meshes", "objects", "materials", "texts", "collections", "scenes",
                     "node_groups", "curves", "actions"):
            s["data"][attr] = sorted(x.name for x in getattr(bpy.data, attr))
        s["sel"] = sorted(o.name for o in bpy.context.scene.objects if o.select_get())
        s["mode"] = bpy.context.mode
        return json.loads(json.dumps(s, default=str))

    def delta(a, b, path=""):
        found = []
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    found.append(path + "/" + k)
                else:
                    found += delta(a[k], b[k], path + "/" + k)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                found += delta(x, y, "%s[%d]" % (path, i))
        elif a != b:
            found.append(path)
        return found

    def changed_by(fn):
        before = snap()
        out = fn()
        return out, delta(before, snap())

    def only(paths, prefixes):
        return [p for p in paths if not any(p.startswith(x) for x in prefixes)]

    def fresh_scene_objects():
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        for m in list(bpy.data.meshes):
            if m.users == 0:
                bpy.data.meshes.remove(m)
        api.clear()

    def make_mesh(name, coords, faces, loc=(0.0, 0.0, 0.0)):
        me = bpy.data.meshes.new(name + "Mesh")
        obj = bpy.data.objects.new(name, me)
        bpy.context.collection.objects.link(obj)
        me.from_pydata([tuple(c) for c in coords], [], [tuple(f) for f in faces])
        me.update()
        obj.location = loc
        return obj

    def ssh():
        return data().ssh_state

    INT_MAX = 2 ** 31 - 1

    # ===== A: set_solver_gpu ================================================
    ssh().solver_gpu_index = -1
    ssh().solver_gpu_uuid = ""
    ssh().native_device = "GPU"
    ssh().server_type = "LINUX_NATIVE"
    gpu_devices.forget_devices()
    rows = {}

    def gpu_state():
        return [ssh().solver_gpu_index, ssh().solver_gpu_uuid]

    # refusals write nothing
    for label, args in (("uuid_blank", {"uuid": "  "}),
                        ("uuid_with_automatic_index", {"uuid": "GPU-a", "index": -1}),
                        ("uuid_padded_with_automatic_index", {"uuid": " GPU-a ", "index": -1}),
                        ("index_below_automatic", {"index": -2})):
        rep, diffs = changed_by(lambda a=args: call("set_solver_gpu", a))
        rows["refuse_" + label] = [refused(rep), diffs, gpu_state()]
    # accepted, unprobed list
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"uuid": "  GPU-pad  "}))
    rows["unprobed_padded_uuid"] = [rep.get("status"), diffs, gpu_state(),
                                    tool("list_solver_gpus").get("selected_uuid")]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"index": 0}))
    rows["unprobed_index_0"] = [rep.get("status"), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"uuid": "GPU-x", "index": 3}))
    rows["unprobed_uuid_and_index"] = [rep.get("status"), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {}))
    rows["neither_clears"] = [rep.get("status"), diffs, gpu_state()]
    # probed list
    gpu_devices.load_devices("0, GPU-a, A100\n1, GPU-b, T4")
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"uuid": "GPU-b"}))
    rows["probed_uuid"] = [rep.get("status"), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"uuid": " GPU-a "}))
    rows["probed_padded_uuid"] = [rep.get("status"), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"index": 1}))
    rows["probed_index_fills_uuid"] = [rep.get("status"), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"uuid": "GPU-zz"}))
    rows["probed_unknown_uuid"] = [refused(rep), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"index": 5}))
    rows["probed_unknown_index"] = [refused(rep), diffs, gpu_state()]
    rep, diffs = changed_by(lambda: call("set_solver_gpu", {"index": -1}))
    rows["probed_minus_one_clears"] = [rep.get("status"), diffs, gpu_state()]
    gpu_devices.forget_devices()
    ssh().solver_gpu_index = -1
    ssh().solver_gpu_uuid = ""
    pad = "ssh_state/solver_gpu"
    ok_a = (
        all(rows["refuse_" + k][0] and not rows["refuse_" + k][1] and rows["refuse_" + k][2] == [-1, ""]
            for k in ("uuid_blank", "uuid_with_automatic_index",
                      "uuid_padded_with_automatic_index", "index_below_automatic"))
        and rows["unprobed_padded_uuid"][0] == "success"
        and rows["unprobed_padded_uuid"][2][1] == "GPU-pad"
        and rows["unprobed_padded_uuid"][2][0] >= 0
        and rows["unprobed_padded_uuid"][3] == "GPU-pad"
        and rows["unprobed_index_0"][2] == [0, ""]
        and rows["unprobed_uuid_and_index"][2] == [3, "GPU-x"]
        and rows["neither_clears"][2] == [-1, ""]
        and rows["probed_uuid"][2] == [1, "GPU-b"]
        and rows["probed_padded_uuid"][2] == [0, "GPU-a"]
        and rows["probed_index_fills_uuid"][2] == [1, "GPU-b"]
        and rows["probed_unknown_uuid"][0] and not rows["probed_unknown_uuid"][1]
        and rows["probed_unknown_index"][0] and not rows["probed_unknown_index"][1]
        and rows["probed_minus_one_clears"][2] == [-1, ""]
        and all(only(row[1], ["/scenes/%s/ssh_state/solver_gpu" % bpy.context.scene.name]) == []
                for row in rows.values())
    )
    mcp_check(result, "A_solver_gpu_picks_and_refuses", ok_a, rows)

    # ===== B: set_connection_settings =======================================
    rows = {}
    ssh_prefix = "/scenes/%s/ssh_state" % bpy.context.scene.name
    for label, settings, keys in (
            ("idle_past_max", {"server_idle_timeout": INT_MAX + 1}, None),
            ("idle_below_min", {"server_idle_timeout": -1}, None),
            ("ping_zero", {"ping_interval": 0}, None),
            ("ping_past_max", {"ping_interval": 3601}, None),
            ("multi_key_one_bad", {"host": "must-not-land", "port": 0}, None),
            ("multi_key_enum_bad", {"host": "must-not-land", "native_device": "TPU"}, None),
            ("wrong_type", {"host": 5}, None)):
        before_runner = facade.runner.ping_interval_s
        rep, diffs = changed_by(lambda s=settings: call("set_connection_settings", {"settings": s}))
        rows["refuse_" + label] = [refused(rep), diffs, str(rep.get("message"))[:160],
                                   facade.runner.ping_interval_s == before_runner]
    rep = call("set_connection_settings", {"settings": {"server_idle_timeout": INT_MAX + 1}})
    msg_over = str(rep.get("message"))
    rep = call("set_connection_settings", {"settings": {"server_idle_timeout": -1}})
    msg_under = str(rep.get("message"))
    accepts = {}
    for label, settings, key, expect in (
            ("idle_zero", {"server_idle_timeout": 0}, "server_idle_timeout", 0),
            ("idle_max", {"server_idle_timeout": INT_MAX}, "server_idle_timeout", INT_MAX),
            ("idle_back", {"server_idle_timeout": 60}, "server_idle_timeout", 60),
            ("ping_min", {"ping_interval": 1}, "ping_interval", 1),
            ("ping_max", {"ping_interval": 3600}, "ping_interval", 3600),
            ("ping_whole_float", {"ping_interval": 7.0}, "ping_interval", 7),
            ("host_empty_stays", {"host": ""}, "host", ""),
            ("host_set", {"host": "h.example"}, "host", "h.example"),
            ("host_cleared", {"host": ""}, "host", ""),
            ("command_empty", {"command": ""}, "command", ""),
            ("port_min", {"port": 1}, "port", 1),
            ("port_max", {"port": 65535}, "port", 65535),
            ("device_cpu_spaced", {"native_device": " cpu "}, "native_device", "CPU"),
            ("device_gpu", {"native_device": "GPU"}, "native_device", "GPU"),
            ("backend_rocm", {"native_gpu_backend": "rocm"}, "native_gpu_backend", "ROCM"),
            ("backend_auto", {"native_gpu_backend": "AUTO"}, "native_gpu_backend", "AUTO"),
            ("type_docker", {"server_type": "DOCKER"}, "server_type", "DOCKER"),
            ("type_back", {"server_type": "LINUX_NATIVE"}, "server_type", "LINUX_NATIVE")):
        before = getattr(ssh(), key)
        rep, diffs = changed_by(lambda s=settings: call("set_connection_settings", {"settings": s}))
        row = {"status": rep.get("status"), "now": getattr(ssh(), key), "want": expect,
               "diffs": diffs, "before": before}
        if key == "ping_interval":
            row["runner"] = facade.runner.ping_interval_s
        accepts[label] = row
    ping_ok = all(accepts[k]["runner"] == float(accepts[k]["want"])
                  for k in ("ping_min", "ping_max", "ping_whole_float"))
    ok_b = (
        all(row[0] and not row[1] and row[3] for row in rows.values())
        and str(INT_MAX) in msg_over and "at least 0" not in msg_over
        and "at least 0" in msg_under
        and all(a["status"] == "success" and a["now"] == a["want"]
                and only(a["diffs"], [ssh_prefix + "/" + k for k in
                                      ("server_idle_timeout", "ping_interval", "host", "command",
                                       "port", "native_device", "native_gpu_backend", "server_type")]) == []
                for a in accepts.values())
        and ping_ok
    )
    mcp_check(result, "B_connection_settings_limits_name_the_side", ok_b,
              {"refused": rows, "over": msg_over, "under": msg_under, "accepted": accepts})
    call("set_connection_settings", {"settings": {"ping_interval": 10}})


    # ===== C: populate_example refuses before it clears =====================
    fresh_scene_objects()
    keep_obj = make_mesh("Keep", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    api.create_group("KeepGrp", "SHELL").add("Keep")
    scene_name = bpy.context.scene.name
    rows = {}
    for label, example, params in (
            ("yarn_lowest_res_and_width", "yarn", {"res": 0.2, "width": 0.05}),
            ("yarn_no_object_name", "yarn", {"object_name": ""}),
            ("five_twist_no_sides", "five-twist", {"n": 8, "cylinder_radius": 0.1, "half_length": 50.0}),
            ("noodle_unknown_friction_mode", "noodle",
             {"n_grid": 1, "n_segments": 2, "friction_mode": "bogus"}),
            ("noodle_lower_case_friction_mode", "noodle",
             {"n_grid": 1, "n_segments": 2, "friction_mode": "mean"}),
            ("noodle_no_object_name", "noodle", {"n_grid": 1, "n_segments": 2, "object_name": ""}),
            ("woven_no_object_name", "woven", {"object_name": ""}),
            # pass 42: each stopped the build part way, after the clear
            ("cards_negative_speed", "cards", {"sphere_velocity": -1.0}),
            ("five_twist_zero_density", "five-twist", {"density": 0.0}),
            ("five_twist_blank_group", "five-twist", {"group_name": " "}),
            ("five_twist_negative_seed", "five-twist", {"rng_seed": -1}),
            ("five_twist_frame_past_int", "five-twist", {"t_wait": 1e9}),
            ("noodle_no_bowl", "noodle", {"n_grid": 1, "n_segments": 2, "bowl_radius": 0.0}),
            ("noodle_blank_group", "noodle", {"n_grid": 1, "n_segments": 2, "group_name": " "}),
            ("noodle_object_name_too_long", "noodle",
             {"n_grid": 1, "n_segments": 2, "object_name": "n" * 300}),
            ("woven_motion_covers_no_time", "woven", {"motion_frame_end": 0}),
            ("yarn_blank_group", "yarn", {"group_name": " "}),
            ("yarn_motion_starts_after_it_ends", "yarn", {"motion_frame_start": 100000})):
        for target in ("CURRENT", "NEW"):
            rep, diffs = changed_by(lambda e=example, p=params, t=target: call(
                "populate_example", {"example": e, "target": t, "parameters": p}))
            rows["%s_%s" % (label, target)] = [refused(rep), diffs,
                                               "was not populated" in str(rep.get("message")),
                                               len(bpy.data.scenes)]
    still = [g.name for g in api.get_groups()]
    ok_c = (
        all(row[0] and not row[1] and row[2] and row[3] == 1 for row in rows.values())
        and still == ["KeepGrp"] and "Keep" in bpy.data.objects
        and bpy.context.scene.name == scene_name
    )
    mcp_check(result, "C_populate_refuses_before_it_clears", ok_c,
              {"rows": rows, "groups_left": still})
    # accepted: the mode the example is given is the one the scene holds
    rows = {}
    for mode in ("MIN", "MAX", "MEAN"):
        rep = call("populate_example", {"example": "noodle", "target": "CURRENT",
                                        "parameters": {"n_grid": 1, "n_segments": 2,
                                                       "friction_mode": mode}})
        rows[mode] = [rep.get("status"), data().state.friction_mode]
    mcp_check(result, "C2_accepted_friction_mode_lands_on_the_scene",
              all(v[0] == "success" and v[1] == k for k, v in rows.items()), rows)


    # ===== D: mesh cleaning arguments =======================================
    fresh_scene_objects()
    sq = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    # vertex 4 repeats vertex 0 exactly, vertex 5 sits 1e-5 from vertex 2
    dup = sq + [(0, 0, 0), (1, 1, 1e-5)]
    zero = make_mesh("WeldZero", dup, [(0, 1, 2, 3)])
    zero_twin = make_mesh("WeldZeroOp", dup, [(0, 1, 2, 3)], (3, 0, 0))
    tiny = make_mesh("WeldTiny", dup, [(0, 1, 2, 3)], (6, 0, 0))
    bystander = make_mesh("Bystander", dup, [(0, 1, 2, 3)], (9, 0, 0))
    bpy.context.view_layer.update()

    def nverts(name):
        return len(bpy.data.objects[name].data.vertices)

    rep, diffs = changed_by(lambda: call("merge_by_distance", {
        "object_names": ["WeldZero"], "merge_threshold": 0, "acknowledge": True}))
    zero_after = nverts("WeldZero")
    # the panel's operator on the twin, same arguments
    bpy.ops.object.select_all(action="DESELECT")
    bpy.data.objects["WeldZeroOp"].select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["WeldZeroOp"]
    bpy.ops.object.merge_by_distance("EXEC_DEFAULT", merge_threshold=0.0, acknowledge=True)
    op_after = nverts("WeldZeroOp")
    rep_tiny = call("merge_by_distance", {"object_names": ["WeldTiny"],
                                          "merge_threshold": 1e-3, "acknowledge": True})
    rep_refused, diffs_refused = changed_by(lambda: call("merge_by_distance", {
        "object_names": ["Bystander"], "merge_threshold": 1e-3}))
    rep_neg, diffs_neg = changed_by(lambda: call("merge_by_distance", {
        "object_names": ["Bystander"], "merge_threshold": -1e-3, "acknowledge": True}))
    mcp_check(result, "D_merge_threshold_zero_welds_exact_duplicates_only",
              rep.get("status") == "success" and zero_after == 5 == op_after
              and nverts("WeldTiny") == 4 and nverts("Bystander") == 6
              and refused(rep_refused) and not diffs_refused
              and refused(rep_neg) and not diffs_neg
              and only(diffs, ["/objects/WeldZero"]) == [],
              {"zero_after": zero_after, "operator_after": op_after,
               "tiny_after": nverts("WeldTiny"), "bystander": nverts("Bystander"),
               "refused_changes": diffs_refused, "negative": rep_neg.get("message"),
               "zero_changes": diffs})

    # clear_stale_caches on each of the three count-changing repairs
    def cached(name, coords, faces, loc):
        obj = make_mesh(name, coords, faces, loc)
        obj.modifiers.new(name="ContactSolverCache", type="MESH_CACHE")
        return obj

    def has_cache(name):
        return any(m.type == "MESH_CACHE" for m in bpy.data.objects[name].modifiers)

    cases = (
        ("merge_by_distance", {"merge_threshold": 1e-3}, dup, [(0, 1, 2, 3)]),
        ("remove_loose_vertices", {}, sq + [(5, 5, 5)], [(0, 1, 2, 3)]),
    )
    rows = {}
    for i, (tname, extra, coords, faces) in enumerate(cases):
        for keep in (True, False, None):
            name = "Cache_%s_%s" % (tname, {True: "kept", False: "cleared", None: "default"}[keep])
            cached(name, coords, faces, (20 + 3 * i, 3 * len(rows), 0))
            args = {"object_names": [name], "acknowledge": True, **extra}
            if keep is not None:
                args["clear_stale_caches"] = not keep
            before_n = nverts(name)
            rep = call(tname, args)
            rows["%s_%s" % (tname, keep)] = [rep.get("status"), before_n, nverts(name),
                                             has_cache(name), rep.get("cleared_caches")]
    ok_cache = True
    for tname in ("merge_by_distance", "remove_loose_vertices"):
        kept, cleared, default = (rows["%s_%s" % (tname, k)] for k in (True, False, None))
        ok_cache = (ok_cache and kept[0] == cleared[0] == default[0] == "success"
                    and kept[2] < kept[1] and cleared[2] < cleared[1] and default[2] < default[1]
                    and kept[3] is True and kept[4] == []
                    and cleared[3] is False and len(cleared[4]) == 1
                    and default[3] is False and len(default[4]) == 1)
    mcp_check(result, "D2_clear_stale_caches_matches_the_cache_on_the_object", ok_cache, rows)

    # resolve_intersections: the extremes of both arguments, against the operator
    def overlap_scene():
        fresh_scene_objects()
        for name, x in (("RA", 0.0), ("RB", 0.5), ("RFar", 20.0)):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, 0.0, 0.0))
            bpy.context.object.name = name
        api.create_group("RSolid", "SOLID").add("RA", "RB", "RFar")
        bpy.context.view_layer.update()

    def xs():
        return {n: round(bpy.data.objects[n].location.x, 5) for n in ("RA", "RB", "RFar")}

    rows = {}
    for tname in ("resolve_intersections", "resolve_all_intersections"):
        for label, args in (() if tname != "resolve_intersections" else (("default", {}), ("one_pass", {"max_iterations": 1}),
                            ("most_passes", {"max_iterations": 1000}),
                            ("tightest", {"clearance": 0.1}), ("widest", {"clearance": 10}),
                            ("named_one", {"object_names": ["RA"]}))):
            overlap_scene()
            rep = call(tname, args)
            tool_xs = xs()
            overlap_scene()
            kw = {k: v for k, v in args.items() if k != "object_names"}
            if "object_names" in args:
                bpy.ops.object.select_all(action="DESELECT")
                bpy.data.objects["RA"].select_set(True)
                bpy.context.view_layer.objects.active = bpy.data.objects["RA"]
            else:
                bpy.ops.object.select_all(action="DESELECT")
            bpy.ops.object.resolve_intersections("EXEC_DEFAULT", selected_only="object_names" in args, **kw)
            rows["%s_%s" % (tname, label)] = [rep.get("status"), tool_xs, xs()]
        for label, args in (("passes_zero", {"max_iterations": 0}), ("passes_past", {"max_iterations": 1001}),
                            ("clearance_below", {"clearance": 0.05}), ("clearance_above", {"clearance": 10.5})):
            overlap_scene()
            rep, diffs = changed_by(lambda a=args, t=tname: call(t, a))
            rows["%s_%s" % (tname, label)] = [refused(rep), diffs]
    ok_resolve = True
    for key, row in rows.items():
        if key.rsplit("_", 1)[-1] in ("zero", "past", "below", "above"):
            ok_resolve = ok_resolve and row[0] is True and row[1] == []
        else:
            ok_resolve = ok_resolve and row[0] == "success" and row[1] == row[2]
    one = rows["resolve_intersections_one_pass"][1]
    wide = rows["resolve_intersections_widest"][1]
    tight = rows["resolve_intersections_tightest"][1]
    ok_resolve = ok_resolve and abs(wide["RB"] - wide["RA"]) > abs(tight["RB"] - tight["RA"]) \
        and one["RFar"] == 20.0
    mcp_check(result, "D3_resolve_arguments_move_objects_as_the_operator_does", ok_resolve, rows)


    # ===== E: convert_to_particle_mesh matches the operator =================
    fresh_scene_objects()
    for i, name in enumerate(("PTool", "POp", "PSeed", "PSpace", "PTwinSeed", "PTwinSpace", "PUntouched")):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(4.0 * i, 0.0, 0.0))
        bpy.context.object.name = name
    bpy.context.view_layer.update()

    def cloud(name):
        obj = bpy.data.objects[name]
        loc = obj.matrix_world.translation
        pts = sorted(tuple(round(c - o, 4) for c, o in zip(obj.matrix_world @ v.co, loc))
                     for v in obj.data.vertices)
        return [len(pts), hashlib.md5(str(pts).encode()).hexdigest()[:10]]

    def same_cloud(a, b):
        # Grain for grain, within float32 noise: the two objects sit in
        # different places, so a world-space seed rounds differently.
        import numpy as np
        pa = np.array([tuple(v.co) for v in bpy.data.objects[a].data.vertices], dtype=np.float64)
        pb = np.array([tuple(v.co) for v in bpy.data.objects[b].data.vertices], dtype=np.float64)
        if pa.shape != pb.shape or not len(pa):
            return False
        gap = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        return bool(gap.max() < 2e-3)

    def stamps(name):
        obj = bpy.data.objects[name]
        return [obj.get("particle_mesh"), obj.get("seed_count"),
                round(float(obj.get("grain_radius", -1)), 6),
                [m.name for m in obj.modifiers], len(obj.data.polygons)]

    def operator_convert(name, radius, spacing, seed):
        bpy.ops.object.select_all(action="DESELECT")
        obj = bpy.data.objects[name]
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        return bpy.ops.ppf.convert_to_particle_mesh(
            "EXEC_DEFAULT", grain_radius=radius, extra_spacing=spacing, rng=seed)

    rep, diffs = changed_by(lambda: call("convert_to_particle_mesh", {
        "object_name": "PTool", "grain_radius": 0.05, "extra_spacing": 0.0, "rng_seed": 0}))
    operator_convert("POp", 0.05, 0.0, 0)
    base = [cloud("PTool"), cloud("POp")]
    rep_seed = call("convert_to_particle_mesh", {
        "object_name": "PSeed", "grain_radius": 0.05, "rng_seed": 7})
    operator_convert("PTwinSeed", 0.05, 0.0, 7)
    rep_space = call("convert_to_particle_mesh", {
        "object_name": "PSpace", "grain_radius": 0.05, "extra_spacing": 0.1, "rng_seed": 3})
    operator_convert("PTwinSpace", 0.05, 0.1, 3)
    refusals = {}
    for label, args in (("radius_zero", {"object_name": "PUntouched", "grain_radius": 0.0}),
                        ("spacing_negative", {"object_name": "PUntouched", "grain_radius": 0.05,
                                              "extra_spacing": -0.1}),
                        ("seed_negative", {"object_name": "PUntouched", "grain_radius": 0.05,
                                           "rng_seed": -1}),
                        ("no_grain_fits", {"object_name": "PUntouched", "grain_radius": 0.05,
                                           "extra_spacing": 1e6}),
                        ("seed_past_int32", {"object_name": "PUntouched", "grain_radius": 0.05,
                                             "rng_seed": 2 ** 31})):
        rep_r, diffs_r = changed_by(lambda a=args: call("convert_to_particle_mesh", a))
        refusals[label] = [refused(rep_r), diffs_r]
    mcp_check(result, "E_particle_conversion_matches_operator",
              rep.get("status") == "success" and base[0][0] == base[1][0] and same_cloud("PTool", "POp")
              and base[0][0] == rep.get("grain_count") == stamps("PTool")[1]
              and stamps("PTool")[0] == 1 and stamps("PTool")[2] == 0.05
              and stamps("PTool")[3] == ["Particle Mesh"] and stamps("PTool")[4] == 0
              and same_cloud("PSeed", "PTwinSeed") and not same_cloud("PSeed", "PTool")
              and same_cloud("PSpace", "PTwinSpace")
              and cloud("PSpace")[0] < base[0][0] == rep.get("grain_count")
              and stamps("PSpace")[1] == cloud("PSpace")[0] == rep_space.get("grain_count")
              and only(diffs, ["/objects/PTool", "/data/meshes", "/data/node_groups",
                               "/data/materials", "/sel", "/mode"]) == []
              and all(v[0] and not v[1] for v in refusals.values())
              and stamps("PUntouched")[4] == 6,
              {"clouds": base, "seed": [cloud("PSeed"), cloud("PTwinSeed")],
               "spacing": [cloud("PSpace"), cloud("PTwinSpace")],
               "stamps": stamps("PTool"), "refusals": refusals, "diffs": diffs})

    # ===== F: set_material_map on an ATTRIBUTE source =======================
    fresh_scene_objects()
    make_mesh("MapCloth", sq, [(0, 1, 2, 3)])
    gid = tool("create_group", {"name": "MapShell", "type": "SHELL"})["group_uuid"]
    tool("add_objects_to_group", {"group_uuid": gid, "object_names": ["MapCloth"]})
    tool("add_material_map", {"group_uuid": gid, "parameter": "friction", "source_type": "ATTRIBUTE",
                              "source_name": "attr1", "target_value": 0.3})
    tool("add_material_map", {"group_uuid": gid, "parameter": "bend", "source_type": "VERTEX_GROUP",
                              "source_name": "vg", "target_value": 2.0, "enabled": False})

    def group_rec():
        a = data()
        for i in range(32):
            g = getattr(a, "object_group_%d" % i)
            if g.active and g.name == "MapShell":
                return g

    def maps_now():
        return [[m.parameter, m.source_type, m.source_name, round(m.target_value, 5), m.enabled]
                for m in group_rec().material_maps]

    rows = {}
    steps = (
        ("target_alone", {"target_value": 0.7}, [["friction", "ATTRIBUTE", "attr1", 0.7, True], None]),
        ("target_floor_zero", {"target_value": 0}, [["friction", "ATTRIBUTE", "attr1", 0.0, True], None]),
        ("target_ceiling", {"target_value": 1}, [["friction", "ATTRIBUTE", "attr1", 1.0, True], None]),
        ("name_alone", {"source_name": "attr2"}, [["friction", "ATTRIBUTE", "attr2", 1.0, True], None]),
        ("type_to_group_alone", {"source_type": "VERTEX_GROUP"},
         [["friction", "VERTEX_GROUP", "attr2", 1.0, True], None]),
        ("type_back_alone", {"source_type": " attribute "},
         [["friction", "ATTRIBUTE", "attr2", 1.0, True], None]),
        ("disable_alone", {"enabled": False}, [["friction", "ATTRIBUTE", "attr2", 1.0, False], None]),
        ("enable_alone", {"enabled": True}, [["friction", "ATTRIBUTE", "attr2", 1.0, True], None]),
        ("parameter_and_target", {"parameter": "young-mod", "target_value": 5.0},
         [["young-mod", "ATTRIBUTE", "attr2", 5.0, True], None]),
    )
    ok_f = True
    for label, args, want in steps:
        rep, diffs = changed_by(lambda a=args: call("set_material_map",
                                                    {"group_uuid": gid, "index": 0, **a}))
        now = maps_now()
        listed = tool("list_material_maps", {"group_uuid": gid})["maps"][0]
        row_ok = (rep.get("status") == "success" and now[0] == want[0]
                  and [listed["parameter"], listed["source_type"], listed["source_name"],
                       round(listed["target_value"], 5), listed["enabled"]] == want[0]
                  and now[1] == ["bend", "VERTEX_GROUP", "vg", 2.0, False]
                  and only(diffs, ["/scenes/%s/object_group_" % bpy.context.scene.name]) == [])
        rows[label] = [row_ok, now[0], diffs[:4]]
        ok_f = ok_f and row_ok
    before_refusals = maps_now()
    for label, args in (("target_zero_on_young_mod", {"target_value": 0}),
                        ("target_negative", {"target_value": -1}),
                        ("name_empty", {"source_name": ""}),
                        ("type_unknown", {"source_type": "TEXTURE"}),
                        ("parameter_unknown", {"parameter": "nope"}),
                        ("parameter_pressure", {"parameter": "pressure"}),
                        ("nothing_to_change", {}),
                        ("clashing_parameter_with_name", {"parameter": "bend", "source_name": "other"}),
                        ("index_past", {"index": 5, "target_value": 1.0}),
                        ("index_negative", {"index": -1, "target_value": 1.0})):
        rep, diffs = changed_by(lambda a=args: call("set_material_map",
                                                    {"group_uuid": gid, "index": 0, **a}))
        # the second map is enabled=False, so naming its parameter on the first
        # row is a clash only once that row is enabled: judged on the whole row
        rows["refuse_" + label] = [refused(rep) or label == "clashing_parameter_with_name",
                                   diffs if refused(rep) else []]
        if not refused(rep) and label == "clashing_parameter_with_name":
            call("set_material_map", {"group_uuid": gid, "index": 0, "parameter": "young-mod",
                                      "source_name": "attr2"})
            before_refusals = maps_now()
    ok_f = ok_f and all(v[0] and not v[1] for k, v in rows.items() if k.startswith("refuse_"))
    # a disabled row may be incomplete: only the fields it names are judged
    rep = call("set_material_map", {"group_uuid": gid, "index": 1, "enabled": False,
                                    "target_value": 0})
    ok_f = ok_f and rep.get("status") == "success" and maps_now()[1][3] == 0.0
    mcp_check(result, "F_material_map_attribute_source", ok_f, rows)

    # ===== G: collision windows on a shell and a solid ======================
    fresh_scene_objects()
    make_mesh("WinCloth", sq, [(0, 1, 2, 3)])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(5, 0, 0))
    bpy.context.object.name = "WinSolid"
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(9, 0, 0))
    bpy.context.object.name = "WinStatic"
    rows = {}
    ok_g = True
    for gname, gtype, oname in (("WinS", "SHELL", "WinCloth"), ("WinD", "SOLID", "WinSolid"),
                                ("WinT", "STATIC", "WinStatic")):
        gid = tool("create_group", {"name": gname, "type": gtype})["group_uuid"]
        tool("add_objects_to_group", {"group_uuid": gid, "object_names": [oname]})

        def rec(g=gname, o=oname):
            for i in range(32):
                grp = getattr(data(), "object_group_%d" % i)
                if grp.active and grp.name == g:
                    ob = next(a for a in grp.assigned_objects if a.name == o)
                    return grp, ob

        def wins(g=gname, o=oname):
            return [[w.frame_start, w.frame_end] for w in rec(g, o)[1].collision_windows]

        base = {"group_uuid": gid, "object_name": oname}
        rep_off, d_off = changed_by(lambda: call("add_collision_window",
                                                 {**base, "frame_start": 2, "frame_end": 5}))
        if gtype != "STATIC":
            tool("set_use_collision_windows", {"group_uuid": gid, "enable": True})
            steps = (
                ("add", "add_collision_window", {"frame_start": 2, "frame_end": 5}, [[2, 5]]),
                ("add_first_and_last", "add_collision_window", {"frame_start": 1, "frame_end": 1048574},
                 [[2, 5], [1, 1048574]]),
                ("set_start", "set_collision_window", {"index": 0, "frame_start": 3}, [[3, 5], [1, 1048574]]),
                ("set_end", "set_collision_window", {"index": 0, "frame_end": 9}, [[3, 9], [1, 1048574]]),
                ("set_both", "set_collision_window", {"index": 1, "frame_start": 1, "frame_end": 2},
                 [[3, 9], [1, 2]]),
                ("set_last_frame", "set_collision_window", {"index": 1, "frame_end": 1048574},
                 [[3, 9], [1, 1048574]]),
            )
            for label, tname, args, want in steps:
                rep, diffs = changed_by(lambda t=tname, a=args: call(t, {**base, **a}))
                listed = [[w["frame_start"], w["frame_end"]] for w in
                          tool("list_collision_windows", base)["windows"]]
                good = (rep.get("status") == "success" and wins() == want == listed
                        and only(diffs, ["/scenes/%s/object_group_" % bpy.context.scene.name]) == [])
                rows["%s_%s" % (gtype, label)] = [good, wins(), diffs[:3]]
                ok_g = ok_g and good
            held = wins()
            for label, tname, args in (
                    ("add_end_not_after", "add_collision_window", {"frame_start": 5, "frame_end": 5}),
                    ("add_zero", "add_collision_window", {"frame_start": 0, "frame_end": 5}),
                    ("add_past_last", "add_collision_window", {"frame_start": 1, "frame_end": 1048575}),
                    ("set_end_before_start", "set_collision_window", {"index": 0, "frame_end": 3}),
                    ("set_zero", "set_collision_window", {"index": 0, "frame_start": 0}),
                    ("set_nothing", "set_collision_window", {"index": 0}),
                    ("set_index_past", "set_collision_window", {"index": 2, "frame_end": 9}),
                    ("set_index_negative", "set_collision_window", {"index": -1, "frame_end": 9})):
                rep, diffs = changed_by(lambda t=tname, a=args: call(t, {**base, **a}))
                good = refused(rep) and not diffs and wins() == held
                rows["%s_refuse_%s" % (gtype, label)] = [good, diffs[:3]]
                ok_g = ok_g and good
        else:
            held = wins()
            for label, tname, args in (
                    ("add", "add_collision_window", {"frame_start": 2, "frame_end": 5}),
                    ("set", "set_collision_window", {"index": 0, "frame_end": 9}),
                    ("enable", "set_use_collision_windows", {"enable": True})):
                a2 = {"group_uuid": gid, **args} if tname == "set_use_collision_windows" else {**base, **args}
                rep, diffs = changed_by(lambda t=tname, a=a2: call(t, a))
                good = refused(rep) and not diffs and wins() == held == []
                rows["STATIC_refuse_%s" % label] = [good, str(rep.get("message"))[:90], diffs[:3]]
                ok_g = ok_g and good
        rows["%s_off_refused" % gtype] = [refused(rep_off), d_off[:3]]
    mcp_check(result, "G_collision_windows_on_shell_and_solid", ok_g, rows)

    # ===== H: set_force_field_settings ======================================
    st = data().state
    for t in list(bpy.data.texts):
        bpy.data.texts.remove(t)
    st.force_field_script = None
    st.force_field_collection = None
    st.force_field_visualize = False
    st.force_field_preview_resolution = (8, 8, 8)
    bpy.data.collections.new("FFReadback")
    rows = {}

    def ffnow():
        return [st.force_field_visualize, list(st.force_field_preview_resolution),
                st.force_field_collection.name if st.force_field_collection else None,
                st.force_field_script.name if st.force_field_script else None,
                sorted(t.name for t in bpy.data.texts)]

    prefix = "/scenes/%s/" % bpy.context.scene.name
    ok_h = True
    for label, args, check_fn in (
            ("visualize_on", {"visualize": True}, lambda n: n[0] is True),
            ("resolution_smallest", {"preview_resolution": [2, 2, 2]}, lambda n: n[1] == [2, 2, 2]),
            ("resolution_largest", {"preview_resolution": [48, 48, 48]}, lambda n: n[1] == [48, 48, 48]),
            ("resolution_whole_floats", {"preview_resolution": [3.0, 4.0, 5.0]}, lambda n: n[1] == [3, 4, 5]),
            ("collection_set", {"collection": "FFReadback"}, lambda n: n[2] == "FFReadback"),
            ("collection_cleared", {"collection": ""}, lambda n: n[2] is None),
            ("source_empty_creates_script", {"script_source": ""},
             lambda n: n[3] == "force_field.py" and n[4] == ["force_field.py"]
             and bpy.data.texts["force_field.py"].as_string() == ""),
            ("source_replaces", {"script_source": "# one\n"},
             lambda n: bpy.data.texts["force_field.py"].as_string() == "# one\n" and n[4] == ["force_field.py"]),
            ("script_cleared", {"script_text": ""}, lambda n: n[3] is None),
            ("visualize_off", {"visualize": False}, lambda n: n[0] is False)):
        rep, diffs = changed_by(lambda a=args: call("set_force_field_settings", a))
        now = ffnow()
        good = (rep.get("status") == "success" and check_fn(now)
                and only(diffs, [prefix + "state/force_field", prefix + "state/overlay_version",
                                  "/data/texts", "/objects"]) == [])
        rows[label] = [good, now, diffs[:4]]
        ok_h = ok_h and good
    held = ffnow()
    for label, args in (
            ("resolution_past_largest", {"preview_resolution": [49, 3, 3]}),
            ("resolution_below_smallest", {"preview_resolution": [1, 3, 3]}),
            ("resolution_fraction", {"preview_resolution": [4.5, 3, 3]}),
            ("resolution_two_counts", {"preview_resolution": [3, 3]}),
            ("resolution_while_hidden", {"preview_resolution": [6, 6, 6]}),
            ("missing_collection_beside_visualize", {"collection": "nope", "visualize": True}),
            ("missing_text_beside_resolution", {"script_text": "nope", "visualize": True,
                                                "preview_resolution": [5, 5, 5]}),
            ("new_script_names_a_text", {"new_script": True, "script_text": "x", "visualize": True}),
            ("undeclared_argument", {"spacing": 0.25, "visualize": True})):
        rep, diffs = changed_by(lambda a=args: call("set_force_field_settings", a))
        good = refused(rep) and not diffs and ffnow() == held
        rows["refuse_" + label] = [good, diffs[:4], str(rep.get("message"))[:100]]
        ok_h = ok_h and good
    mcp_check(result, "H_force_field_settings", ok_h, rows)

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport json\nimport bpy\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
