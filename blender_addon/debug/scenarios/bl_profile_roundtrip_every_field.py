# File: scenarios/bl_profile_roundtrip_every_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A profile written by the panel loads over MCP, and one written by MCP opens
# in the panel, with every field the entry holds read back as it was saved.
# A SCENE entry did not hold a collider's Thickness, Active Duration and
# Active Until, and loading it rebuilds the colliders, so each load put them
# back to their defaults (1 m, off, 60). The pin profile operators and the
# pin operation clipboard of a rigid (PDRD) or STATIC group, which the panel
# draws for neither and MCP refuses, saved, opened and pasted when a script
# ran them.
#
# Assertions:
#   A. scene_roundtrip -- every SCENE field, every invisible collider field
#      (Thickness and the active duration included) and every dynamic
#      parameter keyframe field, set off its default, reads back the same
#      after a panel Save then MCP load_profile, and after MCP save_profile
#      then the panel's Open.
#   B. material_roundtrip -- the same for every MATERIAL field.
#   C. pin_roundtrip -- the same for every field of one pin operation of
#      each type.
#   D. connection_roundtrip -- the same for every CONNECTION field.
#   E. rigid_pin_profile_refused -- on a PDRD and a STATIC group, the panel's
#      Save, Open and Reload pin profile, the pin profile dropdown, and Copy
#      and Paste of pin operations are refused with MCP's text (load_profile's,
#      copy_pin_operations') and change nothing; the same operators on a SHELL group's pin succeed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server and its panel operators; never asks the
# solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    def run_op(op, **kw):
        try:
            return sorted(op("EXEC_DEFAULT", **kw)), ""
        except RuntimeError as exc:
            return ["RAISED"], str(exc)

    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    gate = __import__(pkg + ".core.profile_gate", fromlist=["FIELDS"]) \
        if _has_module(pkg + ".core.profile_gate") else None
    selection = __import__(pkg + ".ui.profile_selection", fromlist=["row_refusal"]) \
        if _has_module(pkg + ".ui.profile_selection") else None
    root = groups.get_addon_data(bpy.context.scene)
    state = root.state
    ssh = root.ssh_state

    def nondefault(owner, name, k):
        p = owner.bl_rna.properties[name]
        cur = getattr(owner, name)
        if p.type == "BOOLEAN":
            return [not v for v in cur] if p.array_length else (not cur)
        if p.type == "ENUM":
            ids = [i.identifier for i in p.enum_items if i.identifier != cur]
            return ids[-1] if ids else cur
        if p.type == "STRING":
            return "rt-" + name
        lo = max(p.soft_min, p.hard_min)
        hi = min(p.soft_max, p.hard_max, 1.0e6)
        def pick(c):
            v = c + (hi - c) / k if hi - c > 1e-6 else c - (c - lo) / k
            if p.type == "INT":
                v = int(round(v))
                if v == c:
                    v = c + 1 if c + 1 <= hi else c - 1
                return v
            return round(v, 3)
        return [pick(c) for c in cur] if p.array_length else pick(cur)

    def val(v):
        if hasattr(v, "__len__") and not isinstance(v, str):
            return [round(x, 4) if isinstance(x, float) else x for x in v]
        return round(v, 4) if isinstance(v, float) else v

    def plain_names(rna, skip=()):
        return [p.identifier for p in rna.properties
                if p.identifier != "rna_type" and p.identifier not in skip
                and not p.is_readonly and p.type not in ("POINTER", "COLLECTION")]

    def snap_item(item, skip=()):
        return {n: val(getattr(item, n)) for n in plain_names(item.bl_rna, skip)}

    def snap_rows(coll, skip=(), nested=None):
        rows = []
        for it in coll:
            d = snap_item(it, skip)
            if nested:
                d[nested] = [snap_item(k, ("name",)) for k in getattr(it, nested)]
            rows.append(d)
        return rows

    def diff(a, b, path=""):
        out = []
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                out += diff(a.get(key, "<none>"), b.get(key, "<none>"), path + "." + str(key))
        elif (isinstance(a, list) and isinstance(b, list) and a
              and isinstance(a[0], (dict, list))):
            if len(a) != len(b):
                return [(path, "rows", len(a), len(b))]
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, "%s[%d]" % (path, i))
        elif a != b:
            out.append((path, a, b))
        return out

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    def sheet(name):
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = name
        obj.vertex_groups.new(name="Edge").add([0], 1.0, "REPLACE")
        return obj

    def make_group(kind, label, obj_name):
        sheet(obj_name)
        uuid = call("create_group", {"name": label, "type": kind})["group_uuid"]
        call("add_objects_to_group", {"group_uuid": uuid, "object_names": [obj_name]})
        index = [i for i in range(64)
                 if getattr(root, "object_group_%d" % i, None) is not None
                 and getattr(root, "object_group_%d" % i).uuid == uuid][0]
        return uuid, index, getattr(root, "object_group_%d" % index)

    cloth, ci, group = make_group("SHELL", "Cloth", "Sheet")
    pin_args = {"group_uuid": cloth, "vertex_group_identifier": "Sheet::Edge"}
    call("add_pin_vertex_group", pin_args)
    group.pin_vertex_groups_index = 0
    pin = group.pin_vertex_groups[0]

    work = tempfile.mkdtemp(prefix="ppf_profile_roundtrip_")

    def path(name):
        return os.path.join(work, name)

    def both_ways(kind, setup, snap, clear, owner, path_prop, panel_save, panel_open,
                  args, k_panel, k_mcp):
        out = {}
        setup(k_panel)
        before = snap()
        setattr(owner, path_prop, "")
        saved = run_op(panel_save, filepath=path(kind + "_panel.toml"), entry_name="P",
                       **({} if kind in ("SCENE", "CONNECTION") else {"group_index": ci}))
        clear()
        loaded = call("load_profile", dict(args, kind=kind, name="P",
                                           path=path(kind + "_panel.toml")))
        out["panel_to_mcp"] = {"saved": saved, "loaded": loaded.get("status"),
                               "message": loaded.get("message", "")[:300],
                               "diff": diff(before, snap())}
        setup(k_mcp)
        before = snap()
        saved = call("save_profile", dict(args, kind=kind, name="M",
                                          path=path(kind + "_mcp.toml")))
        clear()
        setattr(owner, path_prop, "")
        opened = run_op(panel_open, filepath=path(kind + "_mcp.toml"),
                        **({} if kind in ("SCENE", "CONNECTION") else {"group_index": ci}))
        out["mcp_to_panel"] = {"saved": saved.get("status"), "opened": opened,
                               "diff": diff(before, snap())}
        ok = all(not v["diff"] for v in out.values()) \
            and out["panel_to_mcp"]["saved"][0] == ["FINISHED"] \
            and out["panel_to_mcp"]["loaded"] == "success" \
            and out["mcp_to_panel"]["saved"] == "success" \
            and out["mcp_to_panel"]["opened"][0] == ["FINISHED"]
        return ok, out

    # A
    scene_fields = sorted(set(gate.FIELDS["SCENE"].values())) if gate else [
        "frame_count", "step_size", "air_density", "air_friction", "gravity_3d"]
    collider_skip = ("collider_type", "keyframes_index", "show_preview")
    key_skip = ("frame", "use_hold", "name")
    param_types = [i.identifier for i in state.bl_rna.properties["dyn_params"]
                   .fixed_type.properties["param_type"].enum_items]

    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])

    def scene_setup(k):
        for n in scene_fields:
            setattr(state, n, nondefault(state, n, k))
        state.invisible_colliders.clear()
        for ctype in ("WALL", "SPHERE"):
            c = state.invisible_colliders.add()
            c.collider_type = ctype
            for n in plain_names(c.bl_rna, collider_skip):
                setattr(c, n, nondefault(c, n, k))
            c.keyframes.add().frame = 1
            key = c.keyframes.add()
            key.frame = 9
            for n in plain_names(key.bl_rna, key_skip):
                setattr(key, n, nondefault(key, n, k))
        scene = bpy.context.scene
        scene.animation_data_clear()
        # A profile carries a schedule from the starting frame on.
        encoder = __import__(pkg + ".core.encoder", fromlist=["resolve_start_frame"])
        first = encoder.resolve_start_frame(state)
        scene.frame_set(first)
        later = {
            "gravity_3d": (0.5 * k, 0.25, -3.0 - k),
            "wind_direction": (1.0, 0.5 * k, 0.25),
            "wind_strength": 2.0 + k,
            "air_density": 0.001 + 0.0005 * k,
            "air_friction": 0.05 * k,
            "vertex_air_damp": 0.001 * k,
            "step_size": 0.002 + 0.0005 * k,
        }
        for ptype in param_types:
            for prop in schedule.param_props(ptype):
                state.keyframe_insert(prop, frame=first)
                setattr(state, prop, later[prop])
                state.keyframe_insert(prop, frame=first + 6)
        for curve in utils.get_id_fcurves(scene):
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
        scene.frame_set(first + 6)
        scene.frame_set(first)

    # The fields a collider or a parameter keyframe of another type has but
    # does not use, which an entry does not hold.
    wall_unused = ("radius", "hemisphere", "invert")

    def scene_snap():
        colliders = snap_rows(state.invisible_colliders,
                              ("keyframes_index", "show_preview"), "keyframes")
        for row in colliders:
            unused = wall_unused if row["collider_type"] == "WALL" else ("normal",)
            for n in unused:
                row.pop(n)
            if row["collider_type"] == "WALL":
                for key in row["keyframes"]:
                    key.pop("radius")
        def rounded(v):
            return ([round(x, 5) for x in v] if isinstance(v, list)
                    else round(v, 5) if isinstance(v, float) else v)

        dyn = [{"param_type": t, "keyframes": [
                    {n: rounded(v) for n, v in key.items()}
                    for key in schedule.keyframes(bpy.context.scene, state, t)]}
               for t in param_types]
        return {"fields": {n: val(getattr(state, n)) for n in scene_fields},
                "colliders": colliders, "dyn": dyn}

    def scene_clear():
        for n in scene_fields:
            state.property_unset(n)
        state.invisible_colliders.clear()
        bpy.context.scene.animation_data_clear()

    ok, detail = both_ways("SCENE", scene_setup, scene_snap, scene_clear, state,
                           "scene_profile_path", bpy.ops.scene.save_scene_profile,
                           bpy.ops.scene.open_scene_profile, {}, 3, 5)
    mcp_check(result, "A_scene_roundtrip", ok and gate is not None, detail)

    # B
    material_fields = sorted(set(gate.FIELDS["MATERIAL"].values())) if gate else ["friction"]
    material_order = ["object_type"] + [n for n in material_fields if n != "object_type"]

    def material_setup(k):
        for n in material_order:
            setattr(group, n, nondefault(group, n, k))

    def material_snap():
        # A SAND group is never offered the two switches below, so a load
        # leaves them as they are (bl_sand_unoffered_kept_off): they are
        # not part of what a SAND entry round-trips.
        skipped = (("allow_existing_intersection", "allow_rest_proximity")
                   if group.object_type == "SAND" else ())
        return {n: val(getattr(group, n)) for n in material_fields
                if n not in skipped}

    def material_clear():
        for n in material_fields:
            group.property_unset(n)

    ok, detail = both_ways("MATERIAL", material_setup, material_snap, material_clear, group,
                           "material_profile_path", bpy.ops.object.save_material_profile,
                           bpy.ops.object.open_material_profile, {"group_uuid": cloth}, 7, 5)
    mcp_check(result, "B_material_roundtrip", ok, detail)
    group.object_type = "SHELL"

    # C
    op_skip = ("name", "op_type", "show_max_towards_scale", "show_max_towards_spin",
               "show_overlay", "show_vertex_scale", "show_vertex_spin",
               "from_graph")  # Apply's mark, which no profile carries.
    op_types = [i.identifier for i in pin.bl_rna.properties["operations"]
                .fixed_type.properties["op_type"].enum_items if i.identifier != "EMBEDDED_MOVE"]

    def pin_setup(k):
        pin.operations.clear()
        for t in op_types:
            op = pin.operations.add()
            op.op_type = t
            for n in plain_names(op.bl_rna, op_skip):
                setattr(op, n, nondefault(op, n, k))
            # A VERTEX center names a vertex of the pin's object, which a
            # load refuses otherwise: one of the sheet's, other than unset.
            for n in ("spin_center_vertex", "scale_center_vertex"):
                setattr(op, n, k % len(bpy.data.objects["Sheet"].data.vertices))

    def pin_snap():
        return snap_rows(pin.operations, op_skip[:1] + op_skip[2:])

    ok, detail = both_ways("PIN", pin_setup, pin_snap, pin.operations.clear, group,
                           "pin_profile_path", bpy.ops.object.save_pin_profile,
                           bpy.ops.object.open_pin_profile, dict(pin_args), 9, 4)
    mcp_check(result, "C_pin_roundtrip", ok, detail)

    # D
    connection_fields = sorted(set(gate.FIELDS["CONNECTION"].values())) if gate else ["host"]

    def connection_setup(k):
        ssh.server_type = "CUSTOM"
        for n in connection_fields:
            setattr(ssh, n, nondefault(ssh, n, k))

    def connection_snap():
        return {n: val(getattr(ssh, n)) for n in connection_fields + ["server_type"]}

    def connection_clear():
        for n in connection_fields:
            ssh.property_unset(n)
        ssh.server_type = "DOCKER"

    ok, detail = both_ways("CONNECTION", connection_setup, connection_snap, connection_clear,
                           ssh, "profile_path", bpy.ops.ssh.save_profile,
                           bpy.ops.ssh.open_profile, {}, 7, 5)
    mcp_check(result, "D_connection_roundtrip", ok, detail)

    # E: a SHELL pin is the accept case; PDRD and STATIC are refused.
    good_file = path("pin_good.toml")
    with open(good_file, "w", encoding="utf-8") as f:
        f.write('[[good.operations]]\nop_type = "MOVE_BY"\nframe_start = 2\n')
    e = {}
    e_ok = True
    for kind, label, obj_name in (("SHELL", "Accept", "AcceptSheet"),
                                  ("PDRD", "Rigid", "RigidSheet"),
                                  ("STATIC", "Wall", "WallSheet")):
        uuid, gi, grp = make_group(kind, label, obj_name)
        if kind == "STATIC":
            # MCP and the panel refuse a pin on a STATIC group; one an
            # older add-on left in a .blend is what a script can reach.
            p_item = grp.pin_vertex_groups.add()
            p_item.name = "[%s][Edge]" % obj_name
        else:
            call("add_pin_vertex_group", {"group_uuid": uuid,
                                          "vertex_group_identifier": obj_name + "::Edge"})
            p_item = grp.pin_vertex_groups[0]
        grp.pin_vertex_groups_index = 0
        mcp_says = call("load_profile", {"kind": "PIN", "name": "good", "path": good_file,
                                         "group_uuid": uuid,
                                         "vertex_group_identifier": obj_name + "::Edge"})
        wanted = mcp_says.get("error") or mcp_says.get("message", "")
        clip_says = call("copy_pin_operations", {"group_uuid": uuid,
                                                 "vertex_group_identifier": obj_name + "::Edge"})
        wanted_clip = clip_says.get("error") or clip_says.get("message", "")
        row = {"mcp": wanted[:200], "mcp_clipboard": wanted_clip[:200]}
        grp.pin_profile_path = ""
        row["save"] = run_op(bpy.ops.object.save_pin_profile,
                             filepath=path("pin_%s.toml" % kind), entry_name="S", group_index=gi)
        row["save_file"] = os.path.exists(path("pin_%s.toml" % kind))
        row["open"] = run_op(bpy.ops.object.open_pin_profile, filepath=good_file, group_index=gi)
        row["ops_after_open"] = len(p_item.operations)
        grp.pin_profile_path = good_file
        p_item.operations.clear()
        grp.pin_profile_selection = "good"
        row["dropdown"] = (selection.row_refusal(grp, "pin_profile_selection")
                           if selection is not None else None) or ""
        row["ops_after_dropdown"] = len(p_item.operations)
        row["reload"] = run_op(bpy.ops.object.reload_pin_profile, group_index=gi)
        row["ops_after_reload"] = len(p_item.operations)
        p_item.operations.clear()
        p_item.operations.add().op_type = "MOVE_BY"
        row["copy"] = run_op(bpy.ops.object.copy_pin_ops, group_index=gi)
        bpy.context.window_manager.pin_ops_clipboard.operations.clear()
        bpy.context.window_manager.pin_ops_clipboard.operations.add().op_type = "MOVE_BY"
        p_item.operations.clear()
        row["paste"] = run_op(bpy.ops.object.paste_pin_ops, group_index=gi)
        row["ops_after_paste"] = len(p_item.operations)
        if kind == "SHELL":
            good = (mcp_says.get("status") == "success" and clip_says.get("status") == "success" and row["save"][0] == ["FINISHED"]
                    and row["save_file"] and row["open"][0] == ["FINISHED"]
                    and row["ops_after_open"] == 1 and row["ops_after_dropdown"] == 1
                    and row["reload"][0] == ["FINISHED"] and row["copy"][0] == ["FINISHED"]
                    and row["paste"][0] == ["FINISHED"] and row["ops_after_paste"] == 1)
        else:
            # Save, Copy and Paste report the refusal as an ERROR, which an
            # EXEC_DEFAULT call raises; Open binds the file, as it does for a
            # bad first entry, and leaves the dropdown on NONE; Reload of an
            # entry the dropdown refused has nothing selected to apply.
            good = (mcp_says.get("status") != "success" and bool(wanted)
                    and clip_says.get("status") != "success" and bool(wanted_clip)
                    and row["save"][0] == ["RAISED"] and wanted in row["save"][1]
                    and all(row[k][0] == ["RAISED"] and wanted_clip in row[k][1]
                            for k in ("copy", "paste"))
                    and wanted in row["dropdown"]
                    and row["reload"][0] in (["CANCELLED"], ["RAISED"])
                    and grp.pin_profile_selection == "NONE"
                    and not row["save_file"] and row["ops_after_open"] == 0
                    and row["ops_after_dropdown"] == 0 and row["ops_after_reload"] == 0
                    and row["ops_after_paste"] == 0)
        e[kind] = dict(row, good=good)
        e_ok = e_ok and good
    mcp_check(result, "E_rigid_pin_profile_refused", e_ok, e)

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_HELPERS = r"""
def _has_module(name):
    import importlib.util
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _HELPERS + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    if result.get("errors"):
        return {"status": "fail", "violations": result["errors"][:4]}
    return r.report_named_checks(result.get("checks", {}))
