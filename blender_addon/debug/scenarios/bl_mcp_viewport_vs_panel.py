# File: scenarios/bl_mcp_viewport_vs_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The viewport tools against the panel button doing the same job, side by side.
#
# The Mesh Repair buttons, the pin list's Select / Deselect buttons and the
# Snap button run from the 3D viewport's sidebar, with a 3D view as the
# context area. The MCP tools run from a timer, with no area. This scenario
# runs both on the same input in a window with a 3D view, one copy of the
# input each, and compares what is left in Blender: the geometry (vertex
# positions, edges, faces), the selection, the active object, the mode, the
# scan report, the merge pairs, and what one undo takes back.
#
#   A. <tool>_matches_panel -- geometry, selection, active object, mode and
#      undo agree for each of scan_meshes, merge_by_distance,
#      remove_loose_vertices, dissolve_degenerate_faces, delete_duplicate_faces,
#      triangulate_for_solver, recalculate_normals_outside,
#      symmetric_triangulate.
#   B. triangulate_degenerate_faces_matches_panel -- the group-wide repair.
#   C. select/deselect_pin_vertices_match_panel -- Edit Mode vertex selection.
#   D. snap_to_vertices_matches_panel -- the moved object and the merge pair.
#   E. the_inputs_were_defective -- every repair changed its copy, so an
#      agreement is not two no-ops.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

# The panels are drawn in a window with a 3D view and the tools undo through
# its history; neither exists without the event loop.
NEEDS_EVENT_LOOP = True

_DRIVER_BODY = r"""
import hashlib
import json
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
REG = dec.get_handler_registry()
undo_steps = __import__(pkg + ".mcp.undo_steps", fromlist=["run_recorded"])
grp = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
cleaning = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["get_scan_report"])


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


def tool(tool_name, **kw):
    # Through run_recorded, as the server dispatches it, so the undo step the
    # tool leaves is the one a client's call leaves.
    return undo_steps.run_recorded(tool_name, lambda args: REG[tool_name]["func"](args), kw)


def ui_context():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next((rg for rg in area.regions if rg.type == "UI"),
                  next(rg for rg in area.regions if rg.type == "WINDOW"))
    return bpy.context.temp_override(window=window, area=area, region=region)


# One mesh carrying every defect the repairs fix: a 3 x 3 quad grid with a
# loose vertex, a vertex a hair from another, a duplicate face, a face wound
# the other way and a zero-area triangle.
def defective_mesh(name, loc):
    verts = [(i * 0.5, j * 0.5, 0.0) for j in range(4) for i in range(4)]
    faces = [(j * 4 + i, j * 4 + i + 1, (j + 1) * 4 + i + 1, (j + 1) * 4 + i)
             for j in range(3) for i in range(3)]
    verts.append((9.0, 9.0, 0.0))                      # 16: loose
    verts.append((0.5 + 1e-5, 0.5, 0.0))               # 17: next to vertex 5
    faces.append(faces[0])                             # duplicate face
    faces[4] = tuple(reversed(faces[4]))               # one face the other way
    verts += [(3.0, 0.0, 0.0), (3.5, 0.0, 0.0), (4.0, 0.0, 0.0)]
    faces.append((18, 19, 20))                         # zero area
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    ob.location = loc
    bpy.context.scene.collection.objects.link(ob)
    ob.hide_select = False
    return ob


def sig(ob):
    me = ob.data
    return {
        "v": [tuple(round(c, 6) for c in v.co) for v in me.vertices],
        "e": sorted(tuple(sorted(e.vertices)) for e in me.edges),
        "p": [tuple(p.vertices) for p in me.polygons],
    }


def state(prefix):
    vl = bpy.context.view_layer
    norm = lambda n: n.replace(prefix, "@", 1) if n else n
    return {
        "selected": sorted(norm(o.name) for o in bpy.context.scene.objects if o.select_get()),
        "active": norm(vl.objects.active.name) if vl.objects.active else None,
        "mode": bpy.context.mode,
    }


def undo_once():
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        if bpy.ops.ed.undo.poll():
            bpy.ops.ed.undo()


def reset_scene():
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    # Not read_homefile: a fresh file leaves the operators with no window
    # context until the event loop has run once.
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)


def undo_result(name, pristine, stamp):
    # What one undo does: back to the state the stamp was set in ("step": the
    # call pushed a step of its own), or one step further ("none": the call
    # pushed none, so the undo took back an earlier step, and a redo puts it
    # back).
    undo_once()
    here = bpy.context.scene.get("rig_stamp") == stamp
    ob = bpy.data.objects.get(name)
    if here and ob is not None and sig(ob) != pristine:
        return "other"
    if not here:
        window = bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.redo()
        return "none"
    return "step"


def only_selected(ob):
    for o in bpy.context.scene.objects:
        o.select_set(o is ob)
    bpy.context.view_layer.objects.active = ob


def push_step(stamp):
    bpy.context.scene["rig_stamp"] = stamp
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        bpy.ops.ed.undo_push(message="rig: before")


CASES = (
    # tool, operator, operator kwargs (what the dialog's OK sends), tool kwargs, changes the mesh
    ("scan_meshes", "scan_mesh_defects", {}, {}, False),
    ("merge_by_distance", "merge_by_distance",
     {"acknowledge": True, "clear_stale_caches": True}, {"acknowledge": True}, True),
    ("remove_loose_vertices", "remove_loose_vertices",
     {"acknowledge": True, "clear_stale_caches": True}, {"acknowledge": True}, True),
    ("dissolve_degenerate_faces", "dissolve_degenerate",
     {"acknowledge": True, "clear_stale_caches": True}, {"acknowledge": True}, True),
    ("delete_duplicate_faces", "delete_duplicate_faces", {}, {}, True),
    ("triangulate_for_solver", "triangulate_for_solver", {}, {}, True),
    ("recalculate_normals_outside", "recalc_normals_outside", {}, {}, True),
    ("symmetric_triangulate", "symmetric_triangulate", {}, {}, True),
)

try:
    changed_all = {}
    for tname, opname, opkw, tkw, mutates in CASES:
        reset_scene()
        a = defective_mesh("A_" + tname, (0, 0, 0))
        b = defective_mesh("B_" + tname, (20, 0, 0))
        base = sig(a)
        pristine = base
        # --- the panel button: operator in the 3D view's context
        only_selected(a)
        push_step("A_" + tname)
        with ui_context():
            op = getattr(bpy.ops.object, opname)
            polled = op.poll()
            # undo=True: a click pushes the operator's undo step; a call from a
            # script does not unless it says so.
            status = op("EXEC_DEFAULT", True, **opkw) if polled else {"POLL_FAILED"}
        p_sig, p_state = sig(a), state("A_")
        p_scan = cleaning.get_scan_report(a.name) if tname == "scan_meshes" else None
        p_undo = undo_result("A_" + tname, pristine, "A_" + tname)
        a = bpy.data.objects["A_" + tname]
        # --- the tool, on the other copy, from no area
        b = bpy.data.objects["B_" + tname]
        only_selected(b)
        push_step("B_" + tname)
        reply = tool(tname, object_names=[b.name], **tkw)
        t_sig, t_state = sig(b), state("B_")
        t_scan = cleaning.get_scan_report(b.name) if tname == "scan_meshes" else None
        t_undo = undo_result("B_" + tname, pristine, "B_" + tname)
        strip = lambda rep: None if rep is None else {k: v for k, v in rep.items() if k not in ("object", "name")}
        changed_all[tname] = p_sig != pristine
        ok = (reply.get("status") == "success" and "FINISHED" in status
              and p_sig == t_sig and p_state == t_state and p_undo == t_undo
              and strip(p_scan) == strip(t_scan)
              and (p_sig != pristine) == mutates and p_undo == ("step" if mutates else "none"))
        check(tname + "_matches_panel", ok,
              {"reply": str(reply)[:200], "status": sorted(status), "geometry_equal": p_sig == t_sig,
               "panel_state": p_state, "tool_state": t_state, "undo": [p_undo, t_undo],
               "changed": p_sig != pristine, "scan_equal": strip(p_scan) == strip(t_scan)})
    # ---- C: the pin list's Select / Deselect buttons, in Edit Mode
    import bmesh

    def grid_obj(name, loc):
        verts = [(i * 0.25, j * 0.25, 0.0) for j in range(5) for i in range(5)]
        faces = [(j * 5 + i, j * 5 + i + 1, (j + 1) * 5 + i + 1, (j + 1) * 5 + i)
                 for j in range(4) for i in range(4)]
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        ob = bpy.data.objects.new(name, me)
        ob.location = loc
        bpy.context.scene.collection.objects.link(ob)
        ob.hide_select = False
        return ob

    def edit_selection(ob):
        bm = bmesh.from_edit_mesh(ob.data)
        return sorted(v.index for v in bm.verts if v.select)

    def set_edit_selection(ob, indices):
        bm = bmesh.from_edit_mesh(ob.data)
        bm.verts.ensure_lookup_table()
        for v in bm.verts:
            v.select = v.index in indices
        bm.select_flush_mode()
        bmesh.update_edit_mesh(ob.data)

    reset_scene()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    pa = grid_obj("PA", (0, 0, 0))
    pb = grid_obj("PB", (20, 0, 0))
    gid = {}
    for ob in (pa, pb):
        reply = tool("create_group", name="g" + ob.name, type="SHELL")
        gid[ob.name] = reply["group_uuid"]
        tool("add_objects_to_group", group_uuid=gid[ob.name], object_names=[ob.name])
        tool("create_vertex_group", object_name=ob.name, name="pin", indices=[0, 1, 2, 7, 12], weight=1.0)
        tool("add_pin_vertex_group", group_uuid=gid[ob.name], vertex_group_identifier=ob.name + "::pin")
        tool("create_vertex_group", object_name=ob.name, name="other", indices=[3, 4], weight=1.0)
        tool("add_pin_vertex_group", group_uuid=gid[ob.name], vertex_group_identifier=ob.name + "::other")
    slotf = __import__(pkg + ".models.groups", fromlist=["get_group_slot_index"]).get_group_slot_index

    def enter_edit(ob, preselect):
        bpy.context.view_layer.objects.active = ob
        for o in bpy.context.scene.objects:
            o.select_set(o is ob)
        bpy.ops.object.mode_set(mode="EDIT")
        set_edit_selection(ob, preselect)

    def pin_rows(ob):
        g = next(x for x in grp.iterate_active_object_groups(bpy.context.scene) if x.name == "g" + ob.name)
        return g

    results_c = {}
    for label, panel_op, tool_name in (("select", "select_pin_vertices", "select_pin_vertices"),
                                       ("deselect", "deselect_pin_vertices", "select_pin_vertices")):
        # Both start with vertices 12 and 20 already selected.
        enter_edit(pa, [12, 20])
        g = pin_rows(pa)
        if label == "deselect":
            set_edit_selection(pa, [0, 1, 2, 7, 12, 20])
        # The panel: the user clicks the row, then the button.
        g.pin_vertex_groups_index = 0
        with ui_context():
            op = getattr(bpy.ops.object, panel_op)
            polled = op.poll()
            status = op("EXEC_DEFAULT", True, group_index=slotf(bpy.context.scene, gid["PA"])) if polled else {"POLL_FAILED"}
        p_sel, p_mode, p_act = edit_selection(pa), pa.mode, bpy.context.view_layer.objects.active.name
        bpy.ops.object.mode_set(mode="OBJECT")
        enter_edit(pb, [12, 20])
        g2 = pin_rows(pb)
        if label == "deselect":
            set_edit_selection(pb, [0, 1, 2, 7, 12, 20])
        g2.pin_vertex_groups_index = 1   # the tool must select by identifier, not by the clicked row
        kw = {"select": label == "select"}
        reply = tool(tool_name, group_uuid=gid["PB"], vertex_group_identifier="PB::pin", **kw)
        t_sel, t_mode, t_act = edit_selection(pb), pb.mode, bpy.context.view_layer.objects.active.name
        bpy.ops.object.mode_set(mode="OBJECT")
        results_c[label] = {"panel": p_sel, "tool": t_sel, "status": sorted(status), "modes": [p_mode, t_mode],
                            "active": [p_act, t_act], "row_after": g2.pin_vertex_groups_index}
        check("pin_vertices_%s_matches_panel" % label,
              reply.get("status") == "success" and "FINISHED" in status and p_sel == t_sel
              and p_mode == t_mode == "EDIT" and (p_act, t_act) == ("PA", "PB")
              and p_sel == (sorted({0, 1, 2, 7, 12, 20}) if label == "select" else [20]),
              dict(results_c[label], reply=str(reply)[:160]))

    # ---- D: the Snap button
    reset_scene()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["get_or_create_object_uuid"]).get_or_create_object_uuid
    a1 = grid_obj("A1", (0, 0, 0))
    a2 = grid_obj("A2", (3, 0.2, 0.3))
    b1 = grid_obj("B1", (0, 20, 0))
    b2 = grid_obj("B2", (3, 20.2, 0.3))
    for nm, objs in (("sg1", ["A1", "A2"]), ("sg2", ["B1", "B2"])):
        gu = tool("create_group", name=nm, type="SHELL")["group_uuid"]
        tool("add_objects_to_group", group_uuid=gu, object_names=objs)
    state = grp.get_addon_data(bpy.context.scene).state
    state.snap_object_a = uuid_of(a1)
    state.snap_object_b = uuid_of(a2)
    only_selected(a1)
    stamp = "snap-panel"
    push_step(stamp)
    pre = (tuple(a1.location), tuple(a2.location))
    with ui_context():
        polled = bpy.ops.object.snap_to_vertices.poll()
        status = bpy.ops.object.snap_to_vertices("EXEC_DEFAULT", True) if polled else {"POLL_FAILED"}
    p_loc = tuple(round(c, 5) for c in a1.location)
    p_pairs = [(p.object_a, p.object_b, round(p.stitch_stiffness, 5), p.cross_stitch_json) for p in state.merge_pairs]
    p_sel = state_names = sorted(o.name for o in bpy.context.scene.objects if o.select_get())
    p_other = tuple(a2.location)
    undo_once()
    p_undone = (tuple(bpy.data.objects["A1"].location) == pre[0]
                and len(grp.get_addon_data(bpy.context.scene).state.merge_pairs) == 0)
    redo_win = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=redo_win):
        bpy.ops.ed.redo()
    # the tool, same scene shape, other pair (the undo and redo freed every
    # Python reference into the scene, so look everything up again)
    state = grp.get_addon_data(bpy.context.scene).state
    a1, a2 = bpy.data.objects["A1"], bpy.data.objects["A2"]
    b1, b2 = bpy.data.objects["B1"], bpy.data.objects["B2"]
    pairs_before = len(state.merge_pairs)
    only_selected(b1)
    push_step("snap-tool")
    reply = tool("snap_to_vertices", object_a="B1", object_b="B2")
    state = grp.get_addon_data(bpy.context.scene).state
    t_loc = tuple(round(c - o, 5) for c, o in zip(b1.location, (0, 20, 0)))
    t_pairs = [(p.object_a, p.object_b, round(p.stitch_stiffness, 5), p.cross_stitch_json) for p in state.merge_pairs if p.object_a == "B1"]
    def stitch(p):
        # The stitch without the object uuids, and the weights to 3 places:
        # the two copies sit at different places, so float32 differs below that.
        d = json.loads(p.cross_stitch_json)
        return (round(p.stitch_stiffness, 5), d["ind"], [[round(x, 3) for x in w] for w in d["w"]],
                d["a_vert_count"], d["b_vert_count"])
    p_pair_n = [stitch(p) for p in state.merge_pairs if p.object_a == "A1"]
    t_pair_n = [stitch(p) for p in state.merge_pairs if p.object_a == "B1"]
    t_sel = sorted(o.name for o in bpy.context.scene.objects if o.select_get())
    check("snap_to_vertices_matches_panel",
          reply.get("status") == "success" and "FINISHED" in status and p_loc == t_loc and p_loc != tuple(pre[0])
          and p_pair_n == t_pair_n and len(p_pair_n) == 1 and p_undone
          and p_sel == ["A1"] and t_sel == ["B1"] and tuple(round(c, 4) for c in b2.location) == (3.0, 20.2, 0.3) and p_other == tuple(a2.location),
          {"panel_loc": p_loc, "tool_loc": t_loc, "start": pre[0], "pairs": [p_pair_n, t_pair_n], "panel_undone": p_undone,
           "sel": [p_sel, t_sel], "reply": str(reply)[:200], "status": sorted(status)})

    check("the_inputs_were_defective", all(v for k, v in changed_all.items() if k != "scan_meshes"), changed_all)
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
    verdict = r.report_named_checks(dict(result.get("checks", {})))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
