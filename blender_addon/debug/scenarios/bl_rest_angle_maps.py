# File: scenarios/bl_rest_angle_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Rest Angle Maps: from the panel's buttons, the tools and the node editor to
# what the scene carries and what the cloth does.
#
# Subtests:
#   A. ``still_map_is_one_key``: a random map is sent once, on inner edges,
#      the same again for the same seed and also after the cloth was moved.
#   P. ``long_wrinkles``: they run along their direction in the UV map, the
#      same in Edit Mode, and a mesh without a UV map is refused.
#   B. ``sources_and_folds``: an edge attribute arrives in its own degrees, a
#      fold line keeps its angle, and a mask limits the map.
#   C. ``strength_over_time``: two maps that cross-fade send few keys at the
#      right seconds, and removing the first leaves the second its keys.
#   D. ``refusals``: a missing group, too much angle, a driver on a map in use
#      but not on one switched off, wrinkles finer than the mesh, faces turned
#      over, and Bend Plasticity with a keyed strength.
#   E. ``buttons``: add, New Seed, Ease In Wrinkles and remove.
#   F. ``nodes``: a graph sets the maps with a strength that follows frames,
#      does nothing when applied again, is read back from the scene, and
#      clears what it set.
#   H. ``names_apart``: a name taken gets a number, and the buttons act on
#      their own row.
#   I. ``shared_keys``: a copy that shares its action is refused a change of
#      keys, by name, and the other object keeps its own.
#   J. ``keys_and_strength``: a muted curve refuses a key and writes none,
#      Ease In refuses a strength of 0, and clearing keys leaves the highest.
#   K. ``drivers_follow``: the driver of a later map moves up with it.
#   L. ``group_retyped``: a graph that makes the group SOLID is refused for its
#      map, line and fold nodes, and warned of maps no node made.
#   G. ``wrinkles_in_the_run``: free cloth takes the wrinkles of its map over
#      time, and one without stays flat.
#   M. ``edit_mode``: a button leaves Edit Mode, one undo takes its map back,
#      and a tool is refused there.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
# Its Edit Mode check calls an operator over a 3D viewport and then undoes:
# a background Blender on Windows dies there with an access violation.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 13

try:
    dh = DriverHelpers(pkg, result)
    ops = __import__(pkg + ".mesh_ops.angle_map_ops", fromlist=["x"])
    transform = __import__(pkg + ".core.transform", fromlist=["x"])
    registry = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()

    run_inline = __import__(pkg + ".mcp.deferred", fromlist=["x"]).run_inline

    def call(tool, /, **args):
        func = registry[tool]["func"]
        return run_inline(getattr(func, "_original_func", func)(**args))

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    sheets = []
    for name, y in (("Wrinkled", 0.0), ("Plain", 3.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=14, y_subdivisions=14, size=1.0, location=(0.0, y, 0.0))
        bpy.context.object.name = name
        sheets.append(bpy.context.object)
    cloth, plain = sheets
    bpy.context.view_layer.update()
    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "rest_angle_maps.blend")
    root = dh.configure_state(project_name="rest_angle_maps", frame_count=FRAME_COUNT, frame_rate=30)
    group = solver.create_group("Cloth", "SHELL")
    group.add("Wrinkled")
    group.add("Plain")
    slot = dh.groups.get_active_group_by_uuid(bpy.context.scene, group.uuid)

    def curves_of(obj):
        return __import__(pkg + ".core.utils", fromlist=["x"]).get_id_fcurves(obj)

    def sent(obj=None):
        obj = obj or cloth
        obj.data.calc_loop_triangles()
        tri = np.array([t.vertices for t in obj.data.loop_triangles])
        vert = np.array([v.co for v in obj.data.vertices])
        return ops.payload(slot, obj, vert, tri, transform.world_matrix(obj), root.state)

    def refused(act):
        try:
            act()
            return ""
        except Exception as exc:
            return str(exc)

    # ----- A
    solver.add_rest_angle_map("Wrinkled", name="Soft", height=0.02, size=0.4, seed=5)
    first, again = sent(), sent()
    cloth.location.x, cloth.rotation_euler.z = 2.0, 0.7
    bpy.context.view_layer.update()
    moved = sent()
    cloth.location.x, cloth.rotation_euler.z = 0.0, 0.0
    bpy.context.view_layer.update()
    ops.set_map(bpy.context.scene, cloth, "Soft", seed=6)
    other = sent()
    dh.record("A_still_map_is_one_key",
              first["angle_time"].tolist() == [0.0] and first["angle_value"].shape == (1, len(first["angle_edge"]))
              and first["angle_edge"].dtype == np.uint32 and first["angle_value"].dtype == np.float32
              and np.array_equal(first["angle_value"], again["angle_value"])
              and np.allclose(first["angle_value"], moved["angle_value"], atol=1e-2)
              and first["angle_value"].std() > 0.5
              and not np.allclose(first["angle_value"], other["angle_value"], atol=0.1),
              {"edges": len(first["angle_edge"]), "std": float(first["angle_value"].std())})

    # ----- P
    def steepness():  # The mean angle of the edges along x and along y.
        got = sent()
        ends = np.array([v.co for v in cloth.data.vertices])[got["angle_edge"].astype(int)]
        way = np.abs(ends[:, 1] - ends[:, 0])
        bend = np.abs(got["angle_value"][0])
        return [float(bend[way[:, k] > 100.0 * way[:, 1 - k]].mean()) for k in (0, 1)]

    while cloth.data.uv_layers:
        cloth.data.uv_layers.remove(cloth.data.uv_layers[0])
    unmapped = refused(lambda: ops.set_map(bpy.context.scene, cloth, "Soft", elongation=5.0))
    kept = cloth.ppf_angle_maps[0].elongation
    flat = cloth.data.uv_layers.new(name="Flat")
    for loop, row in zip(cloth.data.loops, flat.data):
        row.uv = [0.3 * c for c in cloth.data.vertices[loop.vertex_index].co[:2]]
    solver.set_rest_angle_map("Wrinkled", "Soft", elongation=5.0, direction=0.0)
    along_u, before_edit = steepness(), sent()
    bpy.context.view_layer.objects.active = cloth
    bpy.ops.object.mode_set(mode="EDIT")
    in_edit = sent()
    bpy.ops.object.mode_set(mode="OBJECT")
    solver.set_rest_angle_map("Wrinkled", "Soft", direction=90.0)
    along_v = steepness()
    cloth.data.uv_layers.remove(cloth.data.uv_layers["Flat"])
    at_transfer = refused(sent)
    dh.record("P_long_wrinkles",
              "UV map" in unmapped and kept == 1.0 and "UV map" in at_transfer
              and along_u[0] > 2.0 * along_u[1] and along_v[1] > 2.0 * along_v[0]
              and np.allclose(before_edit["angle_value"], in_edit["angle_value"], atol=1e-3),
              {"unmapped": unmapped, "at_transfer": at_transfer, "along_u": along_u, "along_v": along_v})

    # ----- B
    solver.remove_rest_angle_map("Wrinkled", "Soft")
    inner = [e for e in cloth.data.edges
             if all(abs(c) < 0.45 for v in e.vertices for c in cloth.data.vertices[v].co[:2])]
    held = cloth.data.attributes.new("Bends", "FLOAT", "EDGE")
    for e, degrees in zip(inner[:3], (12.0, -7.0, 30.0)):
        held.data[e.index].value = degrees
    want = {tuple(sorted(e.vertices)): d for e, d in zip(inner[:3], (12.0, -7.0, 30.0))}

    def got(p):
        return {tuple(sorted(e)): round(float(v), 3)
                for e, v in zip(p["angle_edge"].tolist(), p["angle_value"][0])} if p else {}
    solver.add_rest_angle_map("Wrinkled", "EDGE_ATTRIBUTE", name="Exact", source_name="Bends")
    exact = got(sent())
    folded = list(inner[2].vertices)
    call("set_fold_lines", group_uuid=group.uuid, object_name="Wrinkled", runs=[folded], angle=90.0)
    kept = got(sent())
    solver.set_rest_angle_map("Wrinkled", "Exact", keep_folds=False)
    not_kept = got(sent())
    call("set_fold_lines", group_uuid=group.uuid, object_name="Wrinkled", runs=[], replace=True)
    mask = cloth.vertex_groups.new(name="Here")
    mask.add(list(inner[0].vertices), 1.0, "REPLACE")
    solver.set_rest_angle_map("Wrinkled", "Exact", mask="Here")
    masked = got(sent())
    first_edge = tuple(sorted(inner[0].vertices))
    dh.record("B_sources_and_folds",
              exact == want and not_kept == want
              and kept == {k: v for k, v in want.items() if k != tuple(sorted(folded))}
              and masked.get(first_edge) == 12.0 and tuple(sorted(folded)) not in masked,
              {"exact": str(exact), "kept": str(kept), "masked": str(masked)})
    solver.remove_rest_angle_map("Wrinkled", "Exact")

    # ----- C
    for name, seed, keys in (("One", 1, [(1, 1.0), (7, 0.0)]), ("Two", 2, [(1, 0.0), (7, 1.0)])):
        solver.add_rest_angle_map("Wrinkled", name=name, seed=seed, height=0.02, size=0.4, strength_keys=keys)
    fade = sent()
    rows = solver.get_rest_angle_maps("Wrinkled")
    solver.remove_rest_angle_map("Wrinkled", "One")
    left = solver.get_rest_angle_maps("Wrinkled")
    alone = sent()
    dh.record("C_strength_over_time",
              2 <= len(fade["angle_time"]) <= 3 and np.allclose(fade["angle_time"][:2], [0.0, 0.2], atol=1e-5)
              and rows[0]["strength"] is None and rows[1]["strength_keys"] == [[1.0, 0.0], [7.0, 1.0]]
              and [m["name"] for m in left] == ["Two"] and left[0]["strength_keys"] == rows[1]["strength_keys"]
              and np.abs(alone["angle_value"][0]).max() < 1e-6 and np.abs(alone["angle_value"][1]).max() > 1.0,
              {"times": fade["angle_time"].tolist(), "rows": str(rows), "left": str(left)})

    # ----- D
    slot.enable_bend_plasticity = True
    plastic = refused(dh.encode_payload)
    slot.enable_bend_plasticity = False
    missing = refused(lambda: solver.add_rest_angle_map("Wrinkled", "VERTEX_GROUP", source_name="Nowhere"))
    solver.set_rest_angle_map("Wrinkled", "Two", strength=10.0, height=1.0, size=0.35)
    much = refused(sent)
    solver.set_rest_angle_map("Wrinkled", "Two", strength=1.0, height=0.02, size=0.4)
    cloth.driver_add("ppf_angle_maps[0].strength")
    driven = refused(sent)
    cloth.driver_remove("ppf_angle_maps[0].strength")
    cloth.driver_add("ppf_angle_maps[0].strength")
    solver.set_rest_angle_map("Wrinkled", "Two", enabled=False)
    idle_driver = refused(sent)
    cloth.driver_remove("ppf_angle_maps[0].strength")
    solver.set_rest_angle_map("Wrinkled", "Two", enabled=True, strength=1.0)
    fine = refused(lambda: solver.add_rest_angle_map("Wrinkled", name="Fine", size=0.1))
    cloth.ppf_angle_maps[0].size = 0.1
    fine_sent = refused(sent)
    cloth.ppf_angle_maps[0].size = 0.4
    fitted = call("add_rest_angle_map", object_name="Wrinkled", name="Fitted")
    fitted_sent = refused(sent)
    solver.remove_rest_angle_map("Wrinkled", "Fitted")
    for face in cloth.data.polygons:
        if face.center.x > 0.0:
            face.flip()
    turned = refused(sent)
    for face in cloth.data.polygons:
        if face.center.x > 0.0:
            face.flip()
    dh.record("D2_fit_and_sides", idle_driver == "" and "0.1" in fine and "too fine" in fine_sent
              and 0.3 < fitted["size"] < 0.6 and abs(fitted["height"] - fitted["size"] / 20) < 1e-5
              and fitted_sent == "" and "Recalculate" in turned and refused(sent) == "",
              {"idle": idle_driver, "fine": fine, "fine_sent": fine_sent, "fitted": str(fitted),
               "fitted_sent": fitted_sent, "turned": turned})
    dh.record("D_refusals", "Bend Plasticity" in plastic and "Nowhere" in missing and "180" in much
              and "driver" in driven and len(cloth.ppf_angle_maps) == 1,
              {"plastic": plastic, "missing": missing, "much": much, "driven": driven})
    solver.remove_rest_angle_map("Wrinkled", "Two")

    # ----- E
    bpy.ops.object.select_all(action="DESELECT")
    cloth.select_set(True)
    bpy.context.view_layer.objects.active = cloth
    bpy.ops.object.angle_map_add(source_type="RANDOM")
    bpy.ops.object.angle_map_add(source_type="VERTEX_GROUP")
    kinds = [(m.source_type, m.source_name) for m in cloth.ppf_angle_maps]
    before = cloth.ppf_angle_maps[0].seed
    # The sheet's edges are about 0.08 long, too long for the default size.
    fits = 0.3 < cloth.ppf_angle_maps[0].size < 0.6
    bpy.ops.object.angle_map_new_seed(index=0)
    bpy.ops.object.angle_map_ease_in(index=0)
    eased = solver.get_rest_angle_maps("Wrinkled")[0]["strength_keys"]
    seed = cloth.ppf_angle_maps[0].seed
    bpy.ops.object.angle_map_remove(index=1)
    bpy.ops.object.angle_map_remove(index=0)
    curves = curves_of(cloth)
    dh.record("E_buttons", kinds == [("RANDOM", ""), ("VERTEX_GROUP", "Here")] and seed != before and fits
              and eased == [[1.0, 0.0], [31.0, 1.0]] and not len(cloth.ppf_angle_maps) and not len(curves),
              {"kinds": str(kinds), "eased": str(eased), "curves": len(curves)})

    # ----- F
    def maps():
        return solver.get_rest_angle_maps("Wrinkled")
    solver.add_rest_angle_map("Wrinkled", name="Soft", height=0.04, size=0.4, seed=5,
                              strength_keys=[(1, 0.0), (7, 1.0)])
    solver.add_rest_angle_map("Wrinkled", name="Still", height=0.001, size=0.5)
    start = maps()
    call("node_graph_from_scene", name="Maps")
    graph = call("get_node_graph", name="Maps")["graph"]
    kinds = [n["type"] for n in graph["nodes"]]
    call("apply_node_graph", name="Maps", allow_cache_loss=True)
    adopted = maps()
    ids = [n["id"] for n in graph["nodes"] if n["type"] == "rest_angle_map"]
    for name in ("Soft", "Still"):
        solver.remove_rest_angle_map("Wrinkled", name)
    call("apply_node_graph", name="Maps", allow_cache_loss=True)
    rebuilt = maps()
    idle = call("check_node_graph", name="Maps")
    call("edit_node_graph", name="Maps", edits=[{"op": "remove", "id": i} for i in ids])
    call("apply_node_graph", name="Maps", allow_cache_loss=True)
    dh.record("F_nodes", kinds.count("rest_angle_map") == 2 and "keyframes" in kinds
              and adopted == start and rebuilt == start and not idle.get("changes") and maps() == [],
              {"kinds": kinds, "start": str(start), "adopted": str(adopted), "rebuilt": str(rebuilt),
               "idle": str(idle)[:600], "end": str(maps())})

    # ----- H
    scene = bpy.context.scene
    ops.add_map(scene, cloth, name="X", seed=1, strength_keys=[(1, 0.0), (9, 1.0)])
    ops.add_map(scene, cloth, name="Y", seed=2)
    cloth.ppf_angle_maps[1].name = "X"
    named = [m.name for m in cloth.ppf_angle_maps]
    bpy.ops.object.angle_map_remove(index=1)
    left = maps()
    dh.record("H_names_apart", named == ["X", "X 2"] and [(m["name"], m["seed"]) for m in left] == [("X", 1)]
              and len(left[0]["strength_keys"]) == 2, {"named": named, "left": str(left)})

    # ----- I
    twin = cloth.copy()
    twin.name = "Twin"
    bpy.context.collection.objects.link(twin)
    before = maps()
    said = [refused(lambda: ops.remove_map(scene, twin, "X")),
            refused(lambda: ops.set_map(scene, twin, "X", strength=0.5)),
            refused(lambda: ops.key_map(scene, twin, "X", 20, 0.5)),
            refused(lambda: ops.add_map(scene, twin, name="Z", strength_keys=[(1, 0.0)]))]
    plain_change = refused(lambda: ops.set_map(scene, twin, "X", seed=9))
    dh.record("I_shared_keys", all("Wrinkled" in s and "Single User" in s for s in said) and plain_change == ""
              and maps() == before and len(twin.ppf_angle_maps) == 1, {"said": said, "plain": plain_change})
    bpy.data.objects.remove(twin)

    # ----- J
    curve = curves_of(cloth)[0]
    curve.mute = True
    muted = refused(lambda: ops.key_map(scene, cloth, "X", 20, 0.5))
    count = len(curve.keyframe_points)
    curve.mute = False
    scene.frame_set(1)
    ops.set_map(scene, cloth, "X", strength_keys=[])
    cleared = maps()[0]
    ops.set_map(scene, cloth, "X", strength=0.0)
    empty = refused(lambda: ops.ease_in(scene, cloth, 0))
    dh.record("J_keys_and_strength", "muted" in muted and count == 2 and cleared["strength"] == 1.0
              and cleared["strength_keys"] == [] and "is 0" in empty and maps()[0]["strength_keys"] == [],
              {"muted": muted, "count": count, "cleared": str(cleared), "empty": empty})

    # ----- K
    ops.add_map(scene, cloth, name="Y", seed=2)
    cloth.driver_add("ppf_angle_maps[1].strength")
    ops.remove_map(scene, cloth, "X")
    paths = [d.data_path for d in cloth.animation_data.drivers]
    ops.remove_map(scene, cloth, "Y")
    dh.record("K_drivers_follow", paths == ["ppf_angle_maps[0].strength"] and not len(cloth.animation_data.drivers),
              {"paths": paths})

    # ----- G
    solver.add_rest_angle_map("Wrinkled", name="Soft", height=0.04, size=0.4, seed=5,
                              strength_keys=[(1, 0.0), (7, 1.0)])
    solver.param.gravity = (0.0, 0.0, 0.0)
    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data, param, "rest_angle_maps:build")
    dh.run_and_wait(timeout=90.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def depth(obj):
        at = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)), dtype=np.float64)
        return np.ptp(at[:, :, 2], axis=1)
    bent, flat = depth(cloth), depth(plain)
    dh.record("G_wrinkles_in_the_run", bent[1] < 0.5 * bent[-1] and bent[-1] > 2e-3 and flat.max() < 1e-4,
              {"bent": bent.tolist(), "flat": flat.tolist()})

    # ----- L: after the run, as its graph takes the scene over.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0, location=(0.0, 6.0, 0.0))
    bpy.context.object.name = "Third"
    call("create_node_graph", name="Type", graph={
        "nodes": [
            {"id": "Pieces", "type": "objects", "values": {"names": ["Third"]}},
            {"id": "Map", "type": "rest_angle_map", "values": {}},
            {"id": "Line", "type": "stitch_line", "values": {"edges": "10, 11, 12"}},
            {"id": "Fold", "type": "fold_lines", "values": {"runs": "30, 31, 32", "angle": 30.0}},
            {"id": "Type G", "type": "group", "props": {"object_type": "SHELL"}},
            {"id": "Setup", "type": "output"}],
        "links": [["Pieces.objects", "Type G.objects"], ["Map.setting", "Type G.settings"],
                  ["Line.setting", "Type G.settings"], ["Fold.setting", "Type G.settings"],
                  ["Type G.group", "Setup.groups"]]})
    call("apply_node_graph", name="Type", allow_cache_loss=True)
    settled = call("check_node_graph", name="Type")

    def retyped(kind):
        call("edit_node_graph", name="Type", edits=[{"op": "set", "id": "Type G", "props": {"object_type": kind}}])
        return call("check_node_graph", name="Type")
    solid = retyped("SOLID")
    retyped("SHELL")
    call("edit_node_graph", name="Type", edits=[{"op": "remove", "id": i} for i in ("Map", "Line", "Fold")])
    call("apply_node_graph", name="Type", allow_cache_loss=True)
    solver.add_rest_angle_map("Third", name="By hand")
    warned = retyped("SOLID")
    dh.record("L_group_retyped", settled["valid"] and not settled["changes"]
              and {e["node"] for e in solid["errors"]} >= {"Map", "Line", "Fold"}
              and warned["valid"] and any("rest angle maps" in w["message"] for w in warned["warnings"]),
              {"settled": str(settled["changes"]) + str(settled["errors"]), "solid": str(solid["errors"]),
               "warned": str(warned["errors"]) + str(warned["warnings"])})
    call("delete_group", group_uuid=next(g["uuid"] for g in call("get_active_groups")["groups"]
                                         if g["name"] == "Type G"))
    bpy.data.objects.remove(bpy.data.objects["Third"])

    # ----- M: last, as undo replaces every object held above.
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")

    def names():
        return [m.name for m in bpy.data.objects["Plain"].ppf_angle_maps]
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.object.select_all(action="DESELECT")
        plain.select_set(True)
        bpy.context.view_layer.objects.active = plain
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.ed.undo_push(message="base")
        tool = refused(lambda: solver.add_rest_angle_map("Plain", name="Tool"))
        bpy.ops.object.angle_map_add("EXEC_DEFAULT", True, source_type="RANDOM")
        added, mode = names(), bpy.data.objects["Plain"].mode
        bpy.ops.ed.undo()
        dh.record("M_edit_mode", "Leave Edit Mode" in tool and added == ["Map 1"] and mode == "OBJECT"
                  and names() == [], {"tool": tool, "added": added, "mode": mode, "after": names()})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
