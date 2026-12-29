# File: scenarios/bl_tailor_seam_layers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The layers along a seam and along a turned edge make the cloth stiffer in the
# solve (core/seam_layers.py): a seam allowance is a setting of the seam, and a
# turned edge counts with "Stiffen in Solve".
#
#   A. open_on_both: two layers on each side, as wide as the allowance; plain
#      cloth beyond it, and nothing in the payload without an allowance.
#   B. to_one_side_on_the_named_piece: also when the pair keeps the pieces the other
#      way round; a seam sewn again keeps it; "none" takes it away.
#   C. a_turned_edge_only_when_told: and it is listed, from Python and the button.
#   D. the_panel_and_the_tools_agree: what the panel sets, the tool lists, and
#      what is refused writes nothing.
#   E. the_view_is_as_thick: the finished view shows the layers and is not stale.
#   F. it_hangs_less: a strip with stiff turned edges droops less than a plain one.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the strips hang under their weight.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
STEP = 0.01


def _grid(name, nx, ny, x0, y0=0.0):
    # Vertex k * (nx + 1) + i sits at (x0 + i * STEP, y0 + k * STEP, 0).
    verts = [(x0 + i * STEP, y0 + k * STEP, 0.0) for k in range(ny + 1) for i in range(nx + 1)]
    at = lambda i, k: k * (nx + 1) + i
    faces = [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for k in range(ny) for i in range(nx)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def said(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["x"])
    finished_ops = __import__(pkg + ".mesh_ops.finished_ops", fromlist=["x"])
    layers = __import__(pkg + ".core.seam_layers", fromlist=["x"])
    hash_of = __import__(pkg + ".core.encoder.params", fromlist=["x"]).compute_param_hash
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["x"]).get_object_uuid
    scene, solver = bpy.context.scene, dh.api.solver
    N = 10
    a, b = _grid("Left", N, N, -0.103), _grid("Right", N, N, 0.0)
    strips = [_grid("Plain", 10, 6, 1.0), _grid("Hemmed", 10, 6, 1.0, 0.2)]
    for obj in strips:
        obj.vertex_groups.new(name="Held").add([k * 11 + i for k in range(7) for i in range(3)], 1.0, "REPLACE")
    run_a, run_b = [k * (N + 1) + N for k in range(N + 1)], [k * (N + 1) for k in range(N + 1)]
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(PROBE_DIR), "seam_layers.blend"))
    root = dh.configure_state(project_name="seam_layers", frame_count=140, gravity=(0.0, 0.0, -9.8))
    state = dh.groups.get_addon_data(scene).state
    cloth = solver.create_group("Cloth", "SHELL")
    for obj in (a, b, *strips):
        cloth.add(obj.name)
    for obj in strips:
        cloth.create_pin(obj.name, "Held")

    def factors(key="bend"):
        # The factor of each vertex of the pieces that have any.
        blob = dh.decode_addon_blob(dh.encoder_param.encode_param(bpy.context))
        found = [g[0]["material-factors"] for g in blob["group"] if "material-factors" in g[0]]
        rows = found[0][key] if found else {}
        return {o.name: np.array(rows[uuid_of(o)]) for o in (a, b, *strips) if uuid_of(o) in rows}

    def across(values):
        # Of a square piece, from its seam inward.
        row = values.reshape(N + 1, N + 1)[N // 2]
        return row[::-1] if row[-1] > row[0] else row

    def listed():
        return solver.get_seams("Left", "Right")[0]["seams"][0]

    # ----- A ------------------------------------------------------
    solver.sew_seam("Left", run_a, "Right", run_b)
    pair = state.merge_pairs[0]
    none = [sorted(factors()), listed()["allowance"]]
    before, stitch = hash_of(bpy.context), pair.cross_stitch_json
    solver.update_seam("Left", "Right", 0, allowance="open", allowance_width=0.03)
    bend, stretch = factors(), factors("young-mod")
    two = layers.bending(2, "SLIDE")
    rows = {name: across(v).round(4).tolist() for name, v in bend.items()}
    ok = sorted(rows) == ["Left", "Right"] and none == [[], "none"]
    ok = ok and hash_of(bpy.context) != before and pair.cross_stitch_json == stitch
    for name in rows if ok else ():
        ok = ok and abs(rows[name][0] - two) < 1e-3 and rows[name][5:] == [1.0] * 6
        ok = ok and abs(across(stretch[name])[0] - 2.0) < 1e-3
    dh.record("A_open_on_both", ok, {"rows": rows, "none": none})

    # ----- B ------------------------------------------------------
    b_said = {}
    solver.update_seam("Left", "Right", 0, allowance="none")
    b_said["none"] = sorted(factors())
    # Named the other way round: the allowances lie on the first one named.
    solver.sew_seam("Right", run_b, "Left", run_a, allowance="to_one_side", allowance_width=0.03)
    b_said["first"] = {k: round(float(v.max()), 3) for k, v in factors().items()}
    solver.sew_seam("Left", run_a, "Right", run_b)
    b_said["again"] = sorted(factors())
    solver.update_seam("Left", "Right", 0, allowance="felled", allowance_on="Left")
    b_said["felled"] = {k: round(float(v.max()), 3) for k, v in factors().items()}
    dh.record("B_to_one_side_on_the_named_piece", b_said == {
        "none": [], "first": {"Right": round(layers.bending(3, "SLIDE"), 3)}, "again": ["Right"],
        "felled": {"Left": round(layers.bending(4, "BOTH"), 3)}}, b_said)

    # ----- D ------------------------------------------------------
    pair.seams_index = 0
    pair.seam_allowance, pair.seam_allowance_on, pair.seam_allowance_width = "to_one_side", "b", 0.02
    row = listed()
    d = {"listed": [row["allowance"], round(row["allowance_width"], 5), row["allowance_on"]]}
    kept = pair.seams_json
    d["refused"] = [said(lambda: solver.update_seam("Left", "Right", 0, **args)) for args in (
        {"allowance": "sideways"}, {"allowance_width": 0.0}, {"allowance_on": "Plain"},
        {"allowance": "none", "allowance_width": 0.01})]
    d["kept"] = pair.seams_json == kept
    dh.record("D_the_panel_and_the_tools_agree", d["listed"] == ["to_one_side", 0.02, "Right"]
              and all(d["refused"]) and d["kept"], d)

    # ----- E ------------------------------------------------------
    pair.seam_allowance = "open"
    solver.add_finished_view(["Left"], thickness=0.002, smoothness=1)

    def thick(near):
        view = finished_ops.finished_view(scene)
        co = np.array([v.co for v in view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
        there = (np.abs(co[:, 1] - 0.05) < 0.03) & (np.abs(co[:, 0] - near) < 0.004)
        return round(float(np.ptp(co[there, 2])), 5)

    e = {"open": [thick(0.012), thick(0.06), thick(-0.06)], "problem": finished_ops.view_problem(scene)}
    solver.update_seam("Left", "Right", 0, allowance="none")
    e["none"] = [thick(0.012), thick(0.06)]
    pair.seam_allowance, pair.seam_allowance_on, pair.seam_allowance_width = "to_one_side", "b", 0.02
    # Full 8 mm before the strip's end at 20 mm, and gone right behind it: no wide slope.
    e["to_one_side"] = [thick(0.012), thick(0.025), thick(-0.015)]
    e["still"] = finished_ops.view_problem(scene)
    dh.record("E_the_view_is_as_thick", e["open"] == [0.004, 0.002, 0.002] and e["none"] == [0.002, 0.002]
              and e["to_one_side"] == [0.006, 0.002, 0.002] and not e["problem"] and not e["still"], e)
    finished_ops.remove_finished_view(scene)

    # ----- C ------------------------------------------------------
    solver.update_seam("Left", "Right", 0, allowance="none")
    sides = [[k * 11 + i for i in range(11)] for k in (0, 6)]
    solver.turn_edge("Hemmed", sides, width=0.03, layers=4.0)
    c = {"look": sorted(factors())}
    solver.turn_edge("Hemmed", sides, width=0.03, layers=4.0, stiffen=True)
    c["told"] = {k: [round(float(v.min()), 2), round(float(v.max()), 2)] for k, v in factors().items()}
    c["listed"] = [row["stiffen"] for row in solver.get_turned_edges("Hemmed")]
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    strips[1].select_set(True)
    bpy.context.view_layer.objects.active = strips[1]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="EDGE")
    bpy.ops.mesh.select_all(action="DESELECT")
    import bmesh
    edited, wanted = bmesh.from_edit_mesh(strips[1].data), {frozenset(e) for s in sides for e in zip(s[:-1], s[1:])}
    for edge in edited.edges:
        edge.select_set(frozenset(v.index for v in edge.verts) in wanted)
    edited.select_flush_mode()
    bpy.ops.object.tailor_turn_edge(width=0.03, layers=4.0)
    c["button_off"] = [row["stiffen"] for row in solver.get_turned_edges("Hemmed")]
    bpy.ops.object.tailor_turn_edge(width=0.03, layers=4.0, stiffen=True)
    c["button_on"] = [row["stiffen"] for row in solver.get_turned_edges("Hemmed")]
    bpy.ops.object.mode_set(mode="OBJECT")
    four = round(layers.bending(4, "FOLD"), 2)
    dh.record("C_a_turned_edge_only_when_told", c["look"] == [] and c["told"].get("Hemmed", [0, 0])[1] == four
              and c["listed"] == [True, True] and c["button_off"] == [False, False]
              and c["button_on"] == [True, True] and sorted(factors()) == ["Hemmed"], c)

    # ----- F ------------------------------------------------------
    param_bytes = dh.encoder_param.encode_param(bpy.context)
    data_bytes, _ = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "seam_layers:build", timeout=120.0)
    dh.run_and_wait(timeout=240.0)
    dh.force_frame_query(expected_frames=root.state.frame_count - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    drop = {}                                    # of the free end, meters, over some swings
    for obj in strips:
        frames = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)))
        drop[obj.name] = [len(frames), round(float(-frames[-80:, 10::11, 2].mean()), 4)]
    dh.record("F_it_hangs_less", drop["Plain"][0] >= 130 and drop["Plain"][1] > 0.04
              and drop["Hemmed"][1] < 0.6 * drop["Plain"][1], drop)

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 400.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
