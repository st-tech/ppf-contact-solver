# File: scenarios/bl_tailor_two_garments.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One finished view for each garment of a scene. No solve is needed.
#
#   A. a_view_each: naming pieces of another garment adds a view with its own
#      look, and both garments are left out of the render.
#   B. the_other_stays: changing one view moves no bit of the other.
#   C. left_out_keeps: an argument left out keeps what that view has, and a call
#      without pieces makes every view again.
#   D. refused_clearly: pieces of two views, a piece that is not sewn to the
#      view, and views whose garments got sewn together. Nothing changes.
#   E. removed_one_by_one: by the name of the view or of a piece, or all.
#   F. undone_and_renamed: undo brings a removed view back, and a new name stays.
#   G. an_older_file: its one view takes the look the scene held, once.
#   I. emptied_and_made_again: a view whose pieces were deleted does not stay
#      beside the next one, as when an example is populated twice.
#   H. the_panel_shows_one: the settings are those of the active piece's view.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import json
import traceback
import numpy as np

result.setdefault("errors", [])


def _sheet(name, x0, y0):
    verts = [(x0 + 0.02 * i, y0 + 0.02 * j, 0.0) for j in range(6) for i in range(6)]
    faces = [(j * 6 + i, j * 6 + i + 1, j * 6 + i + 7, j * 6 + i + 6) for j in range(5) for i in range(5)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv.data[loop.index].uv = (loop.vertex_index % 6 / 5, loop.vertex_index // 6 / 5)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


try:
    mod = lambda path: __import__(pkg + "." + path, fromlist=["_"])
    ops, seams = mod("mesh_ops.finished_ops"), mod("mesh_ops.seam_ops")
    groups, solver = mod("models.groups"), mod("ops.api").solver
    scene = bpy.context.scene
    left, right = [j * 6 for j in range(6)], [j * 6 + 5 for j in range(6)]
    made = {n: _sheet(n, x, y) for n, x, y in (
        ("Shirt L", 0.0, 0.0), ("Shirt R", 0.102, 0.0), ("Vest L", 0.0, 0.5), ("Vest R", 0.102, 0.5), ("Loose", 0.0, 1.0))}
    solver.create_group("Cloth", "SHELL").add(*made)
    for n in ("Shirt", "Vest"):
        seams.add_seam(scene, made[n + " L"], right, made[n + " R"], left, name=n)
    satin = bpy.data.materials.new("Satin").name

    def refuses(fn):
        try:
            fn()
        except ValueError as exc:
            return str(exc)
        return ""

    def views():
        return {v.name: sorted(o.name for o in ops._pieces_of(v)) for v in ops.finished_views(bpy.context.scene)}

    def look(name):
        v = ops.finished_view(bpy.context.scene, bpy.data.objects[name]).ppf_finished
        return [v.smoothness, round(v.thickness, 5), v.lining.name if v.lining else ""]

    def drawn(name):
        bpy.context.view_layer.update()
        view = ops.finished_view(bpy.context.scene, bpy.data.objects[name])
        mesh = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        at = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", at)
        return at.tobytes(), len(mesh.polygons)

    hidden = lambda: sorted(o.name for o in bpy.context.scene.objects if o.hide_render)

    # ----- A --------------------------------------------------------
    first = solver.add_finished_view(["Shirt L"], thickness=0.001, smoothness=2)
    shirt = drawn("Shirt L")
    second = solver.add_finished_view(["Vest R"], thickness=0.004, lining=satin)
    a = {"views": views(), "shirt": look("Shirt L"), "vest": look("Vest L"), "hidden": hidden(), "names": [first["object"], second["object"]]}
    mcp_check(result, "A_a_view_each", sorted(a["views"].values()) == [["Shirt L", "Shirt R"], ["Vest L", "Vest R"]]
              and a["shirt"] == [2, 0.001, ""] and a["vest"] == [1, 0.004, satin]
              and a["hidden"] == ["Shirt L", "Shirt R", "Vest L", "Vest R"] and a["views"][second["object"]] == ["Vest L", "Vest R"], a)

    # ----- B --------------------------------------------------------
    same = [drawn("Shirt L") == shirt]
    vest = ops.finished_view(scene, made["Vest L"])
    vest.ppf_finished.thickness = 0.006
    vest.ppf_finished.smoothness = 0
    same.append(drawn("Shirt L") == shirt)
    solver.add_finished_view(["Vest L"], plies={"Vest L": 3.0}, firm=["Vest R"])
    same.append(drawn("Shirt L") == shirt)
    ops.remove_finished_view(scene, ops.finished_view(scene, made["Vest L"]))
    same.append(drawn("Shirt L") == shirt)
    solver.add_finished_view(["Vest L"], thickness=0.004, lining=satin, smoothness=1, plies={})
    mcp_check(result, "B_the_other_stays", all(same) and shirt[1] > 100, same)

    # ----- C --------------------------------------------------------
    solver.add_finished_view(["Vest L"], thickness=0.005)
    c = [look("Vest L"), look("Shirt L")]
    every = solver.add_finished_view(seam_lines=False)
    c += [look("Vest L"), look("Shirt L"), len(every["views"]), sorted(every["pieces"]), drawn("Shirt L")[1] == shirt[1]]
    mcp_check(result, "C_left_out_keeps", c == [
        [1, 0.005, satin], [2, 0.001, ""], [1, 0.005, satin], [2, 0.001, ""], 2,
        ["Shirt L", "Shirt R", "Vest L", "Vest R"], True], c)

    # ----- D --------------------------------------------------------
    was = views()
    told = [refuses(lambda: solver.add_finished_view(["Shirt L", "Vest L"])),
            refuses(lambda: solver.add_finished_view(["Shirt L", "Loose"])),
            refuses(lambda: solver.add_finished_view(plies={"Loose": 2.0}))]
    pair = seams.add_seam(scene, made["Shirt R"], right, made["Vest L"], left, name="Bridge")
    told += [refuses(lambda: solver.add_finished_view(["Shirt L"])), refuses(lambda: solver.add_finished_view())]
    kept = views() == was and hidden() == a["hidden"]
    solver.remove_finished_view()
    one = solver.add_finished_view(["Shirt L"])
    d = {"told": told, "kept": kept, "one": sorted(one["pieces"])}
    named = [all(n in told[0] for n in was), "Loose" in told[1], "Loose" in told[2], all(n in told[3] for n in was), all(n in told[4] for n in was)]
    mcp_check(result, "D_refused_clearly", all(named) and kept and len(d["one"]) == 4, {**d, "named": named})
    solver.remove_finished_view()
    pairs = groups.get_addon_data(scene).state.merge_pairs
    pairs.remove(next(k for k, p in enumerate(pairs) if any(s["name"] == "Bridge" for s in seams.read_seams(p))))

    # ----- E, F -----------------------------------------------------
    solver.add_finished_view(["Shirt L"], thickness=0.001)
    solver.add_finished_view(["Vest L"], thickness=0.004)
    ops.finished_view(scene, made["Vest L"]).name = "Waistcoat"
    solver.add_finished_view(["Vest R"])
    e = {"renamed": sorted(views())}
    bpy.ops.ed.undo_push(message="two views")
    solver.remove_finished_view(view="Vest R")
    e["one"] = [sorted(views().values()), hidden()]
    bpy.ops.ed.undo_push(message="one view")
    bpy.ops.ed.undo()
    scene = bpy.context.scene
    e["undone"] = [sorted(views()), look("Vest L"), hidden()]
    solver.remove_finished_view(view="Waistcoat")
    e["by_name"] = len(views())
    e["none"] = refuses(lambda: solver.remove_finished_view("Loose"))
    solver.add_finished_view(["Vest L"])
    solver.remove_finished_view()
    e["all"] = [views(), hidden()]
    shirts, both = ["Shirt L", "Shirt R"], ["Shirt L", "Shirt R", "Vest L", "Vest R"]
    mcp_check(result, "E_removed_one_by_one", e["one"] == [[shirts], shirts] and e["by_name"] == 1
              and "Loose" in e["none"] and e["all"] == [{}, []], e)
    mcp_check(result, "F_undone_and_renamed", "Waistcoat" in e["renamed"] and len(e["renamed"]) == 2
              and e["undone"] == [e["renamed"], [1, 0.004, ""], both], e)

    # ----- H --------------------------------------------------------
    objects = bpy.data.objects
    solver.add_finished_view(["Shirt L"], thickness=0.001)
    solver.add_finished_view(["Vest L"], thickness=0.004)
    shown = []
    for name in ("Shirt R", "Vest R"):
        view = ops.finished_view(scene, objects[name])
        done = bpy.ops.object.tailor_pick_garment(view=view.name)
        shown.append([sorted(done), ops.shown_view(bpy.context) == view, sorted(o.name for o in bpy.context.selected_objects)])
    bpy.ops.object.tailor_remove_finished_view()
    mcp_check(result, "H_the_panel_shows_one", shown == [[["FINISHED"], True, shirts], [["FINISHED"], True, ["Vest L", "Vest R"]]]
              and list(views().values()) == [shirts], shown)

    # ----- G --------------------------------------------------------
    view, state = ops.finished_view(scene), groups.get_addon_data(scene).state
    mark = json.loads(view[ops.MARK])
    del mark["look"]
    view[ops.MARK] = json.dumps(mark)
    view.property_unset("ppf_finished")
    state.finished_thickness, state.finished_smoothness = 0.007, 0
    g = [__import__(pkg + ".core.compat.scene_looks", fromlist=["x"]).take_scene_look(scene), look("Shirt L")]
    view.ppf_finished.thickness = 0.003
    g += [__import__(pkg + ".core.compat.scene_looks", fromlist=["x"]).take_scene_look(scene), look("Shirt L")]
    mcp_check(result, "G_an_older_file", g == [1, [0, 0.007, ""], 0, [0, 0.003, ""]], g)

    # ----- I --------------------------------------------------------
    for name in shirts:
        bpy.data.objects.remove(bpy.data.objects[name])
    made = solver.add_finished_view(["Vest L"])
    i = [views(), made["object"]]
    mcp_check(result, "I_emptied_and_made_again", i == [{"Finished View": ["Vest L", "Vest R"]}, "Finished View"], i)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
