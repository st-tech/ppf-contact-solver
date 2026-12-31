# File: scenarios/bl_tailor_finished_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view of sewn pieces: what joins, and how the view is made, changed and
# removed. How it looks is in bl_tailor_finished_look. It is judged by the mesh Blender
# evaluates for it. No solve is needed.
#
#   A. seams_join: the two runs of a closed seam are one line of points, and
#      runs with different vertex counts leave no gap.
#   B. touching_layers_stay_apart: a piece that lies on another without a seam,
#      and one sewn on its face, keep all their points.
#   C. follows_the_pieces: the view moves with a piece on another frame, and a
#      seam that is open there is open in the view.
#   D. goes_through_the_solved_points: a curved piece is not flattened.
#   E. again_and_removed: a second press replaces the view; removal and undo
#      leave no object, node group or attribute, and the render flags as before.
#   F. refusals: no seam, a bake, a changed mesh; nothing is written.
#   G. every_surface: the button, the MCP tools and the Python API do the same,
#      and the look can be changed while the view is on.
#   H. one_cloth: a piece turned inside out does not break the light at its
#      seam; UV maps of different names and object materials all come along.
#   I. pieces_untouched: nothing is written on a mesh, also in Edit Mode; a
#      modifier the view stands in for is muted and comes back as it was; one
#      that changes the points otherwise is refused, and the view stays.
#   J. deleted_view: the pieces of a view deleted by hand can be shown again.
#   K. says_when_old: a changed mesh and a new seam are named, a piece with
#      other points is left unsewn, and the view is made again after sewing.
#   L. never_cloth: no group, pattern or collection takes the view.
#   M. one_garment: a selected piece finishes its garment, not the other.
#   O. no_stitches_over_it: the stitch lines of the pieces are not drawn over
#      the view, and are again once it is off.
#   P. linked_piece_refused: a piece of another file, or an override of one.
#   N. closes_by_degrees: as a seam closes, its edges draw together; they do not
#      jump on the frame it is closed.
#   X. cloth_that_no_seam_joins: a belt is in the view when it is named or in the
#      group of the garment, and what is left out is told with the reason.
#   Y. a_flap_caught_in_a_seam: folded back over the cloth it is a layer with its
#      own side out, no edge has three faces, and folding it over is noticed.
#   Z. pieces_are_not_drawn: while the view is, but selectable; drawn while one is
#      edited, the view rests, is hidden or gone, and when one has a child.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    # ----- F, before any seam ---------------------------------------
    clean = leftovers()
    said = {"no_seam": refuses(lambda: ops.add_finished_view(scene))}

    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    seams.add_seam(scene, b, col_b(4), c, col_c(0), name="bc")
    seams.add_seam(scene, a, col_a(1), patch, col_p(0), name="patch")
    total = sum(len(o.data.vertices) for o in (a, b, c, patch, loose))

    # ----- A, B -----------------------------------------------------
    c.hide_render = True          # as the artist left it: removal must keep it
    before = leftovers()
    done = ops.add_finished_view(scene)
    pts, rim = shape()
    near = lambda x: pts[np.abs(pts[:, 0] - x) < 0.0015]
    open_at = lambda x: [e for e in rim if all(abs(pts[v][0] - x) < 0.0015 for v in e)]
    mcp_check(result, "A_seams_join",
              done["seams_joined"] == 2 and len(near(0.401)) == 11 and len(near(0.801)) == 11
              and not open_at(0.401) and not open_at(0.801),
              {"done": done, "ab": len(near(0.401)), "bc": len(near(0.801)),
               "open": [len(open_at(0.401)), len(open_at(0.801))]})
    # Sewn on the face, or only touching: every point is still there.
    on_a = pts[(np.abs(pts[:, 2] - 0.0005) < 1e-5)]
    mcp_check(result, "B_touching_layers_stay_apart",
              done["layers_kept"] == 1 and len(on_a) == len(patch.data.vertices)
              and done["pieces"][-1] == "Loose" and done["not_shown"] == []
              and len(pts) == total - 22 - (len(col_b(4)) + len(col_c(0))) + 11 + len(near(0.801)),
              {"kept": done["layers_kept"], "patch": len(on_a), "points": len(pts), "of": total})

    # ----- C --------------------------------------------------------
    for frame, x in ((1, 0.0), (10, 0.0), (20, -0.15)):
        a.location = (x, 0.0, 0.0 if frame == 1 else 0.002)
        a.keyframe_insert("location", frame=frame)
    follow = {}
    for frame in (1, 10, 20):
        scene.frame_set(frame)
        pts, rim = shape()
        follow[frame] = [round(float(pts[:, 0].min()), 4), len(pts), sum(
            1 for e in rim if all(abs(pts[v][0] - (0.25 if frame == 20 else 0.401)) < 0.0015 for v in e))]
    scene.frame_set(1)
    mcp_check(result, "C_follows_the_pieces",
              follow[1][0] == 0.0 and follow[10][1] == follow[1][1] and follow[10][2] == 0
              and follow[20][0] == -0.15 and follow[20][1] == follow[1][1] + 11 and follow[20][2] == 10,
              follow)

    # ----- E --------------------------------------------------------
    first = ops.finished_view(scene).name
    ops.add_finished_view(scene, thickness=0.0)
    again = [len([o for o in scene.objects if o.get(ops.MARK)]), ops.finished_view(scene).name == first,
             [m.name for m in ops.finished_view(scene).modifiers if m.show_viewport or m.show_render],
             len([g for g in bpy.data.node_groups if g.name.startswith("Finished View")])]
    hidden = sorted(o.name for o in scene.objects if o.hide_render)
    ops.remove_finished_view(scene)
    gone = leftovers()
    bpy.ops.ed.undo_push(message="before")
    bpy.ops.object.tailor_finished_view("EXEC_DEFAULT", True)
    made = len(leftovers()[0])
    bpy.ops.ed.undo()
    scene = bpy.context.scene
    a, b, c, patch = (bpy.data.objects[n] for n in ("A", "B", "C", "Patch"))
    # Undo replaced the scene's data: nothing read before it is valid.
    state = groups.get_addon_data(scene).state
    group = next(groups.iterate_active_object_groups(scene))
    undone = leftovers()
    mcp_check(result, "E_again_and_removed",
              again == [1, True, ["Sew", "Smooth", "Even Seams"], 13 + 4] and hidden == ["A", "B", "C", "Loose", "Patch"]
              and gone == before and made == 1 and undone == before,
              {"again": again, "hidden": hidden, "gone": gone, "before": before, "made": made, "undone": undone})

    # ----- F --------------------------------------------------------
    bake._bake_job["active"] = True
    try:
        said["bake"] = refuses(lambda: ops.add_finished_view(scene))
        said["poll"] = bpy.ops.object.tailor_finished_view.poll()
    finally:
        bake._bake_job["active"] = False
    keep = b.data.copy()
    bm = bmesh.new()
    bm.from_mesh(b.data)
    bm.verts.new((0.0, 5.0, 0.0))
    bm.to_mesh(b.data)
    bm.free()
    said["changed"] = refuses(lambda: ops.add_finished_view(scene))
    after = leftovers()
    b.data = keep
    mcp_check(result, "F_refusals",
              "no seam" in said["no_seam"] and "ake" in said["bake"] and said["poll"] is False
              and "vertices" in said["changed"] and after == before, {"said": said, "after": after})

    # ----- G --------------------------------------------------------
    surfaces = {}
    made = solver.add_finished_view(thickness=0.003, smoothness=2)
    mods = ops.finished_view(scene).modifiers
    surfaces["api"] = [made["seams_joined"], round(mods["Thickness"].thickness, 5),
                       mods["Smooth"].levels, mods["Smooth"].render_levels]
    # On, each frame of a jacket costs seconds: Blender builds the limit surface anew.
    surfaces["limit"] = mods["Smooth"].use_limit_surface
    look = ops.finished_view(scene).ppf_finished
    look.smoothness, look.thickness = 0, 0.0
    surfaces["look"] = [mods["Smooth"].levels, mods["Smooth"].render_levels, mods["Thickness"].show_render]
    look.smoothness, look.thickness = 1, 0.002
    surfaces["not_sewn"] = refuses(lambda: solver.add_finished_view(["A"], firm=["Loose"]))
    solver.remove_finished_view()
    surfaces["api_removed"] = ops.finished_view(scene) is None
    surfaces["api_twice"] = refuses(solver.remove_finished_view)
    surfaces["button"] = sorted(bpy.ops.object.tailor_finished_view())
    surfaces["trash"] = [bpy.ops.object.tailor_remove_finished_view.poll(),
                         sorted(bpy.ops.object.tailor_remove_finished_view()),
                         bpy.ops.object.tailor_remove_finished_view.poll()]
    mcp_check(result, "G_every_surface",
              surfaces["api"] == [2, 0.003, 2, 3] and surfaces["look"] == [0, 0, False]
              and surfaces["limit"] is False
              and "not sewn" in surfaces["not_sewn"] and surfaces["api_removed"] and "no finished view" in surfaces["api_twice"]
              and surfaces["button"] == ["FINISHED"] and surfaces["trash"] == [True, ["FINISHED"], False],
              surfaces)

    # ----- X --------------------------------------------------------
    # Cloth that no seam joins: by itself, named, in the group of the garment, in
    # a group of its own, and where it cannot be shown.
    belt = _sheet("Belt", 0.9, 1.1, 2, 10, z=0.3)[0]
    body = _sheet("Body", 0.9, 1.1, 2, 10, z=0.6)[0]
    own = solver.create_group("Belts", "SHELL")
    own.add("Belt")
    told = lambda made: [sorted(made["pieces"]), {r["name"]: bool(r["why"]) for r in made["not_shown"]}]
    every = ["A", "B", "C", "Loose", "Patch"]
    x = {"none": told(solver.add_finished_view(thickness=0.002)), "again": told(solver.add_finished_view())}
    solver.remove_finished_view()
    x["one"] = told(solver.add_finished_view(["A"]))
    x["joins_no_view"] = refuses(lambda: solver.add_finished_view(["A", "Belt"]))
    solver.remove_finished_view()
    x["named"] = told(solver.add_finished_view(["A", "Belt"]))
    x["kept"] = told(solver.add_finished_view())
    solver.remove_finished_view()
    x["alone"] = told(solver.add_finished_view(["Belt"]))
    view = ops.finished_view(scene)
    points = np.array([v.co for v in view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
    x["thick"] = [round(float(np.ptp(points[:, 2])), 5), belt.hide_render, ops.view_problem(scene)]
    x["no_cloth"] = refuses(lambda: solver.add_finished_view(["Body"]))
    solver.remove_finished_view()
    more = bpy.data.objects["Loose"].modifiers.new("More", "ARRAY")
    x["left"] = told(solver.add_finished_view(thickness=0.002))
    x["hidden"] = [bpy.data.objects["Loose"].hide_render, ops.PIECE in bpy.data.objects["Loose"]]
    x["told"] = refuses(lambda: solver.add_finished_view(["Loose"]))
    bpy.data.objects["Loose"].modifiers.remove(more)
    solver.remove_finished_view()
    own.delete()
    for obj in (belt, body):
        bpy.data.objects.remove(obj)
    mcp_check(result, "X_cloth_that_no_seam_joins",
              x["none"] == x["again"] == [every, {"Belt": True}] and x["one"] == [["A", "B", "C", "Patch"], {"Loose": True, "Belt": True}]
              and x["named"] == x["kept"] == [["A", "B", "Belt", "C", "Patch"], {"Loose": True}]
              and x["alone"] == [["Belt"], {"Loose": True}] and x["thick"] == [0.002, True, ""] and "cloth" in x["no_cloth"]
              and x["left"] == [["A", "B", "C", "Patch"], {"Loose": True, "Belt": True}] and x["hidden"] == [False, False]
              and "modifier" in x["told"] and "Belt" in x["joins_no_view"], x)

    # ----- Y --------------------------------------------------------
    state.merge_pairs.clear()
    left, col_l = _sheet("Left", 5.0, 5.4, 4, 10)
    right, col_r = _sheet("Right", 5.402, 5.8, 4, 10)
    flap, col_f = _sheet("Flap", 5.4, 5.6, 2, 10, z=0.002)
    for obj in (left, right, flap):                 # an arch, so that it has an outside
        for v in obj.data.vertices:
            v.co.z -= (v.co.x - 5.4) ** 2
        assign(obj)
    solver.sew_seam("Left", col_l(4), "Right", col_r(0), weld=True)
    solver.sew_seam("Right", col_r(0), "Flap", col_f(0), weld=True, name="caught")
    ops.add_finished_view(scene, [left], thickness=0.002)
    y = {"before": ops.view_problem(scene)}
    pair = next(i for i in state.merge_pairs if "caught" in i.seams_json)
    seams.update_seam(scene, pair, 0, fold_angle=178.0, fold_side=right)
    y["noticed"] = bool(ops.view_problem(scene))
    ops.add_finished_view(scene, thickness=0.002)
    view = ops.finished_view(scene)
    def edges(upto):
        shown = [m.show_viewport for m in view.modifiers]
        names = [m.name for m in view.modifiers]
        for m in view.modifiers:
            m.show_viewport = m.show_viewport and names.index(m.name) <= names.index(upto)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        use = {}
        for face in got.polygons:
            for key in face.edge_keys:
                use[key] = use.get(key, 0) + 1
        out = [max(use.values()), min(use.values()), min(f.normal.z for f in got.polygons)]
        view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
        for m, was in zip(view.modifiers, shown):
            m.show_viewport = was
        return out
    y["sewn"], y["thick"] = edges("Sew"), edges("Thickness")
    y["problem"] = ops.view_problem(scene)
    ops.remove_finished_view(scene)
    mcp_check(result, "Y_a_flap_caught_in_a_seam",
              y["before"] == "" and y["noticed"] and y["problem"] == "" and y["sewn"][:2] == [2, 1]
              and y["sewn"][2] > 0.5 and y["thick"][:2] == [2, 2], y)

    # ----- Z --------------------------------------------------------
    def drawn():
        bpy.context.view_layer.update()
        rows = bpy.context.evaluated_depsgraph_get().object_instances
        return sorted({i.object.name for i in rows if i.show_self and i.object.name in ("Left", "Right", "Flap", ops.NAME)})
    three, hold = ["Flap", "Left", "Right"], __import__(pkg + ".core.finished_hold", fromlist=["x"])
    was = [left.instance_type, left.show_instancer_for_viewport]
    ops.add_finished_view(scene, [left], thickness=0.002)
    z = {"on": drawn(), "count": len([i for i in bpy.context.evaluated_depsgraph_get().object_instances if i.is_instance])}
    bpy.ops.object.select_all(action="DESELECT")
    left.select_set(True)
    bpy.context.view_layer.objects.active = left
    z["selected"] = [left.select_get(), left.visible_get()]
    bpy.ops.object.mode_set(mode="EDIT")
    z["edit"] = drawn()
    bpy.ops.object.mode_set(mode="OBJECT")
    z["back"] = drawn()
    hold.hold(scene)
    z["rest"] = drawn()
    hold.release()
    z["released"] = drawn()
    ops.finished_view(scene).hide_set(True)
    z["hidden"] = drawn()
    ops.finished_view(scene).hide_set(False)
    child = bpy.data.objects.new("Child", None)
    scene.collection.objects.link(child)
    child.parent = flap
    z["child"] = [drawn(), drawn()]
    bpy.data.objects.remove(child)
    z["shown"] = drawn()
    bpy.data.objects.remove(ops.finished_view(scene))
    z["deleted"] = drawn()
    ops.add_finished_view(scene, [left], thickness=0.002)
    ops.remove_finished_view(scene)
    z["off"], z["as_before"] = drawn(), [left.instance_type, left.show_instancer_for_viewport] == was
    mcp_check(result, "Z_pieces_are_not_drawn",
              all(z[k] == [ops.NAME] for k in ("on", "back", "released", "shown")) and z["count"] == 0
              and z["selected"] == [True, True] and z["edit"] == [ops.NAME, "Left"] and z["rest"] == z["hidden"] == three
              and z["child"][1] == [ops.NAME, "Flap"] and z["deleted"] == z["off"] == three and z["as_before"], z)

    # ----- D --------------------------------------------------------
    state.merge_pairs.clear()
    group.assigned_objects.clear()          # cloth without a seam would join the view
    p, col_p = _sheet("P", 3.0, 3.4, 14, 34, bulge=0.004)
    q, col_q = _sheet("Q", 3.402, 3.8, 14, 34, bulge=0.004)
    assign(p)
    assign(q)
    bpy.context.view_layer.update()
    seams.add_seam(scene, p, col_p(14), q, col_q(0), name="pq")
    ops.add_finished_view(scene)
    view = ops.finished_view(scene)
    join = next(n.node_tree for n in view.modifiers["Sew"].node_group.nodes
                if n.type == "GROUP" and n.node_tree.name.startswith("Finished View Join"))
    hold = next(n for n in join.nodes
                if n.type == "MATH" and n.operation == "MULTIPLY"
                and abs(n.inputs[1].default_value - ops._HOLD["SUBSURF"][0]) < 1e-6).inputs[1]
    smooth, _ = shape("Smooth")
    kept = float(smooth[:, 2].max())
    solved = max(v.co.z for v in p.data.vertices)
    was, hold.default_value = hold.default_value, 0.0
    plain, _ = shape("Smooth")
    hold.default_value = was
    mcp_check(result, "D_goes_through_the_solved_points",
              abs(solved - kept) < 0.6 * (solved - float(plain[:, 2].max())),
              {"solved": solved, "shown": kept, "without": float(plain[:, 2].max())})
    ops.remove_finished_view(scene)

    # ----- H --------------------------------------------------------
    def uv_map(obj, name):
        layer = obj.data.uv_layers.new(name=name)
        for loop, uv in zip(obj.data.loops, layer.uv):
            uv.vector = obj.data.vertices[loop.vertex_index].co.xy
    uv_map(p, "Print")
    uv_map(q, "Other")
    q.data.flip_normals()
    on_mesh, on_object = bpy.data.materials.new("On Mesh"), bpy.data.materials.new("On Object")
    p.data.materials.append(on_mesh)
    q.data.materials.append(None)
    q.material_slots[0].link = "OBJECT"
    q.material_slots[0].material = on_object

    def evaluated(upto, read):
        view = ops.finished_view(scene)
        shown = [m.show_viewport for m in view.modifiers]
        names = [m.name for m in view.modifiers]
        for m in view.modifiers:
            m.show_viewport = names.index(m.name) <= names.index(upto)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
        out = read(got.to_mesh())
        got.to_mesh_clear()
        for m, was in zip(view.modifiers, shown):
            m.show_viewport = was
        return out

    def looks(mesh):
        layer = next(u for u in mesh.uv_layers if u.active_render)
        off = max((uv.vector - mesh.vertices[loop.vertex_index].co.xy).length
                  for loop, uv in zip(mesh.loops, layer.uv))
        used = {}
        for f in mesh.polygons:
            side = "P" if f.center.x < 3.401 else "Q"
            used.setdefault(side, set()).add(mesh.materials[f.material_index].name)
        return {"uv_off": round(off, 4), "used": {k: sorted(v) for k, v in used.items()},
                "sides": sorted({f.normal.z > 0 for f in mesh.polygons}),
                "light": min(abs(v.normal.z) for v in mesh.vertices)}

    ops.add_finished_view(scene)
    look = evaluated("Sew", looks)
    mcp_check(result, "H_one_cloth",
              look["uv_off"] < 0.002 and look["used"] == {"P": ["On Mesh"], "Q": ["On Object"]}
              and len(look["sides"]) == 1 and look["light"] > 0.5, look)
    ops.remove_finished_view(scene)

    # ----- I --------------------------------------------------------
    def piece_state():
        # Without the selection attributes that Edit Mode itself adds.
        return [sorted(t.name for o in (p, q) for t in o.data.attributes if t.name[0] != "."), [sorted(o.keys()) for o in (p, q)],
                [o.hide_render for o in (p, q)], [o.hide_viewport or o.hide_get() for o in (p, q)],
                [(m.name, m.show_viewport, m.show_render) for o in (p, q) for m in o.modifiers]]
    own = p.modifiers.new("Own Smooth", "SUBSURF")
    own.show_render = False
    was = piece_state()
    bpy.context.view_layer.objects.active = p
    p.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    joined = ops.add_finished_view(scene)["seams_joined"]
    bpy.ops.object.mode_set(mode="OBJECT")
    during = piece_state()
    count = evaluated("Sew", lambda mesh: len(mesh.vertices))
    more = q.modifiers.new("Own Array", "ARRAY")
    said_more = refuses(lambda: ops.add_finished_view(scene))
    kept_on = [ops.finished_view(scene) is not None, p.hide_render, own.show_viewport]
    q.modifiers.remove(more)
    ops.remove_finished_view(scene)
    back = piece_state()
    p.modifiers.remove(own)
    want = len(p.data.vertices) + len(q.data.vertices) - 35
    mcp_check(result, "I_pieces_untouched",
              joined == 1 and back == was and during[0] == was[0] and during[2:4] == [[True, True], [False, False]]
              and during[4] == [("Own Smooth", False, False)] and count == want
              and "'Q'" in said_more and kept_on == [True, True, False],
              {"was": was, "during": during, "back": back, "count": count, "want": want, "said": said_more,
               "kept": kept_on})

    # ----- J --------------------------------------------------------
    ops.add_finished_view(scene)
    bpy.data.objects.remove(ops.finished_view(scene))
    told = [ops.view_problem(scene), bpy.ops.object.tailor_remove_finished_view.poll()]
    ops.add_finished_view(scene)
    renewed = ops.view_problem(scene)
    bpy.data.objects.remove(ops.finished_view(scene))
    bpy.ops.object.tailor_remove_finished_view()
    mcp_check(result, "J_deleted_view",
              "deleted" in told[0] and told[1] and renewed == "" and not p.hide_render and not q.hide_render
              and not ops.is_shown(scene) and leftovers()[:2] == [[], []], {"left": leftovers()[:2], "told": told, "renewed": renewed, "render": [p.hide_render, q.hide_render]})

    # ----- L --------------------------------------------------------
    ops.add_finished_view(scene)
    view = ops.finished_view(scene)
    call = mod("mcp.decorators").get_handler_registry()["add_objects_to_group"]["func"]
    members = len(group.assigned_objects)
    refused = [call({"group_uuid": group.uuid, "object_names": [view.name]})]
    view.hide_select = False              # as an artist may set it
    refused.append(call({"group_uuid": group.uuid, "object_names": [view.name]}))
    bpy.ops.object.select_all(action="DESELECT")
    view.select_set(True)
    try:
        bpy.ops.object.add_objects_to_group(group_index=group.index)
    except RuntimeError as exc:
        refused.append({"status": "error", "message": str(exc)})
    view.select_set(False)
    view.hide_select = True
    box = bpy.data.collections.new("Box")
    scene.collection.children.link(box)
    box.objects.link(view)
    box.objects.link(p)
    world = mod("nodes.world").World(scene)
    mcp_check(result, "L_never_cloth",
              len(refused) == 3 and all(x["status"] == "error" for x in refused)
              and all("finished view" in x["message"] for x in refused[1:])
              and len(group.assigned_objects) == members
              and view.name not in world.scene_objects() and "P" in world.scene_objects()
              and world.collection_objects("Box", True) == ["P"],
              {"refused": refused, "members": [members, len(group.assigned_objects)]})

    # ----- K --------------------------------------------------------
    problem = [ops.view_problem(scene)]
    r1, col_r = _sheet("R", 3.802, 4.2, 4, 34, bulge=0.004)
    assign(r1)
    bpy.context.view_layer.update()
    seams.add_seam(scene, q, col_q(14), r1, col_r(0), name="qr")
    problem.append(ops.view_problem(scene))
    bpy.ops.object.tailor_finished_view(again=True)
    problem.append(ops.view_problem(scene))
    bm = bmesh.new()
    bm.from_mesh(r1.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=bm.verts[-5:], context="VERTS")       # its last row
    bm.to_mesh(r1.data)
    bm.free()
    r1.data.update()
    problem.append(ops.view_problem(scene))
    # P and Q stay one, R is left unsewn: every point of it is still there.
    unsewn = evaluated("Sew", lambda mesh: len(mesh.vertices))
    refused_again = refuses(lambda: ops.add_finished_view(scene))
    seams.remove_seam(scene, state.merge_pairs[1], 0)
    seams.add_seam(scene, q, col_q(14)[:34], r1, col_r(0)[:34], name="qr")
    bpy.ops.object.tailor_finished_view(again=True)
    problem.append(ops.view_problem(scene))
    resewn = evaluated("Sew", lambda mesh: len(mesh.vertices))
    mcp_check(result, "K_says_when_old",
              problem[0] == "" and "seams changed" in problem[1] and problem[2] == "" and "'R'" in problem[3]
              and problem[4] == "" and unsewn == want + len(r1.data.vertices) and "sew it again" in refused_again
              and resewn == want + len(r1.data.vertices) - 34,
              {"problem": problem, "unsewn": unsewn, "resewn": resewn, "want": want, "refused": refused_again})
    ops.remove_finished_view(scene)

    # ----- M --------------------------------------------------------
    assign(a)
    assign(b)
    c.hide_render = False
    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    hidden = lambda: sorted(o.name for o in scene.objects if o.hide_render)
    bpy.ops.object.select_all(action="DESELECT")
    b.select_set(True)
    bpy.ops.object.tailor_finished_view()
    garments = [hidden()]
    b.select_set(False)
    bpy.ops.object.tailor_finished_view(again=True)      # keeps to its garment
    garments.append(hidden())
    ops.remove_finished_view(scene)
    bpy.ops.object.tailor_finished_view()
    garments.append(hidden())
    mcp_check(result, "M_one_garment",
              garments == [["A", "B"], ["A", "B"], ["A", "B", "P", "Q", "R"]], garments)

    # ----- O --------------------------------------------------------
    pins = mod("ui.dynamics.overlay_geometry.pins")
    draw = lambda: len(pins._build_snap_batches(scene, bpy.context.evaluated_depsgraph_get())[0])
    # A background Blender has no GPU to make a batch with; the batches are
    # only counted here.
    real_gpu, real_batch = pins.gpu, pins.batch_for_shader
    if bpy.app.background:
        import types
        pins.gpu = types.SimpleNamespace(shader=types.SimpleNamespace(from_builtin=lambda name: None))
        pins.batch_for_shader = lambda *args, **kwargs: None
    try:
        lines = [draw()]
        ops.remove_finished_view(scene)
        lines.append(draw())
    finally:
        pins.gpu, pins.batch_for_shader = real_gpu, real_batch
    bpy.ops.object.tailor_finished_view()
    mcp_check(result, "O_no_stitches_over_it", lines == [0, 1], lines)

    # ----- P --------------------------------------------------------
    library = os.path.join(PROBE_DIR, "linked_piece.blend")
    bpy.data.libraries.write(library, {bpy.data.objects.new("Linked", bpy.data.meshes.new("Linked"))})
    bpy.data.objects.remove(bpy.data.objects["Linked"])
    with bpy.data.libraries.load(library, link=True) as (there, here):
        here.objects = ["Linked"]
    linked = here.objects[0]
    said_linked = [refuses(lambda: ops._refuse_linked([linked])),
                   refuses(lambda: ops._refuse_linked([linked.override_create()])), refuses(lambda: ops._refuse_linked([p]))]
    mcp_check(result, "P_linked_piece_refused",
              all("another .blend" in x for x in said_linked[:2]) and said_linked[2] == "", said_linked)

    # ----- N --------------------------------------------------------
    # P is pulled off Q in small steps; how wide the view shows the slit.
    reach = 2.0 * sum(ops.seam_ops.snap_ops._get_pair_contact_gaps(scene, p, q))
    step = 0.04 * reach
    slit = []
    for i in range(80):
        p.location.x = 0.002 - i * step          # they are 2 mm apart where they were made
        bpy.context.view_layer.update()
        x = shape()[0][:, 0]
        x = x[np.abs(x - 3.401) < 0.02 + 80 * step]
        middle = 3.402 - 0.5 * i * step
        slit.append(float(x[x > middle - 1e-6].min() - x[x < middle + 1e-6].max()))
    p.location.x = 0.0
    jumps = np.diff(slit)
    mcp_check(result, "N_closes_by_degrees",
              slit[0] < 1e-6 and abs(slit[-1] - 79 * step) < 1e-5 and jumps.min() > -1e-5
              and jumps.max() < 0.3 * reach, {"reach": reach, "jump": float(jumps.max()), "slit": slit[::8]})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
