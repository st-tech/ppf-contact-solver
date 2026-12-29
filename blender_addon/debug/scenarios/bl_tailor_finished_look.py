# File: scenarios/bl_tailor_finished_look.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How the finished view of sewn pieces looks: seams, edges, layers, lining, wear and
# fuzz. How it is made and removed is in bl_tailor_finished_view. It is judged by the
# mesh Blender evaluates for it. No solve is needed.
#
#   Q. where_a_seam_closes: halfway in an even line, or on the edge of a firm
#      piece, set by the button, the MCP tool and the Python API, and kept when
#      the view is made again.
#   R. seam_lines: drawn along the closed seams when asked, not where a facing
#      meets its edge, and gone with the view.
#   V. a_fold_line_stays_sharp: a marked one, where plain cloth is rounded.
#   W. a_turned_edge: as thick as its layers over its width, round, with the
#      pattern running round it; plain again with a width of 0.
#   S. lining: the inside, and only it, gets the material, whichever way the
#      pieces face; not where the facing group is, and not without a thickness.
#   T. near: what materials read of seams and edges is 1 there and 0 from 20 mm
#      of cloth on, whatever the mesh, and a seam the cloth turns over at is an edge.
#   U. goes_with_its_pieces: a deleted piece is no longer drawn, the last one
#      takes the view along, and undo brings each back.
#   AA. edge_material: on the cut edges that are not turned and a little way over
#      both faces, with the pattern on the cloth.
#   AB. plies: a piece of two is twice as thick, between the two at a seam, and
#      stays so when the view is made again.
#   AC. cloth_beside_a_seam_goes_along: where a seam is laid even, no triangle
#      beside it turns over, which shows as a crack.
#   AD. a_ridge_stays_up: a seam on a ridge is drawn within half a contact
#      distance of where it was solved, and at its end at an open edge right there.
#   AE. a_lapel_changes_sides_without_a_step: an edge turned to the inside below
#      a point and to the other side above it is drawn without a step there.
#   AF. a_material_reads_the_layers: on cloth coarser than the hem, a material finds
#      3 layers 5 mm inside a double hem of 6 mm and 1 at 7 mm, on both faces of the
#      cloth, and on each side of a seam what its kind lays there. Where the hem and
#      a seam cross, their layers multiply, and both borders run on straight.
#   AG. a_seam_keeps_its_line: in flat cloth a straight seam is drawn straight,
#      however uneven the triangles beside it are.
#   AH. wear_comes_from_the_frames: a ridge over a seam pales on both pieces and the
#      cloth beside it stays dark. Frames with an open seam do not count, without any
#      frame only the edges wear, and what was measured stays when the frames go.
#   AI. fuzz_roots_in_the_cloth: the fibers start on the cloth, are as many on each
#      frame and move with it, no two are alike, and they are hidden and removed with the view.
#   AK. a_dart_is_straight_to_its_tip: so is a dart, between narrow and wide triangles.
#   AJ. one_step_off: with any one modifier of the view off, a render gets no more points

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    # ----- Q, R -----------------------------------------------------
    g, col_g = _sheet("G", 5.0, 5.4, 4, 20)
    h, col_h = _sheet("H", 5.402, 5.8, 4, 20)
    for k, i in enumerate(col_g(4)):
        g.data.vertices[i].co.x += 0.0004 * (-1) ** k       # stitches that zigzag
    assign(g)
    assign(h)
    seams.add_seam(scene, g, col_g(4), h, col_h(0), name="gh")

    def line():
        x = shape()[0][:, 0]
        x = x[np.abs(x - 5.401) < 0.003]
        return [len(x), round(float(x.mean()), 5), round(float(np.abs(x - x.mean())[2:-2].max()), 6)]

    at = {"halfway": (solver.add_finished_view(["G"]), line())[1]}
    at["api"] = (solver.add_finished_view(["G"], firm=["H"]), line())[1]
    at["kept"] = (solver.add_finished_view(["G"]), line())[1]
    tool = mod("mcp.decorators").get_handler_registry()["add_finished_view"]["func"]
    told = tool({"objects": ["G"], "firm": "G", "seam_lines": True})
    at["mcp"] = line()
    bpy.context.view_layer.objects.active = g
    pressed = [ops.firm_pieces(scene)]
    for _ in range(2):
        bpy.ops.object.tailor_firm_edge()
        pressed.append(ops.firm_pieces(scene))
    mcp_check(result, "Q_where_a_seam_closes",
              all(v[0] == 21 for v in at.values())
              and [abs(at[k][1] - x) < 1e-4 for k, x in (
                  ("halfway", 5.401), ("api", 5.402), ("kept", 5.402), ("mcp", 5.4))] == [True] * 4
              and at["halfway"][2] < 0.0001 and pressed == [["G"], [], ["G"]],
              {"at": at, "pressed": pressed, "told": str(told)[:400]})

    def drawn():
        view = ops.finished_view(scene)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = got.to_mesh()
        # The groove: points of the surface pressed in from it, by more than the even cloth beside differs.
        front = [v.co for v in mesh.vertices if abs(v.co.x - 5.4) < 0.01 and 0.02 < v.co.y < 0.06]
        top = max(c.z for c in front)
        pts = [c.x for c in front if top - 0.0006 < c.z < top - 0.0001]
        got.to_mesh_clear()
        return [len(pts) > 0, not pts or max(abs(x - 5.4) for x in pts) < 0.002]

    seen = [drawn()]
    # A facing: H folded back under G. Its seam is the edge, not a line.
    for v in h.data.vertices:
        v.co.x, v.co.z = 5.4 - (v.co.x - 5.402), -0.002
    solver.add_finished_view(["G"])
    turned = drawn()
    ops.finished_view(scene).ppf_finished.seam_lines = False
    seen.append(drawn())
    ops.remove_finished_view(scene)
    left = [m.name for m in bpy.data.materials if m.get(ops.MARK)]
    mcp_check(result, "R_seam_lines", seen == [[True, True], [False, True]] and not turned[0] and left == [], {"turned": turned, "seen": seen, "left": left})

    # ----- V --------------------------------------------------------
    # G and H as a roof with its ridge along the middle of G, marked or not.
    for obj in (g, h):
        for v in obj.data.vertices:
            v.co.x = 5.4 + abs(v.co.x - 5.4) if obj is h else v.co.x
            v.co.z = -abs(v.co.x - 5.2) * 0.5
    ridge = []
    for angle in (0.0, 53.0):
        mod("mesh_ops.fold_ops").set_fold_lines(scene, g, [col_g(2)], angle, "back")
        solver.add_finished_view(["G"], thickness=0.0)
        ridge.append(round(float(shape()[0][:, 2].max()), 5))
        ops.remove_finished_view(scene)
    mcp_check(result, "V_a_fold_line_stays_sharp", abs(ridge[0]) > 0.003 and abs(ridge[1]) < 1e-4, {"ridge": ridge})

    # ----- W --------------------------------------------------------
    # The free edge of G, x = 5, turned back by 30 mm.
    for obj, x0 in ((g, 5.0), (h, 5.402)):
        for j in range(21):
            for k in range(5):
                obj.data.vertices[(col_g if obj is g else col_h)(k)[j]].co = (x0 + 0.1 * k, 0.02 * j, 0.0)
        obj.data.update()
    pattern = g.data.uv_layers.new(name="Pattern") if not g.data.uv_layers else g.data.uv_layers[0]
    for loop in g.data.loops:
        pattern.uv[loop.index].vector = g.data.vertices[loop.vertex_index].co.xy
    w = {"edges": solver.turn_edge("G", col_g(0), width=0.03, layers=2.0) is solver}
    solver.add_finished_view(["G"], thickness=0.002, smoothness=3)

    def profile():
        view = ops.finished_view(scene)
        mesh = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.array([v.co for v in mesh.vertices])
        inside = (co[:, 1] > 0.1) & (co[:, 1] < 0.3)
        thick = lambda a, b: round(float(np.ptp(co[inside & (co[:, 0] > a) & (co[:, 0] < b), 2])), 5)
        rim = [q for q in mesh.polygons if "ppf_rim_folded" in mesh.attributes and mesh.attributes["ppf_rim_folded"].data[q.index].value
               and mesh.attributes["ppf_rim"].data[q.index].value]
        us = [mesh.uv_layers.active.uv[k].vector[0] for q in rim for k in q.loop_indices]
        return [thick(4.99, 5.02), thick(5.04, 5.3), round(float(co[inside, 0].min()), 5), round(min(us), 5) if us else None]

    def outside():
        # How far the side that shows and the other lie from the flat cloth.
        view = ops.finished_view(scene)
        z = [v.co.z for v in view.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices if 5.005 < v.co.x < 5.02 and 0.1 < v.co.y < 0.3]
        return [round(max(z), 5), round(-min(z), 5)]

    w["turned"], w["sides"] = profile(), outside()
    solver.turn_edge("G", col_g(0), width=0.03, layers=2.0, turned_over=True)
    w["over"] = [outside(), [e["turned_over"] for e in solver.get_turned_edges("G")]]
    solver.turn_edge("G", col_g(0), width=0.03, layers=2.0)
    w["listed"] = [[len(e["vertices"]), round(e["width"], 4), e["layers"]] for e in solver.get_turned_edges("G")]
    w["refused"] = [refuses(lambda: solver.turn_edge("G", [col_g(1)[3], col_g(1)[4]])), refuses(lambda: solver.turn_edge("G", [3])),
                    refuses(lambda: solver.turn_edge("Nope"))]
    solver.turn_edge("G", width=0.0)
    w["plain"], w["none"] = profile(), solver.get_turned_edges("G")
    solver.turn_edge("G")                       # every edge but the sewn one
    w["free"] = sum(len(e["vertices"]) - 1 for e in solver.get_turned_edges("G"))
    solver.turn_edge("G", width=0.0)
    # The buttons, in Edit Mode, on a piece cut from its UV map: the mesh holds
    # no UV value there.
    of_g = ops.seam_ops._assigned_of(scene, g)
    before = of_g.rest_shape_source
    of_g.rest_shape_source, of_g.pattern_uv_map = "UV_PATTERN", pattern.name
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    g.select_set(True)
    bpy.context.view_layer.objects.active = g
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="EDGE")
    bpy.ops.mesh.select_all(action="DESELECT")
    edited = bmesh.from_edit_mesh(g.data)
    free = {frozenset(e) for e in zip(col_g(0)[:-1], col_g(0)[1:])}
    for e in edited.edges:
        e.select_set(frozenset(v.index for v in e.verts) in free)
    edited.select_flush_mode()
    w["pressed"] = [sorted(bpy.ops.object.tailor_turn_edge(width=0.03)), sorted(bpy.ops.object.tailor_topstitch(offset=0.01))]
    bpy.ops.object.mode_set(mode="OBJECT")
    w["pressed"].append(sum(len(e["vertices"]) - 1 for e in solver.get_turned_edges("G")))
    of_g.rest_shape_source = before
    for obj in [o for o in bpy.data.objects if "ppf_topstitch" in o]:
        bpy.data.objects.remove(obj)
    ops.remove_finished_view(scene)
    solver.turn_edge("G", width=0.0)
    mcp_check(result, "W_a_turned_edge", w["edges"] and w["turned"] == [0.004, 0.002, 4.998, round(5.0 - 0.001 * np.pi, 5)]
              and sorted(w["sides"]) == [0.00125, 0.00275] and w["over"] == [w["sides"][::-1], [True]]
              and w["listed"] == [[21, 0.03, 2.0]] and all(w["refused"]) and w["plain"][:3] == [0.002, 0.002, 5.0]
              and w["none"] == [] and w["free"] == 28 and w["pressed"] == [["FINISHED"], ["FINISHED"], 20], w)

    # ----- AA -------------------------------------------------------
    # The cut edges in a material of their own; half of x = 5 is turned.
    def drawn_mesh():
        return ops.finished_view(scene).evaluated_get(bpy.context.evaluated_depsgraph_get()).data

    def painted(lo, hi):
        # The faces in the material between y = lo and hi beside x = 5: how many, how
        # far they go over the face and out of it, and how far the pattern is off the
        # cloth on what lies flat.
        mesh = drawn_mesh()
        number = next((k for k, m in enumerate(mesh.materials) if m is not None and m.name == "Edge paint"), None)
        on = [q for q in mesh.polygons if q.material_index == number and q.center.x < 5.1 and lo < q.center.y < hi]
        co = [mesh.vertices[k].co for q in on for k in q.vertices]
        lap = [k for q in on if abs(q.normal.z) > 0.99 for k in q.loop_indices]
        off = [(mesh.uv_layers.active.uv[k].vector - mesh.vertices[mesh.loops[k].vertex_index].co.xy).length for k in lap]
        out = [q.normal.z * q.center.z > 0.0 for q in on if abs(q.normal.z) > 0.99]
        return [len(on) > 0, *([round(max(c.x for c in co) - 5.0, 5), round(min(c.x for c in co) - 5.0, 5),
                                round(max(off), 4) if off else None, bool(out) and all(out)] if on else [])]

    def slit():
        # How far the sides of the rim lie from the open edges of the faces they meet.
        mesh = drawn_mesh()
        rim, side = mesh.attributes["ppf_rim"].data, mesh.attributes["ppf_side"].data
        on = sorted({k for q in mesh.polygons if rim[q.index].value for k in q.vertices if abs(side[k].value) > 0.999})
        edges = {}
        for q in mesh.polygons:
            if not rim[q.index].value:
                for e in q.edge_keys:
                    edges[e] = edges.get(e, 0) + 1
        ends = np.array([[mesh.vertices[k].co for k in e] for e, n in edges.items() if n == 1])
        at = np.array([mesh.vertices[k].co for k in on])[:, None]
        way = ends[:, 1] - ends[:, 0]
        t = np.clip(((at - ends[:, 0]) * way).sum(2) / (way * way).sum(1), 0.0, 1.0)
        return round(float(np.linalg.norm(ends[:, 0] + t[..., None] * way - at, axis=2).min(1).max()), 6)

    bpy.data.materials.new("Edge paint")
    solver.turn_edge("G", col_g(0)[:11], width=0.03, layers=2.0)
    x = {"told": solver.add_finished_view(["G"], thickness=0.002, smoothness=1, edge="Edge paint")["edge"]}
    x["plain"], x["turned"] = painted(0.24, 0.36), painted(0.04, 0.16)
    x["kept"] = solver.add_finished_view(["G"])["edge"]
    x["refused"] = bool(refuses(lambda: solver.add_finished_view(["G"], edge="Nope")))
    x["cleared"] = [solver.add_finished_view(["G"], edge="")["edge"], painted(0.0, 0.4)]
    # Curved, as cloth lies: there the turned edge starts to be thick.
    flat = [v.co.z for v in g.data.vertices]
    for v in g.data.vertices:
        v.co.z = 0.03 * np.sin(20.0 * v.co.y + 8.0 * v.co.x)
    x["slit"] = slit()
    for v, z in zip(g.data.vertices, flat):
        v.co.z = z
    solver.turn_edge("G", width=0.0)
    # Plain, the edge is round in the render only.
    rounds = [m for m in ops.finished_view(scene).modifiers if m.name in ("Turned Sides", "Turned Rim", "Turned Shade")]
    x["round"] = [[m.show_viewport for m in rounds], [m.show_render for m in rounds]]
    for m in rounds:
        m.show_viewport = True
    x["round"].append(round(min(v.co.x for v in drawn_mesh().vertices) - 5.0, 5))
    ops.remove_finished_view(scene)
    mcp_check(result, "AA_edge_material", x["told"] == x["kept"] == "Edge paint" and x["plain"] == [True, 0.0003, -0.00045, 0.0, True]
              and x["turned"] == [False] and x["refused"] and x["cleared"] == ["", [False]] and x["slit"] < 2e-6
              and x["round"] == [[False] * 3, [True] * 3, -0.00045], x)

    # ----- AB -------------------------------------------------------
    # G of two plies, H of one. They meet at x = 5.4.
    def thick(at):
        z = [v.co.z for v in drawn_mesh().vertices if abs(v.co.x - at) < 0.02 and 0.1 < v.co.y < 0.3]
        return round(max(z) - min(z), 4)

    y = {"told": solver.add_finished_view(["G"], plies={"G": 2})["plies"], "thick": [thick(5.2), thick(5.7)]}
    seam = [v.co.z for v in drawn_mesh().vertices if abs(v.co.x - 5.401) < 0.0015 and 0.1 < v.co.y < 0.3]
    y["seam"] = round(max(seam) - min(seam), 4)
    y["kept"] = solver.add_finished_view(["G"])["plies"]
    y["refused"] = [bool(refuses(lambda: solver.add_finished_view(["G"], plies={"Nope": 2}))),
                    bool(refuses(lambda: solver.add_finished_view(["G"], plies={"G": 0}))), thick(5.2)]
    h.ppf_tailor.plies = 1.5                    # the field in the panel, without a rebuild
    y["panel"] = thick(5.7)
    y["none"] = [solver.add_finished_view(["G"], plies={})["plies"], thick(5.2), thick(5.7)]
    ops.remove_finished_view(scene)
    mcp_check(result, "AB_plies", y["told"] == y["kept"] == {"G": 2.0} and y["thick"] == [0.004, 0.002] and y["seam"] == 0.003
              and y["refused"] == [True, True, 0.004] and y["panel"] == 0.003 and y["none"] == [{}, 0.002, 0.002], y)

    # ----- S --------------------------------------------------------
    # A tube of two sewn halves round x = 8, one of them inside out.
    def half(name, start):
        turn = np.linspace(start, start + np.pi, 9)
        verts = [(8.0 + 0.2 * np.cos(t), 0.2 * np.sin(t), 0.05 * j) for j in range(6) for t in turn]
        faces = [(j * 9 + i, j * 9 + i + 1, j * 9 + i + 10, j * 9 + i + 9) for j in range(5) for i in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces if name == "T1" else [f[::-1] for f in faces])
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        return obj

    t1, t2 = half("T1", 0.0), half("T2", np.pi)
    rows = lambda i: [j * 9 + i for j in range(6)]
    seams.add_seam(scene, t1, rows(8), t2, rows(0), name="t")
    hem = t1.vertex_groups.new(name="Hem")
    hem.add([i for i in range(54) if i < 18], 1.0, "REPLACE")       # the lowest row of faces
    satin = bpy.data.materials.new("Satin")

    def lined():
        # The satin faces inside and outside, and how many of them lie in the hem of T1.
        view = ops.finished_view(scene)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = got.to_mesh()
        slots = [m.name if m else "" for m in mesh.materials]
        out = [0, 0, 0]
        line = []
        for p in mesh.polygons:
            if slots and slots[p.material_index] == "Satin":
                x, y, z = p.center
                away = p.normal.x * (x - 8.0) + p.normal.y * y
                out[0 if away < 0.0 else 1] += 1
                out[2] += z < 0.045 and y > 0.02
                line += [mesh.vertices[k].co.z for k in p.vertices if y > 0.17]
        area = sum(p.area for p in mesh.polygons if slots and slots[p.material_index] == "Satin")
        got.to_mesh_clear()
        return out + [round(area, 4), round(min(line), 4) if line else None]

    side = {}
    solver.add_finished_view(["T1"], smoothness=1, thickness=0.002, lining="Satin")
    side["t1"] = lined()
    t1.data.flip_normals()
    t2.data.flip_normals()
    solver.add_finished_view(["T1"])
    side["flipped"] = lined()
    solver.add_finished_view(["T1"], facing="Hem")
    side["hem"] = lined()
    look = ops.finished_view(scene, t1).ppf_finished
    look.smoothness = 0
    side["coarse"] = lined()
    look.thickness = 0.0
    side["single"] = lined()
    look.thickness = 0.002
    look.lining = None
    side["none"] = lined()
    side["refused"] = [refuses(lambda: solver.add_finished_view(["T1"], lining="Nope")),
                       refuses(lambda: solver.add_finished_view(["T1"], facing="Nope"))]
    look.facing = "Nope"
    side["red"] = [ops.has_facing(ops.finished_view(scene, t1)), len(solver.add_finished_view(["T1"], lining="", facing="")["lining"])]
    inside = 80 * 4
    mcp_check(result, "S_lining",
              side["t1"][:2] == [inside, 0] and side["flipped"][:2] == [inside, 0] and side["t1"][2] > 0
              # Painted up to 0.05 and not at 0.10: it ends there, on the coarse mesh too.
              and side["t1"][4] < 0.001 and all(side[k][1] == 0 and 0.045 < side[k][4] < 0.09 for k in ("hem", "coarse"))
              and side["single"][:2] == [0, 0] and side["none"][:2] == [0, 0]
              and "material" in side["refused"][0] and "vertex group" in side["refused"][1] and side["red"] == [False, 0],
              side)
    ops.remove_finished_view(scene)

    # ----- T --------------------------------------------------------
    # Columns 5 mm apart, one halfway between any two edges, where the distance
    # has a kink; the rows differ, and M is folded over at its middle.
    k, col_k = _sheet("K", 9.0, 9.04, 8, 10)
    m, col_m = _sheet("M", 9.0405, 9.0805, 8, 30)
    assign(k)
    assign(m)
    seams.add_seam(scene, k, col_k(8), m, col_m(0), name="km")
    fold = m.data.attributes.new("ppf_fold_angle", "FLOAT", "EDGE")
    for edge in m.data.edges:
        if set(edge.vertices) <= set(col_m(4)):
            fold.data[edge.index].value = -180.0

    def off_by(turned):
        # The largest error of the two, away from the upper and lower edge.
        view = ops.finished_view(scene)
        mesh = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        got = {n: [a.value for a in mesh.attributes[n].data] for n in ("ppf_seam_near", "ppf_edge_near")}
        by = [a.value for a in mesh.attributes["ppf_vertex"].data]
        worst = [0.0, 0.0]
        for i, v in enumerate(mesh.vertices):
            x = v.co.x - 9.0402
            if not 0.1 < v.co.y < 0.9 or (turned and v.co.z > -0.0015):
                continue
            along = abs(x)
            to_edge = min(abs(along - 0.04), abs(along - 0.02) if turned or x > 0.0 else 1.0, along if turned else 1.0)
            near = [0.0 if turned else max(0.0, 1.0 - along / 0.02), max(0.0, 1.0 - to_edge / 0.02)]
            worst = [max(w, abs(got[n][i] - a)) for w, n, a in zip(worst, got, near)]
        view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
        return [round(w, 3) for w in worst]

    solver.add_finished_view(["K"], smoothness=1, thickness=0.0)
    near = {"flat": off_by(False)}
    for v in m.data.vertices:              # folded back under K, the view left as it is
        v.co.x, v.co.z = 9.04 - (v.co.x - 9.0405), -0.002
    m.data.update()
    bpy.context.view_layer.update()
    near["turned"] = off_by(True)
    mcp_check(result, "T_near", max(near["flat"] + near["turned"]) < 0.06, near)

    # ----- U --------------------------------------------------------
    # From here on only names: an undo makes the objects anew.
    def delete(name):
        bpy.ops.object.select_all(action="DESELECT")
        bpy.data.objects[name].select_set(True)
        bpy.ops.object.delete()
        bpy.context.view_layer.update()
        bpy.ops.ed.undo_push(message="deleted " + name)

    def drawn_of():
        bpy.context.view_layer.update()
        if bpy.app.timers.is_registered(ops._remove_empty_view):       # what Blender runs next
            ops._remove_empty_view()
        now = bpy.context.scene
        view = ops.finished_view(now)
        if view is None:
            return [0, any(o.hide_render for o in now.objects if o.name in ("K", "M"))]
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
        points = len(got.to_mesh().vertices)
        got.to_mesh_clear()
        return [points, bool(ops.view_problem(now))]

    bpy.ops.ed.undo_push(message="before")
    seen = [drawn_of()]
    for name in ("K", "M"):
        delete(name)
        seen.append(drawn_of())
    for step in (bpy.ops.ed.undo, bpy.ops.ed.redo, bpy.ops.ed.undo, bpy.ops.ed.undo):
        step()
        seen.append(drawn_of())
    whole = seen[0][0]
    mcp_check(result, "U_goes_with_its_pieces",
              whole > seen[1][0] > 0 and seen[0] == [whole, False] and seen[1][1] and seen[2] == [0, False]
              and seen[3] == seen[1] and seen[4] == [0, False] and seen[5] == seen[1] and seen[6] == [whole, False], seen)

    # ----- AC -------------------------------------------------------
    # A corner of leather as it is solved: its seam steps to and fro by a third of a
    # cell, and is laid even by more than the cells of the drawn surface are wide.
    def side(name, way):
        ys = np.arange(0.0, 0.201, 0.01)
        rows = [np.where(np.arange(len(ys)) % 2, 0.003, -0.003) * (i == 0) + 0.01 * i * way for i in range(7)]
        turn = lambda x: (9.0 + min(x, 0.0) + max(x, 0.0) * 0.17, max(x, 0.0) * 0.98)
        verts = [(turn(x)[0], float(y), turn(x)[1]) for row in rows for x, y in zip(row, ys)]
        m, faces = len(ys), []
        for i in range(6):
            for j in range(m - 1):
                q = [i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1][::way]
                faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if j % 2 else [(q[0], q[1], q[3]), (q[1], q[2], q[3])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        return obj, list(range(m))

    # Undo above has made new ones of all of these.
    scene = bpy.context.scene
    group = next(groups.iterate_active_object_groups(scene))
    left, run_left = side("Corner left", -1)
    right, run_right = side("Corner right", 1)
    bpy.context.view_layer.update()
    seams.add_seam(scene, left, run_left, right, run_right, name="corner")
    ops.remove_finished_view(scene)
    solver.add_finished_view(["Corner left"], smoothness=3, thickness=0.0)
    view, across = ops.finished_view(scene), []
    for upto in ("Smooth", "Even Seams"):
        for m in view.modifiers:
            m.show_viewport = m.name in ("Sew", "Smooth", upto)
        mesh = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        mesh.calc_loop_triangles()
        at = np.array([v.co[:] for v in mesh.vertices])
        tri = np.array([t.vertices[:] for t in mesh.loop_triangles])
        across.append(np.cross(at[tri[:, 1]] - at[tri[:, 0]], at[tri[:, 2]] - at[tri[:, 0]]))
        line = [e.index for e, on in zip(mesh.edges, mesh.attributes["ppf_seam_line"].data) if on.value]
        ends = np.unique([mesh.edges[k].vertices[:] for k in line])
        middle = ends[(at[ends, 1] > 0.05) & (at[ends, 1] < 0.15)]
        wander = float(np.ptp(at[middle, 0]))
    turned = int((np.einsum("ij,ij->i", *across) <= 0).sum())
    mcp_check(result, "AC_cloth_beside_a_seam_goes_along", turned == 0 and wander < 5e-4 and len(tri) > 10000,
              {"turned_over": turned, "wander": wander, "triangles": len(tri)})

    # ----- AD -------------------------------------------------------
    def slope(name, way, drop=0.6):
        n, h = 9, 0.012
        verts = [(11.0 + way * i * h * np.cos(drop), j * h, -i * h * np.sin(drop)) for i in range(n) for j in range(n)]
        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                q = [i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1][::way]
                faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        return obj, list(range(n))

    ops.remove_finished_view(scene)
    a, run_a = slope("Ridge left", -1)
    b, run_b = slope("Ridge right", 1)
    bpy.context.view_layer.update()
    seams.add_seam(scene, a, run_a, b, run_b, name="ridge")
    solver.add_finished_view(["Ridge left"], smoothness=2, thickness=0.0)
    half = 500.0 * ops.reach_of(scene, [a, b])

    def under():
        # How far the drawn ridge lies under the solved one, in mm: its middle, its ends.
        bpy.context.view_layer.update()
        view = ops.finished_view(scene, a)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        at = np.array([v.co[:] for v in got.vertices])
        at = at[np.abs(at[:, 0] - 11.0) < 2e-3]
        top = lambda y: float(at[np.abs(at[:, 1] - y) < 2e-3][:, 2].max())
        return [round(-1000.0 * v, 3) for v in (min(top(0.012 * k) for k in range(2, 7)), top(0.0), top(0.096))]

    ridge = {"half": round(half, 3), "drawn": under()}
    mcp_check(result, "AD_a_ridge_stays_up",
              ridge["drawn"][0] < half + 0.1 and max(np.abs(ridge["drawn"][1:])) < 0.1, ridge)

    # ----- AE -------------------------------------------------------
    from importlib import import_module
    core = import_module(ops.__package__.rsplit(".", 1)[0] + ".core.finished")
    turning = import_module(ops.__package__ + ".turn_edge_ops")
    ops.remove_finished_view(scene)
    cell, rows = 0.005, 41
    verts = [(12.0 + i * cell, j * cell, 0.0) for j in range(rows) for i in range(13)]
    faces = [(13 * j + i, 13 * j + i + 1, 13 * (j + 1) + i + 1, 13 * (j + 1) + i) for j in range(rows - 1) for i in range(12)]
    mesh = bpy.data.meshes.new("Lapel")
    mesh.from_pydata(verts, [], faces)
    lapel = bpy.data.objects.new("Lapel", mesh)
    scene.collection.objects.link(lapel)
    assign(lapel)
    other = bpy.data.objects.new("Lapel under", mesh.copy())
    other.location.z = -0.1
    scene.collection.objects.link(other)
    assign(other)
    bpy.context.view_layer.update()
    far_side = [13 * j + 12 for j in range(rows)]
    seams.add_seam(scene, lapel, far_side, other, far_side, name="lapel")
    solver.add_finished_view(["Lapel"], smoothness=1, thickness=0.001)
    front = [13 * j for j in range(rows)]
    turning.turn(scene, lapel, [front[:21]], width=0.006, layers=3.0, turned_over=False)
    turning.turn(scene, lapel, [front[20:]], width=0.006, layers=3.0, turned_over=True)

    def edge_steps():
        # Along the front edge: the height of the middle of the cloth, in mm.
        bpy.context.view_layer.update()
        view = ops.finished_view(scene, lapel)
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        at = np.array([v.co[:] for v in got.vertices])
        at = at[(np.abs(at[:, 0] - 12.003) < 0.0015) & (np.abs(at[:, 2]) < 0.01)]
        ys = np.arange(0.01, 0.19, 0.0025)
        mid = [1000.0 * (lambda z: (z.max() + z.min()) / 2)(at[np.abs(at[:, 1] - y) < 0.0014][:, 2]) for y in ys]
        return round(float(np.abs(np.diff(mid)).max()), 3), round(float(max(mid) - min(mid)), 3)

    with_change, whole_way = edge_steps()
    kept, core.CHANGES = core.CHANGES, 1e-6
    try:
        ops.update_look(scene, ops.finished_view(scene, lapel))
        without, _ = edge_steps()
    finally:
        core.CHANGES = kept
        ops.update_look(scene, ops.finished_view(scene, lapel))
    lapels = {"largest_step_mm": with_change, "without_the_change": without, "from_side_to_side": whole_way}
    mcp_check(result, "AE_a_lapel_changes_sides_without_a_step",
              whole_way > 1.0 and with_change < 0.1 * whole_way and without > 0.2 * whole_way, lapels)

    # ----- AF -------------------------------------------------------
    from mathutils.interpolate import poly_3d_calc

    def panel(name, x0):
        verts = [(x0 + i * 0.01, j * 0.01, 0.0) for j in range(9) for i in range(9)]
        faces = [(9 * j + i, 9 * j + i + 1, 9 * (j + 1) + i + 1, 9 * (j + 1) + i) for j in range(8) for i in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        return obj

    def layers_at(view, points):
        # What a material finds at *points* (x, y), seen from above and from below.
        got = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        told = [got.attributes[name] for name in (ops.STRIP_DEPTH, ops.STRIP_LAYERS, ops.ALLOWANCE_DEPTH,
                                                       ops.ALLOWANCE_LAYERS, ops.PIECE_PLIES)]
        assert all(a.domain == "CORNER" for a in told)
        found = {point: [] for point in points}
        for p in got.polygons:
            at = [got.vertices[v].co for v in p.vertices]
            if abs(p.normal.z) < 0.5:
                continue
            for x, y in points:
                if min(v.x for v in at) <= x <= max(v.x for v in at) and min(v.y for v in at) <= y <= max(v.y for v in at):
                    w = poly_3d_calc(at, type(at[0])((x, y, at[0].z)))
                    depth, count, sewn, more, plies = (sum(k * a.data[c].value for k, c in zip(w, p.loop_indices)) for a in told)
                    found[x, y].append(round(plies * (count if depth > 0.0 else 1.0) * (more if sewn > 0.0 else 1.0), 3))
        return [sorted(set(found[point])) for point in points], min(len(v) for v in found.values())

    layered, wrong = {}, []
    for number, (kind, on_a, on_b) in enumerate((("open", 2, 2), ("to_one_side", 3, 1), ("felled", 4, 1))):
        ops.remove_finished_view(scene)
        x0 = 13.0 + number
        one, two = panel(f"Layers {kind} a", x0), panel(f"Layers {kind} b", x0 + 0.081)
        bpy.context.view_layer.update()
        seams.add_seam(scene, one, [9 * j + 8 for j in range(9)], two, [9 * j for j in range(9)], name="layers",
                       allowance=kind, allowance_width=0.007, allowance_on="a")
        for each in (one, two):
            turning.turn(scene, each, [list(range(9))], width=0.006, layers=3.0, turned_over=False)
        solver.add_finished_view([one.name], smoothness=1, thickness=0.0004)
        bpy.context.view_layer.update()
        mid = x0 + 0.0805
        places = [(x0 + 0.033, 0.005), (x0 + 0.033, 0.007), (mid - 0.006, 0.043), (mid - 0.0085, 0.043),
                  (mid + 0.006, 0.043), (mid + 0.0085, 0.043),
                  (mid - 0.006, 0.005), (mid - 0.0085, 0.005), (mid - 0.006, 0.007), (mid + 0.006, 0.005)]
        got, faces_there = layers_at(ops.finished_view(scene, one), places)
        layered[kind] = got
        if got != [[3.0], [1.0], [float(on_a)], [1.0], [float(on_b)], [1.0],
                   [3.0 * on_a], [3.0], [float(on_a)], [3.0 * on_b]] or faces_there < 2:
            wrong.append((kind, faces_there))
    mcp_check(result, "AF_a_material_reads_the_layers", not wrong, {"wrong": wrong, "layers": layered})

    # ----- AG -------------------------------------------------------
    ops.remove_finished_view(scene)
    pieces = []
    for name, way in (("Even", 1), ("Uneven", -1)):
        # 9 by 9 points, 12 mm apart, at the seam x = 14. One square is cut the other
        # way: of the two points of the seam at it, one has 7 edges and one has 5.
        at = [(14.0 + way * i * 0.012, j * 0.012, 0.0) for i in range(9) for j in range(9)]
        faces = []
        for i in range(8):
            for j in range(8):
                q = [i * 9 + j, (i + 1) * 9 + j, (i + 1) * 9 + j + 1, i * 9 + j + 1][::way]
                q = q[1:] + q[:1] if (name, i, j) == ("Uneven", 0, 3) else q
                faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        pieces.append(obj)
    bpy.context.view_layer.update()
    seams.add_seam(scene, pieces[0], list(range(9)), pieces[1], list(range(9)), name="line")
    solver.add_finished_view(["Even"], smoothness=2, thickness=0.0)
    bpy.context.view_layer.update()
    mesh = ops.finished_view(scene, pieces[0]).evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    ends = np.unique([e.vertices[:] for e, on in zip(mesh.edges, mesh.attributes["ppf_seam_line"].data) if on.value])
    aside = 1000.0 * float(max(abs(mesh.vertices[int(k)].co.x - 14.0) for k in ends))
    mcp_check(result, "AG_a_seam_keeps_its_line", len(ends) > 20 and aside < 0.2, {"aside_mm": round(aside, 3), "points": len(ends)})

    # ----- AH -------------------------------------------------------
    # A ridge runs over two pieces and their seam. The faces of the second look down.
    ops.remove_finished_view(scene)
    pc2, finished_hold, wear_ops = mod("core.pc2"), mod("core.finished_hold"), mod("mesh_ops.wear_ops")
    long, wide, cell = 24, 32, 0.005
    pieces, flat = [], {}
    for name, x0 in (("Worn A", 16.0), ("Worn B", 16.0 + long * cell)):
        at = [(x0 + i * cell, j * cell, 0.0) for i in range(long + 1) for j in range(wide + 1)]
        faces = [[i * (wide + 1) + j, (i + 1) * (wide + 1) + j, (i + 1) * (wide + 1) + j + 1, i * (wide + 1) + j + 1]
                 [::1 if name == "Worn A" else -1] for i in range(long) for j in range(wide)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        assign(obj)
        pieces.append(obj)
        flat[obj] = np.array(at)
    bpy.context.view_layer.update()
    seams.add_seam(scene, pieces[0], [long * (wide + 1) + j for j in range(wide + 1)], pieces[1], list(range(wide + 1)), name="worn")

    def worn():
        # The wear drawn on the ridge of each piece, beside it, far from it, and at the cut end.
        bpy.context.view_layer.update()
        mesh = ops.finished_view(scene, pieces[0]).evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        if wear_ops.WEAR not in mesh.attributes:
            return None
        at, value = np.empty(3 * len(mesh.vertices)), np.empty(len(mesh.vertices))
        mesh.vertices.foreach_get("co", at)
        mesh.attributes[wear_ops.WEAR].data.foreach_get("value", value)
        at = at.reshape(-1, 3)
        near = lambda x, y: float(value[(np.abs(at[:, 0] - x) < 0.004) & (np.abs(at[:, 1] - y) < 0.002)].mean())
        return [round(near(x, y), 2) for x, y in ((16.06, 0.08), (16.18, 0.08), (16.06, 0.055), (16.06, 0.025), (16.06, 0.0))]

    def frames(*made):
        # One file for each piece; of each frame how high the ridge is and how far B is away.
        for obj in pieces:
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rows = []
            for high, away in made:
                row = flat[obj].copy()
                row[:, 2] += high * np.exp(-((row[:, 1] - 0.08) / 0.012) ** 2)
                row[:, 0] += away * (obj == pieces[1])
                rows.append(row.astype(np.float32))
            pc2.write_pc2(path, np.stack(rows))
            mod("core.cache_files").release_all()
        finished_hold.brought()
        finished_hold.settle(look=False)
        bpy.context.view_layer.update()

    w = {"none": solver.add_finished_view(["Worn A"], smoothness=1, thickness=0.0).get("wear_missing", ""), "off": worn()}
    w["first"] = solver.add_finished_view("Worn A", wear=1.0)["wear_missing"]
    w["edges"] = worn()
    frames((0.0, 0.3), (0.0, 0.0), (0.012, 0.0), (0.012, 0.0))
    w["ridge"] = worn()
    solver.add_finished_view("Worn A", wear=0.5)
    w["half"] = worn()
    solver.add_finished_view("Worn A", wear=1.0)
    frames((-0.012, 0.0), (0.012, 0.3))                       # the ridge only while the seam is open
    w["valley"] = worn()
    for obj in pieces:
        os.remove(pc2.get_pc2_path(pc2.object_pc2_key(obj)))
    w["kept"] = [worn(), solver.add_finished_view("Worn A").get("wear_missing", ""), worn()]
    frames((0.012, 0.3))
    w["open"] = [wear_ops.missing(ops.finished_view(scene, pieces[0])), worn()]
    w["beyond"] = mod("mcp.decorators").get_handler_registry()["add_finished_view"]["func"]({"objects": "Worn A", "wear": 1.5})["status"]
    for obj in pieces:
        os.remove(pc2.get_pc2_path(pc2.object_pc2_key(obj)))
    near = lambda a, b: max(abs(x - y) for x, y in zip(a, b)) < 0.03
    mcp_check(result, "AH_wear_comes_from_the_frames",
              w["none"] == "" and w["off"] is None and w["first"].startswith("No frames yet") and w["edges"][:4] == [0.0] * 4 and w["edges"][4] > 0.4
              and min(w["ridge"][:2]) > 0.6 and abs(w["ridge"][0] - w["ridge"][1]) < 0.05 and w["ridge"][2] < -0.1 and abs(w["ridge"][3]) < 0.1
              and near(w["half"], [0.5 * v for v in w["ridge"]]) and max(w["valley"][:2]) < -0.6
              and near(w["kept"][0], w["valley"]) and w["kept"][1] == "" and near(w["kept"][2], w["valley"])
              and w["open"][0].startswith("The seams are open") and near(w["open"][1], w["edges"]) and w["beyond"] == "error", w)

    # ----- AI -------------------------------------------------------
    fuzz_ops = mod("mesh_ops.fuzz_ops")
    solver.add_finished_view("Worn A", wear=0.0, fuzz=0.05)
    view = ops.finished_view(scene, pieces[0])
    f = {"bare": [fuzz_ops.missing(view) != "", fuzz_ops.fibers(view) is None]}
    cloth = bpy.data.materials.new("Fuzzy")
    for obj in pieces:
        obj.data.materials.append(cloth)
        layer = obj.data.uv_layers.new(name="UVMap")
        for loop in obj.data.loops:
            layer.data[loop.index].uv = flat[obj][loop.vertex_index][:2]
    solver.add_finished_view("Worn A")

    def grown():
        # Where each fiber starts, and its spot on the map.
        view = ops.finished_view(scene, pieces[0])
        hair = fuzz_ops.fibers(view)
        hair.hide_viewport = False
        bpy.context.view_layer.update()
        got = hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        at = np.empty(3 * len(got.points), dtype=np.float32)
        got.attributes["position"].data.foreach_get("vector", at)
        spot = np.empty(2 * len(got.curves), dtype=np.float32)
        got.attributes["UVMap"].data.foreach_get("vector", spot)
        hair.hide_viewport = True
        return at.reshape(len(got.curves), -1, 3), spot.reshape(-1, 2)

    there, spot = grown()
    f["count"] = len(there)
    f["root_off_mm"] = 1000.0 * float(np.abs(there[:, 0, :2] - spot).max())
    f["depth_mm"] = 1000.0 * float(np.abs(there[:, 0, 2]).max())
    f["length_mm"] = 1000.0 * float(np.linalg.norm(there[:, -1] - there[:, 0], axis=1).max())
    for obj in pieces:
        for v in obj.data.vertices:
            v.co.z += 0.02
        obj.data.update()
    lifted, moved_spot = grown()
    f["same"] = lifted.shape == there.shape and float(np.abs(lifted - there - [0.0, 0.0, 0.02]).max()) < 1e-5 and bool((moved_spot == spot).all())
    view = ops.finished_view(scene, pieces[0])
    hair = fuzz_ops.fibers(view)
    f["hidden"] = [hair.hide_viewport]
    hair.hide_viewport = False              # what is hidden there is not evaluated
    for hidden in (True, False):
        view.hide_render = hidden
        bpy.context.view_layer.update()
        f["hidden"].append(hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).hide_render)
    hair.hide_viewport = True
    left = lambda: [len([b for b in kind if b.get(fuzz_ops.MARK)]) for kind in (bpy.data.objects, bpy.data.materials)] + [
        len([g for g in bpy.data.node_groups if g.name.startswith("Finished View Fuzz")])]
    f["on"] = left()
    solver.add_finished_view("Worn A", fuzz=0.0)
    f["off"] = left()
    solver.add_finished_view("Worn A", fuzz=0.05)
    bpy.data.objects.remove(ops.finished_view(scene, pieces[0]))
    solver.add_finished_view("Worn A", fuzz=0.0)
    f["by_hand"] = left()
    # A turned edge has a round rim of many narrow faces.
    turning.turn(scene, pieces[0], [list(range(wide + 1))], width=0.006, layers=3.0, turned_over=False)
    solver.add_finished_view("Worn A", thickness=0.001, fuzz=0.05)
    there, _spot = grown()
    # Each grows its own way: copies side by side make tufts. A copy on a face that looks
    # another way is turned, but as long from point to point.
    steps = np.round(1e6 * np.linalg.norm(np.diff(there, axis=1), axis=2) / 0.5)
    order = np.lexsort(steps.T)
    twins = (steps[order[1:]] == steps[order[:-1]]).all(axis=1)
    f["alike"] = int((twins & (np.linalg.norm(there[order[1:], 0] - there[order[:-1], 0], axis=1) < 0.005)).sum())
    mcp_check(result, "AI_fuzz_roots_in_the_cloth",
              f["bare"] == [True, True] and 3000 < f["count"] < 40000 and f["root_off_mm"] < 0.1 and 0.0 < f["depth_mm"] < 0.1
              and 1.0 < f["length_mm"] < 4.0 and f["alike"] == 0 and f["same"] and f["hidden"] == [True, True, False]
              and f["on"] == [1, 1, 1] and f["off"] == f["by_hand"] == [0, 0, 0], f)

    # ----- AK -------------------------------------------------------
    ops.remove_finished_view(scene)
    # A sheet slit at x = 16 from below to its middle, 5 mm to a cell on the left of the
    # slit and 12 mm on the right. The two sides of the slit share the vertex at its end.
    at, faces, across = {}, [], [-0.02, -0.015, -0.01, -0.005, 0.0, 0.012, 0.024, 0.036, 0.048]
    for j in range(11):
        for i, x in enumerate(across):
            at[i, j, 0] = (16.0 + x, 0.009 * j, 0.0)
            if i == 4 and j < 5:
                at[i, j, 1] = at[i, j, 0]
    number = {k: n for n, k in enumerate(at)}
    corner = lambda i, j, right: number[i, j, 1 if (i, j, 1) in number and right else 0]
    for j in range(10):
        for i in range(8):
            q = [corner(i, j, i >= 4), corner(i + 1, j, i >= 4), corner(i + 1, j + 1, i >= 4), corner(i, j + 1, i >= 4)]
            faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh = bpy.data.meshes.new("Dart")
    mesh.from_pydata(list(at.values()), [], faces)
    dart = bpy.data.objects.new("Dart", mesh)
    scene.collection.objects.link(dart)
    assign(dart)
    bpy.context.view_layer.update()
    seams.add_seam(scene, dart, [corner(4, j, False) for j in range(6)], dart, [corner(4, j, True) for j in range(6)], name="dart")
    solver.add_finished_view(["Dart"], smoothness=2, thickness=0.0)
    bpy.context.view_layer.update()
    mesh = ops.finished_view(scene, dart).evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    ends = np.unique([e.vertices[:] for e, on in zip(mesh.edges, mesh.attributes["ppf_seam_line"].data) if on.value])
    line = np.array([mesh.vertices[int(k)].co[:] for k in ends])
    aside, top = 1000.0 * float(np.abs(line[:, 0] - 16.0).max()), float(line[:, 1].max())
    mcp_check(result, "AK_a_dart_is_straight_to_its_tip", len(ends) == 21 and aside < 0.2 and abs(top - 0.045) < 3e-4,
              {"aside_mm": round(aside, 3), "points": len(ends), "top": round(top, 5),
               "line": [(round(1000.0 * (x - 16.0), 2), round(1000.0 * y, 1)) for x, y, _z in sorted(line.tolist(), key=lambda q: q[1])]})

    # ----- AJ -------------------------------------------------------
    ops.remove_finished_view(scene)

    class Count(bpy.types.RenderEngine):
        # Reads the view as a render gets it, and draws nothing.
        bl_idname, bl_label = "PPF_TEST_COUNT", "Count"
        seen = None

        def render(self, depsgraph):
            view = bpy.context.scene.objects.get("Finished View")
            mesh = view.evaluated_get(depsgraph).data
            at = np.empty(3 * len(mesh.vertices))
            mesh.vertices.foreach_get("co", at)
            at = at.reshape(-1, 3)
            type(self).seen = [len(at), at.min(axis=0), at.max(axis=0)]

    pieces = []
    for name, x0 in (("Step A", 20.0), ("Step B", 20.1)):
        at = [(x0 + 0.01 * i, 0.01 * j, 0.0) for i in range(11) for j in range(11)]
        faces = [[a, a + 11, a + 12, a + 1] for i in range(10) for j in range(10) for a in [11 * i + j]]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at, [], [t for f in faces for t in (f[:3], [f[0], f[2], f[3]])])
        obj = bpy.data.objects.new(name, mesh)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = at[loop.vertex_index][:2]
        obj.vertex_groups.new(name="Facing").add([k for k, p in enumerate(at) if p[1] < 0.035], 1.0, "REPLACE")
        scene.collection.objects.link(obj)
        assign(obj)
        pieces.append(obj)
    bpy.context.view_layer.update()
    seams.add_seam(scene, pieces[0], list(range(110, 121)), pieces[1], list(range(11)), name="step")
    inside, edge = bpy.data.materials.new("Step lining"), bpy.data.materials.new("Step edge")
    solver.add_finished_view(["Step A"], smoothness=2, thickness=0.002, seam_lines=True, lining=inside.name, facing="Facing", edge=edge.name)
    view = ops.finished_view(scene, pieces[0])
    view.name = "Finished View"
    bpy.utils.register_class(Count)
    if scene.camera is None:
        scene.camera = bpy.data.objects.new("Step camera", bpy.data.cameras.new("Step camera"))
        scene.collection.objects.link(scene.camera)
    kept_engine, scene.render.engine = scene.render.engine, Count.bl_idname
    scene.render.resolution_x = scene.render.resolution_y = 16

    def drawn_points():
        Count.seen = None
        bpy.ops.render.render()
        return Count.seen

    whole = drawn_points()
    steps, wrong = {}, []
    for mod_ in [m for m in view.modifiers if m.show_render]:
        mod_.show_render = False
        count, low, high = drawn_points()
        mod_.show_render = True
        steps[mod_.name] = count
        # Without the first step there is no cloth, only the loose points of the table.
        if count > 1.05 * whole[0] or (mod_.name != "Sew" and (np.abs(low - whole[1]).max() > 0.004 or np.abs(high - whole[2]).max() > 0.004)):
            wrong.append(mod_.name)
    most, ops._MOST = ops._MOST, 1.0
    solver.add_finished_view(["Step A"])
    capped = drawn_points()[0] if ops.finished_view(scene, pieces[0]).name == "Finished View" else -1
    ops._MOST = most
    scene.render.engine = kept_engine
    bpy.utils.unregister_class(Count)
    mcp_check(result, "AJ_one_step_off", len(steps) >= 11 and not wrong and 0 < capped <= whole[0], {"whole": whole[0], "steps": steps, "wrong": wrong, "capped": capped})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
