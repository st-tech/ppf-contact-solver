# File: scenarios/bl_stitch_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Stitch Lines through the MCP tools: a line given as points, a curve or edges
# becomes edges of the mesh, carrying its own thread values.
#
# Subtests:
#   G. ``quad_grid_and_loops``: closed loops and lines along the grid cut a
#      mesh of quads.
#   A. ``points_line_is_followed``: mesh edges run along the drawn path, the
#      surface and its UV map are unchanged, no thin triangle is left,
#      the line turns only where it was drawn to, and the
#      old vertices keep their numbers, sliding a part of an edge at most.
#   P. ``drawn_corners_stay``: a vertex stands on each corner of a pocket
#      outline, wherever it lies on the mesh.
#   B. ``curve_and_edges``: a curve and existing edges make lines too.
#   C. ``values_change_and_remove``: a preset and single values are stored, and
#      removing a line leaves plain cloth.
#   D. ``refusals_write_nothing``: a point off the surface and a sewn object are
#      refused with the mesh as it was.
#   H. ``running_again_replaces``: the same named line added again, on the
#      cloth now sewn, keeps the mesh and takes the new values.
#   I. ``setup_node``: Stitch Line nodes draw their lines once, take new values
#      on a piece sewn and moved since, and write nothing when refused.
#   O. ``fold_and_line_settle``: a graph with a line across a fold has nothing
#      left to do when applied again.
#   J. ``removed_node_clears``: without the nodes the lines are plain cloth.
#   K. ``cut_keeps_pin_and_fold``: a cut beside a pin pins no further vertex,
#      and a fold line it crosses keeps its length.
#   N. ``seam_takes_the_line_along``: a seam run given by its old numbers ties
#      the vertex that a line drawn to the outline has added to it.
#   L. ``pieces_keep_their_thread``: joined objects, two lines given one name
#      and a shared mesh never hand one line's values to another.
#   M. ``posed_cloth_and_edit_mode``: a line drawn on a cloth posed by a shape
#      key shows where it was drawn, and edges are written in Object Mode only,
#      where undo covers the line's row too.
#   E. ``node_graph``: an Action node adds a line.
#   F. ``scene_carries_lines``: the encoded object holds the five arrays, over
#      edges of its mesh.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import math
import traceback

from mathutils import Vector

result.setdefault("errors", [])


POCKETS = 24


def grid(name, x0, n=11):
    step = 1.0 / (n - 1)
    verts = [(x0 + i * step, j * step, 0.0) for j in range(n) for i in range(n)]
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)]
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, row in zip(mesh.loops, uv.data):
        co = mesh.vertices[loop.vertex_index].co
        row.uv = (co.x - x0, co.y)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def area(mesh):
    return sum(p.area for p in mesh.polygons)


def uv_off(obj, x0):
    worst = 0.0
    for loop, row in zip(obj.data.loops, obj.data.uv_layers[0].data):
        co = obj.data.vertices[loop.vertex_index].co
        worst = max(worst, abs(row.uv[0] - (co.x - x0)), abs(row.uv[1] - co.y))
    return worst


def off_path(point, path):
    best = 1e9
    for p, q in zip(path, path[1:]):
        p, q = Vector(p), Vector(q)
        t = max(0.0, min(1.0, (point - p).dot(q - p) / (q - p).length_squared))
        best = min(best, (p.lerp(q, t) - point).length)
    return best


try:
    from mathutils import Vector

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    a = grid("A", 0.0)
    b = grid("B", 2.0)
    bpy.context.view_layer.update()
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    rid = [300]

    def call(name, args=None):
        rid[0] += 1
        return mcp_tool(pkg, url, name, args or {}, request_id=rid[0])[0]

    # ----- A --------------------------------------------------------
    before = [tuple(v.co) for v in a.data.vertices]
    before_area = area(a.data)
    path = [(0.13, 0.22, 0.0), (0.57, 0.81, 0.0), (0.92, 0.33, 0.0)]
    got = call("add_stitch_line", {"object_name": "A", "points": path, "name": "Seam"})
    lines = call("list_stitch_lines", {"object_name": "A"}).get("lines", [])
    edges = lines[0]["edges"] if lines else []
    co = [v.co for v in a.data.vertices]
    degree = {}
    for i, j in edges:
        degree[i] = degree.get(i, 0) + 1
        degree[j] = degree.get(j, 0) + 1
    ends = [co[v] for v, d in degree.items() if d == 1]
    slid = [(co[i] - Vector(at)).length for i, at in enumerate(before)]
    rim = [i for i, at in enumerate(before) if min(at[0], at[1]) < 1e-6 or max(at[0], at[1]) > 1 - 1e-6]
    thinnest = min(math.degrees(min((co[p[k - 1]] - co[p[k]]).angle(co[p[k - 2]] - co[p[k]]) for k in range(3)))
                   for p in (tuple(q.vertices) for q in a.data.polygons))
    beside = {v: [a if b == v else b for a, b in edges if v in (a, b)] for v in degree}
    turns = sorted(math.degrees((co[v] - co[n[0]]).angle(co[n[1]] - co[v])) for v, n in beside.items() if len(n) == 2)
    # A drawn point, or a crossing, is taken onto a vertex at most about a
    # fifth of an edge away, and the two add up.
    near = 0.05
    mcp_check(result, "A_points_line_is_followed",
              got.get("status") == "success" and len(edges) >= 8
              and len(ends) == 2 and max(degree.values()) == 2
              and all(off_path(co[v], path) < near for v in degree)
              and abs(area(a.data) - before_area) < 1e-5 and uv_off(a, 0.0) < 1e-4
              and max(slid) < 0.05 and not any(slid[i] for i in rim)
              and thinnest > 8.0 and turns[-1] > 60.0 and turns[-2] < 12.0
              and all(len(p.vertices) == 3 and p.area > 1e-6 for p in a.data.polygons),
              {"got": got, "edges": len(edges), "ends": [tuple(e) for e in ends],
               "slid": max(slid), "thinnest": thinnest, "turns": turns[-4:],
               "off": max((off_path(co[v], path) for v in degree), default=None),
               "area": area(a.data), "uv": uv_off(a, 0.0),
               "min_area": min(p.area for p in a.data.polygons),
               "moved": [tuple(v) for v in co[:len(before)]] != before})

    # ----- P --------------------------------------------------------
    missed = []
    for k in range(POCKETS):
        cloth = grid("Pocket%d" % k, 0.0)
        spin, dx, dy = 0.17 * k, 0.013 * (k % 7), 0.017 * (k % 5)
        corners = [(0.46 + dx + x * math.cos(spin) - y * math.sin(spin),
                    0.46 + dy + x * math.sin(spin) + y * math.cos(spin), 0.0)
                   for x, y in ((-0.25, -0.25), (0.25, -0.25), (0.25, 0.15), (0.0, 0.28), (-0.25, 0.15))]
        drawn = call("add_stitch_line", {"object_name": cloth.name, "points": corners, "closed": True})
        rows = call("list_stitch_lines", {"object_name": cloth.name}).get("lines", [])
        on = {v for edge in (rows[0]["edges"] if rows else []) for v in edge}
        missed.append(max((min(((cloth.data.vertices[v].co - Vector(c)).length for v in on), default=1.0)
                           for c in corners)) if drawn.get("status") == "success" else 1.0)
        bpy.data.objects.remove(cloth)
    mcp_check(result, "P_drawn_corners_stay", max(missed) < 0.006, {"missed": missed})

    # ----- B --------------------------------------------------------
    curve = bpy.data.curves.new("Path", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (2.1, 0.5, 0.0, 1.0)
    spline.points[1].co = (2.9, 0.62, 0.0, 1.0)
    path_obj = bpy.data.objects.new("Path", curve)
    bpy.context.collection.objects.link(path_obj)
    bpy.context.view_layer.update()
    drawn = call("add_stitch_line", {"object_name": "B", "curve_name": "Path", "preset": "GATHER"})
    count = len(b.data.vertices)
    kept = call("add_stitch_line", {"object_name": "B", "edges": "0,1,2; 11,12", "name": "Edge"})
    lines = call("list_stitch_lines", {"object_name": "B"}).get("lines", [])
    mcp_check(result, "B_curve_and_edges",
              drawn.get("status") == "success" and kept.get("status") == "success"
              and len(b.data.vertices) == count and len(lines) == 2
              and 0.75 < lines[0]["length"] < 0.95 and abs(lines[0]["shorten"] - 0.2) < 1e-6
              and len(lines[1]["edges"]) == 3,
              {"drawn": drawn, "kept": kept, "lines": lines})

    # ----- C --------------------------------------------------------
    call("set_stitch_line", {"object_name": "B", "line": "Edge", "preset": "ELASTIC"})
    changed = call("set_stitch_line", {"object_name": "B", "line": "Edge", "bend": 3.0, "new_name": "Hem"})
    call("set_stitch_line", {"object_name": "B", "line": "Hem", "color": [0.0, 0.5, 1.0]})
    bad = call("set_stitch_line", {"object_name": "B", "line": "Hem", "color": [0.0, 0.5, 2.0]})
    painted = [round(c, 3) for item in b.ppf_stitch_lines if item.name == "Hem" for c in item.color]
    listed = [row.get("color") for row in call("list_stitch_lines", {"object_name": "B"}).get("lines", [])
              if row["name"] == "Hem"]
    gone = call("remove_stitch_line", {"object_name": "B", "line": "Hem"})
    lines = call("list_stitch_lines", {"object_name": "B"}).get("lines", [])
    held = b.data.attributes["ppf_stitch_line"]
    ids = {d.value for d in held.data}
    mcp_check(result, "C_values_change_and_remove",
              abs(changed.get("shorten", 0) - 0.3) < 1e-6 and changed.get("bend") == 3.0
              and painted == [0.0, 0.5, 1.0] and listed == [[0.0, 0.5, 1.0]] and bad.get("status") == "error"
              and gone.get("edge_count") == 3 and len(lines) == 1 and len(ids - {0}) == 1,
              {"changed": changed, "painted": painted, "listed": listed, "bad": bad, "gone": gone, "lines": lines, "ids": sorted(ids)})

    # ----- D --------------------------------------------------------
    size = len(a.data.vertices), len(a.data.polygons), len(a.ppf_stitch_lines)
    off = call("add_stitch_line", {"object_name": "A", "points": "0.2,0.2,0; 0.5,0.5,3"})
    group = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["A", "B"]})
    call("add_merge_pair", {"object_a": "A", "object_b": "B"})
    sewn = call("add_stitch_line", {"object_name": "A", "points": "0.1,0.7,0; 0.4,0.9,0"})
    mcp_check(result, "D_refusals_write_nothing",
              off.get("status") == "error" and "surface" in off.get("message", "")
              and sewn.get("status") == "error" and "sewn" in sewn.get("message", "")
              and size == (len(a.data.vertices), len(a.data.polygons), len(a.ppf_stitch_lines)),
              {"off": off, "sewn": sewn})
    again = call("add_stitch_line", {"object_name": "A", "points": path, "name": "Seam", "shorten": 0.05})
    kept_rows = [(item.name, round(item.shorten, 4)) for item in a.ppf_stitch_lines]
    mcp_check(result, "H_running_again_replaces",
              again.get("status") == "success" and kept_rows == [("Seam", 0.05)]
              and size == (len(a.data.vertices), len(a.data.polygons), len(a.ppf_stitch_lines)),
              {"again": again, "rows": kept_rows, "size": size,
               "now": (len(a.data.vertices), len(a.data.polygons))})
    call("remove_merge_pair", {"object_a": "A", "object_b": "B"})

    # ----- E --------------------------------------------------------
    made = call("create_node_graph", {"name": "Lines", "graph": {
        "nodes": [
            {"id": "Line", "type": "action", "props": {"tool": "add_stitch_line"},
             "values": {"object_name": "A", "points": "0.1,0.1,0; 0.9,0.1,0", "name": "Hemline"}},
            {"id": "Setup", "type": "output"}],
        "links": [["Line.then", "Setup.actions"]]}})
    ran = call("run_node_actions", {"name": "Lines"})
    tasks = __import__(pkg + ".mcp.task_system", fromlist=["x"])
    actions = __import__(pkg + ".nodes.actions", fromlist=["x"])
    for _ in range(40):
        if not actions.running():
            break
        actions._run.tick()
        tasks.process_mcp_tasks()

    def lines_of_a():
        return [item.name for item in a.ppf_stitch_lines]

    mcp_check(result, "E_node_graph",
              made.get("status") == "success" and ran.get("status") == "success"
              and "Hemline" in lines_of_a(),
              {"made": made, "ran": ran, "status": actions.status(), "lines": lines_of_a()})

    # ----- F --------------------------------------------------------
    ops = __import__(pkg + ".mesh_ops.stitch_line_ops", fromlist=["x"])
    carried = ops.payload(a)
    mesh_edges = {tuple(sorted(e.vertices)) for e in a.data.edges}
    encoder = __import__(pkg + ".core.encoder.mesh", fromlist=["x"])
    blob = encoder.encode_obj(bpy.context)
    keys = ("line_edge", "line_id", "line_stretch", "line_bend", "line_shorten")
    mcp_check(result, "F_scene_carries_lines",
              sorted(carried) == sorted(keys)
              and all(len(carried[k]) == len(carried["line_edge"]) > 0 for k in keys)
              and all(tuple(sorted(e)) in mesh_edges for e in carried["line_edge"].tolist())
              and all(k.encode() in blob for k in keys),
              {"keys": sorted(carried), "edges": len(carried.get("line_edge", []))})

    # ----- G --------------------------------------------------------
    failures = []
    shapes = {
        "pocket": [(-0.55, -0.55, 0), (0.55, -0.6, 0), (0.6, 0.15, 0), (-0.5, 0.1, 0)],
        "neck": [(-0.8, 0.5, 0), (-0.2, 0.62, 0), (0.4, 0.5, 0), (0.85, 0.62, 0)],
        "along": [(-0.875, 0.0, 0), (0.875, 0.0, 0), (0.875, 0.75, 0), (-0.875, 0.75, 0)],
        "diagonal": [(-0.9, -0.9, 0), (0.9, 0.9, 0), (0.9, -0.9, 0), (-0.9, 0.9, 0)],
    }
    for k, (label, points) in enumerate(shapes.items()):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2,
                                        location=(0.0, 0.0, 2.0 + k))
        sheet = bpy.context.object
        bpy.context.view_layer.update()
        placed = [(x, y, 2.0 + k) for x, y, _z in points]
        # Closing the zigzag would run back along itself, so it stays open.
        closed = label != "neck"
        got = call("add_stitch_line", {"object_name": sheet.name, "points": placed, "closed": closed})
        row = (call("list_stitch_lines", {"object_name": sheet.name}).get("lines") or [{}])[0]
        degree = {}
        for i, j in row.get("edges", []):
            degree[i] = degree.get(i, 0) + 1
            degree[j] = degree.get(j, 0) + 1
        ends = sum(1 for d in degree.values() if d == 1)
        if (got.get("status") != "success" or not degree or ends != (0 if closed else 2)
                or abs(area(sheet.data) - 4.0) > 1e-4):
            failures.append((label, got.get("message"), area(sheet.data),
                             [(v, d, tuple(sheet.data.vertices[v].co)) for v, d in degree.items() if d != 2]))
    mcp_check(result, "G_quad_grid_and_loops", not failures, failures)

    # ----- I --------------------------------------------------------
    for k, name in enumerate(("N", "M")):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1, location=(3.0 * k, 0.0, 9.0))
        bpy.context.object.name = name
    n, m = bpy.data.objects["N"], bpy.data.objects["M"]
    path_obj.location = (-2.5, -0.2, 9.0)
    bpy.context.view_layer.update()
    call("create_node_graph", {"name": "Thread", "graph": {
        "nodes": [
            {"id": "Pieces", "type": "objects", "values": {"names": ["N"]}},
            {"id": "First", "type": "stitch_line", "values": {"points": "-0.4,-0.3,9; 0.4,-0.26,9"}},
            {"id": "Second", "type": "stitch_line", "values": {"curve_name": "Path", "preset": "ELASTIC"}},
            {"id": "Cloth N", "type": "group", "props": {"object_type": "SHELL"}},
            {"id": "Setup", "type": "output"}],
        "links": [["Pieces.objects", "Cloth N.objects"], ["First.setting", "Cloth N.settings"],
                  ["Second.setting", "Cloth N.settings"], ["Cloth N.group", "Setup.groups"]]}})

    def thread(name="Thread"):
        return call("apply_node_graph", {"name": name, "allow_cache_loss": True})

    def state():
        return (len(n.data.vertices), len(n.data.edges),
                sorted((i.name, round(i.shorten, 4)) for i in n.ppf_stitch_lines))
    ran = thread()
    made = state()
    call("add_merge_pair", {"object_a": "N", "object_b": "M"})
    n.location.x -= 0.5
    bpy.context.view_layer.update()
    idle = call("check_node_graph", {"name": "Thread"})
    # New values on the cloth now sewn and moved, then a line it cannot take.
    call("edit_node_graph", {"name": "Thread", "edits": [
        {"op": "set", "id": "First", "values": {"shorten": 0.07}}]})
    changed_run = thread()
    changed = state()
    call("edit_node_graph", {"name": "Thread", "edits": [
        {"op": "set", "id": "First", "values": {"points": "-0.4,0.3,9; 0.1,0.36,9"}}]})
    refused_run = thread()
    refused = state()
    call("remove_merge_pair", {"object_a": "N", "object_b": "M"})
    # A line across a fold of the same graph: a second Apply has nothing to do.
    call("edit_node_graph", {"name": "Thread", "edits": [
        {"op": "set", "id": "First", "values": {"points": "-0.4,-0.3,9; 0.4,-0.26,9"}},
        {"op": "add", "node": {"id": "Crease", "type": "fold_lines",
                               "values": {"runs": [[9 * i + 4 for i in range(9)]], "angle": 90.0}}},
        {"op": "link", "from": "Crease.setting", "to": "Cloth N.settings"}]})
    n.location.x += 0.5
    bpy.context.view_layer.update()
    crossed = thread()
    settled = call("check_node_graph", {"name": "Thread"})
    mcp_check(result, "O_fold_and_line_settle",
              crossed.get("status") == "success" and not settled.get("changes") and not settled.get("errors"),
              {"crossed": str(crossed)[:600], "settled": str(settled)[:600]})
    back = call("node_graph_from_scene", {"name": "Back"})
    kinds = [x["type"] for x in call("get_node_graph", {"name": "Back"})["graph"]["nodes"]]
    mcp_check(result, "I_setup_node",
              ran.get("status") == "success" and [i[0] for i in made[2]] == ["First", "Second"]
              and not idle.get("changes") and not idle.get("errors")
              and changed_run.get("status") == "success"
              and changed[:2] == made[:2] and dict(changed[2])["First"] == 0.07
              and refused_run.get("status") == "error" and "sewn" in str(refused_run) and refused == changed
              and kinds.count("stitch_line") >= 2,
              {"ran": str(ran)[:500], "made": made, "idle": str(idle)[:500], "changed": changed,
               "changed_run": str(changed_run)[:500], "refused_run": str(refused_run)[:500], "refused": refused,
               "kinds": kinds, "back": str(back)[:300]})
    call("edit_node_graph", {"name": "Thread", "edits": [
        {"op": "remove", "id": "First"}, {"op": "remove", "id": "Second"}]})
    cleared_run = thread()
    mcp_check(result, "J_removed_node_clears", cleared_run.get("status") == "success" and state()[2] == [],
              {"run": str(cleared_run)[:500], "state": state()})

    # ----- K --------------------------------------------------------
    from importlib import import_module
    folds = import_module(pkg + ".mesh_ops.fold_ops")
    k = grid("K", 0.0)
    top = k.vertex_groups.new(name="Top")
    top.add([v.index for v in k.data.vertices if v.co.y > 0.999], 1.0, "REPLACE")
    bpy.context.view_layer.update()
    made = call("create_group", {"name": "Pinned", "type": "SHELL"})
    group = made.get("group_uuid", "")
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["K"]})
    pinned = call("add_pin_vertex_group", {"group_uuid": group, "vertex_group_identifier": "[K][Top]"})
    folds.set_fold_lines(bpy.context.scene, k, [[12 * i for i in range(11)]], 150.0)

    def fold_length():
        found = folds.read_folds(k)[0]
        return sum((k.data.vertices[i].co - k.data.vertices[j].co).length for i, j in found)
    before = fold_length()
    cuts = [ops.add_line(bpy.context.scene, k, points=points)[1] for points in (
        [(0.05, 0.94, 0.0), (0.95, 0.97, 0.0)], [(0.33, 0.5, 0.0), (0.37, 0.999, 0.0)],
        [(0.11, 0.62, 0.0), (0.83, 0.17, 0.0)], [(0.21, 0.13, 0.0), (0.77, 0.86, 0.0)])]
    # The run by its old numbers, though a line has cut its edges since.
    again = folds.set_fold_lines(bpy.context.scene, k, [[12 * i for i in range(11)]], 150.0)
    low = min(v.co.y for v in k.data.vertices if any(g.group == top.index for g in v.groups))
    mcp_check(result, "K_cut_keeps_pin_and_fold",
              pinned.get("status") == "success" and all(cuts) and low > 0.999
              and before > 1.4 and abs(fold_length() - before) < 1e-5 and again > 10
              and abs(fold_length() - before) < 1e-5,
              {"pinned": pinned, "lowest_pinned": low, "fold": [before, fold_length()], "cuts": cuts})

    # ----- N --------------------------------------------------------
    seams = import_module(pkg + ".mesh_ops.seam_ops")
    left, right = grid("Left", 0.0), grid("Right", 1.2)
    bpy.context.view_layer.update()
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Left", "Right"]})
    ops.add_line(bpy.context.scene, left, points=[(0.4, 0.44, 0.0), (1.0, 0.55, 0.0)])
    pair, at = seams.add_seam(bpy.context.scene, left, [11 * i + 10 for i in range(11)],
                              right, [11 * i for i in range(11)], notches=[(8, 8)])
    sewn = seams.read_seams(pair)[at]
    on_rim = {v.index for v in left.data.vertices if v.co.x > 1 - 1e-6}
    mcp_check(result, "N_seam_takes_the_line_along",
              len(on_rim) == 12 and set(sewn["a"]) == on_rim and len(sewn["b"]) == 11
              and sewn["notches"] == [[9, 8]],
              {"rim": sorted(on_rim), "seam": sewn})

    # ----- L --------------------------------------------------------
    def only(*objects):
        for other in bpy.context.selected_objects:
            other.select_set(False)
        for other in objects:
            other.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
    one, two, twin = grid("One", 0.0), grid("Two", 2.0), None
    bpy.context.view_layer.update()
    ops.add_line(bpy.context.scene, one, points=[(0.1, 0.2, 0.0), (0.9, 0.2, 0.0)])
    ops.add_line(bpy.context.scene, one, points=[(0.1, 0.7, 0.0), (0.9, 0.7, 0.0)])
    ops.add_line(bpy.context.scene, two, points=[(2.1, 0.3, 0.0), (2.9, 0.3, 0.0)], preset="BONING")
    one.ppf_stitch_lines[1].name = one.ppf_stitch_lines[0].name
    names = [item.name for item in one.ppf_stitch_lines]
    twin = one.copy()
    bpy.context.collection.objects.link(twin)
    shared = call("remove_stitch_line", {"object_name": twin.name, "line": names[0]})
    bpy.data.objects.remove(twin)
    only(one, two)
    bpy.ops.object.join()
    try:
        joined = str(sorted(ops.payload(one)))
    except ValueError as exc:
        joined = str(exc)
    mcp_check(result, "L_pieces_keep_their_thread",
              len(set(names)) == 2 and shared.get("status") == "error" and "shares" in str(shared)
              and "settings are gone" in joined,
              {"names": names, "shared": shared, "joined": joined})

    # ----- M --------------------------------------------------------
    posed = grid("Posed", 0.0)
    posed.shape_key_add(name="Basis")
    moved = posed.shape_key_add(name="Moved")
    for row in moved.data:
        row.co.x += 0.35
    moved.value = 1.0
    bpy.context.view_layer.update()
    ops.add_line(bpy.context.scene, posed, points=[(0.55, 0.52, 0.0), (1.15, 0.52, 0.0)])
    bpy.context.view_layer.update()
    shown = posed.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices
    xs = [shown[int(v)].co.x for v in ops.edge_ids(posed)[0].ravel()]
    only(posed)
    bpy.ops.object.mode_set(mode="EDIT")
    in_edit = call("add_stitch_line", {"object_name": "Posed", "edges": [[0, 1, 2]]})
    bpy.ops.object.stitch_line_remove(index=0)
    mcp_check(result, "M_posed_cloth_and_edit_mode",
              abs(min(xs) - 0.55) < 0.03 and abs(max(xs) - 1.15) < 0.03
              and in_edit.get("status") == "error" and "Edit Mode" in str(in_edit)
              and posed.mode == "OBJECT" and not len(posed.ppf_stitch_lines) and not len(ops.edge_ids(posed)[0]),
              {"shown": [min(xs), max(xs)], "in_edit": in_edit, "mode": posed.mode})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
