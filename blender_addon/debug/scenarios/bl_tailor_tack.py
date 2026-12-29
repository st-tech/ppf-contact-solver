# File: scenarios/bl_tailor_tack.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tack: two pieces of cloth held together at one spot by a disc of stitches.
#
#   A. straight_through: each stitch joins a point to the one straight under
#      it, whatever way the second pattern is turned, mirrored or scaled and
#      whatever way its faces look.
#   B. cut_by_an_edge: the part of the disc beyond an edge is left out, and the
#      hold stays as strong.
#   C. refusals: what is no cloth, a place off the pattern, a spot too close on
#      one piece; nothing is added.
#   D. calls: the tools and the Python calls make, change, list and remove it.
#   E. payload: a tack adds one stitch entry with its rest length, not welded;
#      a scene without one sends the same bytes as before.
#   F. pieces_change: a renamed piece keeps its tack, a removed one loses it, a
#      new mesh keeps the place, and Clear removes them all.
#   H. node: a Tack node makes the tack, makes it again when it is gone, drops
#      it with the node, and the graph of a scene has it.
#   I. rebuilt_exactly: the graph of a scene makes a tack of odd numbers again
#      with the same stitches and weights, to the last bit.
#   G. holds: after a solve the two layers stand the set distance apart there.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_straight_through",
    "B_cut_by_an_edge",
    "C_refusals",
    "D_calls",
    "E_payload",
    "F_pieces_change",
    "H_node",
    "I_rebuilt_exactly",
    "G_holds",
)

_DRIVER_BODY = r"""
import math

import numpy as np
from mathutils import Matrix

WIDE, HIGH = 0.10, 0.12


def fill(mesh, nx, ny, mirror, turn, scale, flip):
    verts = [(WIDE * i / nx, HIGH * j / ny, 0.0) for j in range(ny + 1) for i in range(nx + 1)]
    at = lambda i, j: j * (nx + 1) + i
    faces = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for j in range(ny) for i in range(nx)]
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], [f[::-1] for f in faces] if flip else faces)
    layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    c, s = math.cos(turn), math.sin(turn)
    for loop in mesh.loops:
        x, y, _ = verts[loop.vertex_index]
        x = -x if mirror else x
        layer.uv[loop.index].vector = (scale * (c * x - s * y), scale * (s * x + c * y))


def sheet(name, z, nx=8, ny=10, mirror=False, turn=0.0, scale=1.0, flip=False):
    mesh = bpy.data.meshes.new(name)
    fill(mesh, nx, ny, mirror, turn, scale, flip)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location.z = z
    return obj


def ends(tack):
    # Both ends of every stitch of *tack* in the world.
    ind, w = ops.rows(bpy.context.scene, tack)
    ind, w = np.array(ind).reshape(-1, 2, 3), np.array(w).reshape(-1, 2, 3)
    out = []
    for k, obj in enumerate(ops.pieces(tack)):
        m = np.array(obj.matrix_world)
        co = np.array([v.co for v in obj.data.vertices]) @ m[:3, :3].T + m[:3, 3]
        out.append(np.einsum("nk,nkd->nd", w[:, k], co[ind[:, k]]))
    return out


def refuses(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    ops = mod("mesh_ops.tack_ops")
    solver = dh.api.solver
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "tack.blend")
    dh.configure_state(project_name="tack", frame_count=12)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.param.use_group_bounding_box_diagonal = False
    cloth.param.contact_gap = 0.001
    top = sheet("Top", 0.0)
    cloth.add("Top")
    before = dh.encode_payload()
    MIDDLE = (0.05, 0.06)

    # ----- A --------------------------------------------------------
    cases = {
        "same": {}, "mirrored": {"mirror": True}, "turned": {"turn": 2.1},
        "back to back": {"flip": True}, "mirrored, turned, scaled": {"mirror": True, "turn": -1.3, "scale": 2.5, "flip": True},
    }
    seen = {}
    for name, how in cases.items():
        under = sheet("Under", 0.006, nx=11, ny=7, **how)
        cloth.add("Under")
        tilt = Matrix.Rotation(0.9, 4, "X")
        bpy.context.view_layer.update()
        for obj in (top, under):
            obj.matrix_world = tilt @ obj.matrix_world
        bpy.context.view_layer.update()
        made = solver.tack("Top", MIDDLE, "Under")
        a, b = ends(ops.tacks(scene)[0])
        way = np.array(tilt)[:3, 2]
        seen[name] = [len(a), round(float(np.abs((b - a) - 0.006 * way).max() * 1000), 4),
                      round(float(np.linalg.norm(a - a[0], axis=1).max()), 5), made["gap"]]
        cloth.remove("Under")
        bpy.data.objects.remove(under)
        top.matrix_world = Matrix()
    record("A_straight_through",
           all(n == 19 and off < 0.01 and abs(r - 0.01) < 1e-5 and abs(gap - 0.006) < 1e-5 for n, off, r, gap in seen.values()),
           {"stitches, mm off the straight, radius, gap": seen})

    # ----- B --------------------------------------------------------
    under = sheet("Under", 0.006, nx=11, ny=7, mirror=True)
    cloth.add("Under")
    solver.tack("Top", (0.0, 0.06), "Under", name="At the edge")
    sent = ops.encoded(scene)[0]
    a, b = ends(ops.tacks(scene)[0])
    record("B_cut_by_an_edge",
           9 <= len(sent["ind"]) < 19 and abs(sent["stitch_stiffness"] * len(sent["ind"]) - 4.0) < 1e-5
           and float(a[:, 0].min()) > -1e-6 and float(np.abs(a[:, :2] - b[:, :2]).max()) < 1e-5,
           {"stitches": len(sent["ind"]), "strength": sent["stitch_stiffness"]})
    solver.remove_tack("At the edge")

    # ----- C --------------------------------------------------------
    sheet("Loose", 0.5)
    said = {
        "not cloth": refuses(lambda: solver.tack("Top", MIDDLE, "Loose")),
        "off the pattern": refuses(lambda: solver.tack("Top", (3.0, 3.0), "Under")),
        "too close": refuses(lambda: solver.tack("Top", MIDDLE, "Top", (0.055, 0.06))),
        "one place": refuses(lambda: solver.tack("Top", MIDDLE, "Top")),
        "no vertex": refuses(lambda: solver.tack("Top", 10 ** 6, "Under")),
        "no tack": refuses(lambda: solver.remove_tack("Nothing")),
    }
    record("C_refusals", all(said.values()) and not len(ops.tacks(scene)), said)

    # ----- D --------------------------------------------------------
    first = must("tack", object_a="Top", object_b="Under", at_a=list(MIDDLE), radius=0.012)
    again = solver.tack("Top", 0, "Under", name=first["name"], distance=0.003)
    held = solver.get_tacks()
    listed = must("list_tacks")
    far = must("tack", object_a="Top", object_b="Under", at_a=[0.02, 0.02], at_b=[-0.08, 0.10], name="Far")
    must("remove_tack", name="Far")
    record("D_calls",
           len(held) == 1 and held[0]["distance"] == 0.003 and held[0]["at_a"] == [0.0, 0.0] and again["name"] == first["name"]
           and listed["count"] == 1 and listed["tacks"][0]["problem"] == "" and "change the cut" in far["message"]
           and "change the cut" not in first["message"] and len(ops.tacks(scene)) == 1,
           {"first": first, "held": held, "far": far["message"]})
    solver.remove_tack(first["name"])

    # ----- E --------------------------------------------------------
    params = mod("core.encoder.params")
    none = params._encode_cross_stitch(bpy.context)
    solver.tack("Top", MIDDLE, "Under")
    one = params._encode_cross_stitch(bpy.context)
    solver.remove_tack("Tack 1")
    cloth.remove("Under")
    alone = dh.encode_payload()
    cloth.add("Under")
    record("E_payload",
           none == [] and len(one) == 1 and set(one[0]) == {"source_uuid", "target_uuid", "ind", "w", "stitch_stiffness", "rest_length"}
           and np.allclose(one[0]["rest_length"], 0.004) and alone == before,
           {"keys": sorted(one[0]), "same": alone == before})

    # ----- F --------------------------------------------------------
    solver.tack("Top", MIDDLE, "Under")
    under.name = "Lining"
    renamed = [solver.get_tacks()[0]["object_b"], ops.first_problem(scene)]
    fill(under.data, 5, 13, True, 0.0, 1.0, False)
    a, b = ends(ops.tacks(scene)[0])
    remeshed = float(np.abs(a[:, :2] - b[:, :2]).max())
    cloth.remove("Lining")
    gone = len(ops.tacks(scene))
    cloth.add("Lining")
    solver.tack("Top", MIDDLE, "Lining")
    record("F_pieces_change", renamed == ["Lining", ""] and remeshed < 1e-5 and gone == 0,
           {"renamed": renamed, "remeshed": remeshed, "gone": gone})

    # ----- G --------------------------------------------------------
    # The lining lies 6 mm off; the tack draws it to 4 mm and keeps it there.
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="tack")
    solver.param.gravity = (0.0, 0.0, 0.0)
    solver.tack("Top", MIDDLE, "Lining", name="Tack 1", strength=20.0)
    solver.param.frame_count = 60
    dh.build_and_wait(*dh.encode_payload(), message="tack:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=59, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    apart = []
    ind, w = (np.array(x).reshape(-1, 2, 3) for x in ops.rows(scene, ops.tacks(scene)[0]))
    for frame in range(30, 61, 5):
        scene.frame_set(frame)
        graph_ = bpy.context.evaluated_depsgraph_get()
        out = []
        for k, obj in enumerate((top, under)):
            shown = obj.evaluated_get(graph_)
            co = np.array([shown.matrix_world @ v.co for v in shown.data.vertices])
            out.append(np.einsum("nk,nkd->nd", w[:, k], co[ind[:, k]]))
        apart.append(round(float(np.linalg.norm(out[1] - out[0], axis=1).mean() * 1000), 3))
    record("G_holds", abs(np.mean(apart) - 4.0) < 0.5, {"mm apart": apart})

    # ----- H --------------------------------------------------------
    for g in list(groups().values()):
        must("delete_group", group_uuid=g["uuid"])
    nodes = [node("both", "objects", names=["Top", "Lining"]), node("t", "objects", names=["Top"]), node("l", "objects", names=["Lining"]),
             node("mat", "material", {"object_type": "SHELL"}), node("cloth", "group", name="ByGraph"),
             node("k", "tack", name="Button", at_a=list(MIDDLE), distance=0.005)]
    links = [("both.objects", "cloth.objects"), ("mat.material", "cloth.material"),
             ("cloth.group", "Setup.groups"), ("t.objects", "k.a"), ("l.objects", "k.b"), ("k.scene", "Setup.scene")]
    graph("G", nodes, links)
    must("apply_node_graph", name="G")
    steps = [[t["name"], t["distance"]] for t in solver.get_tacks()]
    solver.remove_tack("Button")
    must("apply_node_graph", name="G")
    steps.append(len(solver.get_tacks()))
    must("node_graph_from_scene", name="Read")
    kinds = [n["type"] for n in must("get_node_graph", name="Read")["graph"]["nodes"]]
    must("set_node_graph", name="G", graph={"nodes": [node("Setup", "output")] + nodes, "links": [list(k) for k in links[:-1]]})
    must("apply_node_graph", name="G")
    steps.append(len(solver.get_tacks()))

    # ----- I --------------------------------------------------------
    solver.tack("Top", (0.0123456789, 0.0234567891), "Lining", name="Odd", radius=0.0111111111,
                distance=0.0033333333, strength=3.3333333)

    def stored():
        tack = ops.tacks(scene)[0]
        ind, w = ops.rows(scene, tack)[:2]
        return [list(tack.point_a), list(tack.point_b), tack.radius, tack.distance, tack.strength,
                np.asarray(ind).tolist(), np.asarray(w).tolist()]

    by_hand = stored()
    must("node_graph_from_scene", name="Again")
    solver.remove_tack("Odd")
    must("apply_node_graph", name="Again")
    by_graph = stored()
    record("I_rebuilt_exactly", by_hand == by_graph, {"by hand": by_hand[:5], "by graph": by_graph[:5]})

    solver.tack("Top", MIDDLE, "Lining")
    solver.clear()
    cleared = len(ops.tacks(scene))
    record("H_node", steps == [["Button", 0.005], 1, 0] and "tack" in kinds and cleared == 0,
           {"steps": steps, "kinds": kinds, "cleared": cleared})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
