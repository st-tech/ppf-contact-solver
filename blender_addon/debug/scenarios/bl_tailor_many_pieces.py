# File: scenarios/bl_tailor_many_pieces.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tailoring tools on a garment of many pieces.
#
# With 400 pieces and 760 seams the Finished View took over a minute to make,
# the Tailor panel stopped for 1.7 s every two seconds, and Tailor mode for half a
# second at each tick of its timer: each seam walked every member of every group,
# and Blender looks through a whole node tree for each node put into it. This makes
# a garment of 4 pieces and one of 16 and counts, instead of timing. No solver runs.
#
# Subtests:
#   A. groups_walked_alike: the panel, Tailor mode, Find Seams, the hold check, the
#      Finished View and the stitches of Transfer walk the groups as often for 16
#      pieces as for 4.
#   B. one_node_a_piece: a piece more adds one node to the tree that sews the view,
#      pieces of another map or material get a group of their own, and none is left
#      when the view is removed.
#   C. figures_kept: the panel reads the figures of the seams again after two seconds
#      only when something they are made of changed, and then they are the new ones.
#   D. pointer_over_all_seams: a move of the pointer projects the seams and the edges
#      at once, and finds what each of them asked alone gives.
#   E. check_reads_once: the start check reads the welds once and each group's
#      allowances once, and can be left between its parts.
#   F. lookup_as_asked_alone: the group of an object is the same inside the lookup
#      and outside it, for an object in two groups too.

from __future__ import annotations

from . import _driver_lib as dl
from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

# Reads geometry; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import sys
from contextlib import contextmanager

snap = mod("mesh_ops.snap_ops")
hold = mod("mesh_ops.hold_ops")
check = mod("core.start_check")
allow = mod("models.intersection_allowances")
panel = mod("ui.dynamics.tailor_panel")
mode = mod("ui.dynamics.tailor_mode")
params = mod("core.encoder.params")
drain = mod("core.stepped").drain


class Layout:
    def __getattr__(self, name):
        return lambda *args, **kwargs: Layout()

    def __setattr__(self, name, value):
        pass

    def panel(self, *args, **kwargs):
        return Layout(), Layout()


class Self:
    layout = Layout()


draw = lambda: panel.TAILOR_PT_Tailor.draw(Self(), bpy.context)


@contextmanager
def counted(*names):
    # {name: calls} of functions, each replaced in every module that holds it.
    calls, back = {}, []
    for home, name in names:
        real = getattr(home, name)
        calls[name] = 0

        def stand_in(*args, real=real, name=name, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)

        for module in [m for key, m in list(sys.modules.items()) if key.startswith(pkg) and m is not None]:
            if vars(module).get(name) is real:
                back.append((module, name, real))
                setattr(module, name, stand_in)
    try:
        yield calls
    finally:
        for module, name, real in back:
            setattr(module, name, real)


def garment(side):
    # side x side sheets, each sewn to the next one and the one above.
    state.merge_pairs.clear()
    group.assigned_objects.clear()
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj)
    made = {}
    for j in range(side):
        for i in range(side):
            obj, column = _sheet(f"P{j}{i}", 1.05 * i, 1.05 * i + 1.0, 3, 3)
            obj.location.y = 1.05 * j
            assign(obj)
            made[i, j] = obj
    bpy.context.view_layer.update()
    top, bottom = list(range(12, 16)), list(range(4))
    for (i, j), obj in made.items():
        for near, mine, its in (((i + 1, j), column(3), column(0)), ((i, j + 1), top, bottom)):
            if near in made:
                seams.add_seam(scene, obj, mine, made[near], its, name=f"s{i}{j}{len(state.merge_pairs)}")
    return made


try:
    walk = (groups, "iterate_active_object_groups")
    walks, nodes = {}, {}
    for side in (2, 4):
        made = garment(side)
        session = mode.TailorSession(scene)
        for what, call in (
            ("panel", lambda: (panel._info_cache.clear(), draw())),
            ("tick", session.sync),
            ("find", lambda: seams.suggest_seams(scene)),
            ("hold", lambda: drain(hold.sliding_steps(scene))),
            ("transfer", lambda: params._encode_cross_stitch(bpy.context)),
            ("view", lambda: ops.add_finished_view(scene)),
        ):
            with counted(walk) as calls:
                call()
            walks.setdefault(what, []).append(calls[walk[1]])
        tree = ops.finished_view(scene).modifiers["Sew"].node_group
        nodes[side] = len(tree.nodes), len({n.node_tree for n in tree.nodes if n.bl_idname == "GeometryNodeGroup"})
        if side == 2:
            ops.remove_finished_view(scene)
    # The Finished View walks once for each kind of piece it makes, and no more.
    mcp_check(result, "A_groups_walked_alike",
              all(few > 0 and many <= few + 2 for few, many in walks.values()), walks)

    # ----- B ---------------------------------------------------------
    red = bpy.data.materials.new("Red")
    made[0, 0].data.materials.append(None)
    made[0, 0].material_slots[0].link = "OBJECT"
    made[0, 0].material_slots[0].material = red
    ops.add_finished_view(scene)
    tree = ops.finished_view(scene).modifiers["Sew"].node_group
    kinds = len({n.node_tree for n in tree.nodes if n.bl_idname == "GeometryNodeGroup"})
    ops.remove_finished_view(scene)
    left = leftovers()[1]
    mcp_check(result, "B_one_node_a_piece",
              nodes[4][0] - nodes[2][0] <= 12 + 2 and nodes[2][1] == nodes[4][1] and kinds == nodes[4][1] + 1 and not left,
              {"nodes": nodes, "kinds": kinds, "left": left})

    # ----- C ---------------------------------------------------------
    def later():
        # A redraw after the figures are two seconds old.
        for key, held in list(panel._info_cache.items()):
            panel._info_cache[key] = (-1e9, *held[1:])
        with counted((seams, "seam_stats")) as calls:
            draw()
        shown = [held[2]["stats"] for _key, held in sorted(panel._info_cache.items())]
        fresh = [[seams.seam_stats(scene, pair, k) for k in range(len(seams.read_seams(pair)))]
                 for pair in state.merge_pairs]
        return calls["seam_stats"], shown == fresh

    row = group.assigned_objects[0]
    one = made[0, 0]
    later()
    seen = {"same": later()}

    def change(what, fn):
        fn()
        bpy.context.view_layer.update()
        seen[what] = later()

    change("moved", lambda: setattr(one.location, "x", one.location.x - 0.2))
    change("mesh", lambda: (setattr(one.data.vertices[3].co, "z", 0.1), one.data.update()))
    change("gap", lambda: setattr(group, "contact_gap_rat", 2.0 * group.contact_gap_rat))
    change("fixed gap", lambda: setattr(group, "use_group_bounding_box_diagonal", not group.use_group_bounding_box_diagonal))
    uv = one.data.uv_layers.new(name="UVMap").uv
    uv.foreach_set("vector", [x for loop in one.data.loops for x in one.data.vertices[loop.vertex_index].co.xy])
    change("pattern", lambda: (setattr(row, "pattern_uv_map", "UVMap"), setattr(row, "rest_shape_source", "UV_PATTERN")))
    change("pattern scale", lambda: setattr(row, "pattern_scale", 1.5 * row.pattern_scale))
    group.enable_strain_limit = True            # Ease In does nothing without it
    change("ease in", lambda: setattr(group, "ease_in", True))
    change("weld", lambda: setattr(state.merge_pairs[0], "weld", True))
    change("seam", lambda: seams.update_seam(scene, state.merge_pairs[1], 0, notches=[(1, 1)]))
    one.keyframe_insert("location", frame=1)
    one.location.z += 0.3
    one.keyframe_insert("location", frame=5)
    change("keys", lambda: scene.frame_set(1))
    change("frame", lambda: scene.frame_set(5))
    seen["same again"] = later()
    mcp_check(result, "C_figures_kept",
              all(right for _n, right in seen.values()) and seen.pop("same")[0] == 0 and seen.pop("same again")[0] == 0
              and all(n > 0 for n, _right in seen.values()), seen)

    # ----- D ---------------------------------------------------------
    from mathutils import Matrix
    import types

    region = types.SimpleNamespace(width=800, height=600)
    lens = Matrix.Diagonal((0.4, 0.5, 0.01, 1.0)) @ Matrix.Translation((-2.0, -2.0, 0.0))
    view = mode._View(region, types.SimpleNamespace(perspective_matrix=lens))
    view.covered = lambda point, cast: False
    session = mode.TailorSession(scene)
    rng = np.random.default_rng(4)
    projected, real_project, unlike, hits = [], mode._View.project, [], 0
    mode._View.project = lambda self, points: (projected.append(1), real_project(self, points))[1]
    try:
        for _ in range(200):
            mouse = rng.uniform((0, 0), (800, 600))
            projected.clear()
            got = session.pick(view, mouse), view.in_reach(session.committed, mouse)
            most = max(len(projected), locals().get("most", 0))
            near = sorted(((dist, order, int(piece.outline[k]), name)
                           for order, (name, piece) in enumerate(session.pieces.items())
                           for k, dist, _point in view.near(piece.pos[piece.edges[piece.outline]], mouse)))
            alone = [k for k, item in enumerate(session.committed) if list(view.near(item["segments"], mouse))]
            hits += bool(near) + bool(alone)
            if got[0] != ((near[0][3], near[0][2]) if near else None) or not set(alone) <= set(got[1]):
                unlike.append([list(map(float, mouse)), str(got), str(near[:1]), alone])
    finally:
        mode._View.project = real_project
    mcp_check(result, "D_pointer_over_all_seams", not unlike and hits > 20 and most <= 2,
              {"unlike": unlike[:2], "hits": hits, "projected": most})

    # ----- E ---------------------------------------------------------
    row.rest_shape_source = "INITIAL"
    group.ease_in = False
    scene.frame_set(1)
    for spec in (allow.SELF_ALLOWANCE, allow.INTER_OBJECT_ALLOWANCE):
        setattr(group, spec.enable_prop, True)
        setattr(group, spec.all_objects_prop, False)
        item = allow.allowance_objects(group, spec).add()
        item.uuid = row.uuid
    with counted((check, "_weld_sets"), (allow, "allowed_object_uuids")) as calls:
        steps = check.check_start_pose_steps(bpy.context)
        turns = 0
        while True:
            try:
                next(steps)
                turns += 1
            except StopIteration as stop:
                report = stop.value
                break
    # Four for the pairs, three for the gap and one for the short edges.
    mcp_check(result, "E_check_reads_once",
              calls["_weld_sets"] == 1 and calls["allowed_object_uuids"] <= 8 and turns >= 6
              and len(report["checked_objects"]) == 16,
              {**calls, "turns": turns, "refused": report["refused"]})

    # ----- F ---------------------------------------------------------
    bpy.ops.object.create_group()
    second = list(groups.iterate_active_object_groups(scene))[-1]
    second.object_type = "STATIC"
    item = second.assigned_objects.add()
    item.name, item.uuid = one.name, row.uuid
    stray, _column = _sheet("Stray", 9.0, 9.5, 1, 1)
    asked = [one, made[1, 1], stray]
    ask = lambda: ([snap._get_group_type_by_obj(scene, o) for o in asked],
                   [snap._get_pair_contact_gaps(scene, x, y) for x in asked for y in asked])
    outside = ask()
    with groups.member_index():
        inside = ask()
        again = ask()
    item.uuid = ""
    after = ask()
    mcp_check(result, "F_lookup_as_asked_alone",
              outside == inside == again and outside[0] == ["SHELL", "SHELL", None] and not groups._members.rows
              and not groups._members.memo and after[1] != outside[1],
              {"outside": str(outside), "inside": str(inside), "after": str(after)})
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
