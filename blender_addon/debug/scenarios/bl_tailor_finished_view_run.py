# File: scenarios/bl_tailor_finished_view_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view over a real solve of three small sewn sheets.
#
#   A. transfer_unchanged: with the view on, Transfer sends the same bytes.
#   B. follows_fetched_frames: on every fetched frame the view is the solved
#      pieces, with the sewn vertices joined and the slit left open.
#   H. rests_during_fetch: Fetch All evaluates the view for its last frame only,
#      not for each one, and a failure, a cancel or a file saved meanwhile
#      leaves no view switched off.
#   C. follows_a_re_run: with the view left on, a second run with more frames is
#      shown without touching the view.
#   D. node_editor_applies: a graph that groups every object by a pattern takes
#      the pieces, not the view.
#   E. undo: undoing the button brings the pieces back, redo the view.
#   F. saved: after saving and opening the file, the view follows, the panel
#      says it is on, and turning it off shows the pieces as before.
#   I. wear_follows_a_fetch: a view made before the run measures its wear when the
#      frames are there, and again after the next run.
#   G. baked: a garment without its seams keeps its view and can turn it off.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_transfer_unchanged",
    "B_follows_fetched_frames",
    "C_follows_a_re_run",
    "D_node_editor_applies",
    "E_undo",
    "F_saved",
    "G_baked",
    "H_rests_during_fetch",
    "I_wear_follows_a_fetch",
)

_DRIVER_BODY = r"""
import os

import numpy as np

COLUMNS, ROWS, SIZE = 5, 5, 0.1
JOINED = 4                       # of the five vertices of a side, from the bottom
NAMES = ["Left", "Middle", "Right"]


def sheet(name, x0):
    mesh = bpy.data.meshes.new(name)
    at = lambda i, j: j * COLUMNS + i
    mesh.from_pydata(
        [(x0 + SIZE * i, SIZE * j, 3.0) for j in range(ROWS) for i in range(COLUMNS)], [],
        [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for j in range(ROWS - 1) for i in range(COLUMNS - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)


def column(i, n=ROWS):
    return [j * COLUMNS + i for j in range(n)]


def points(obj):
    got = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = got.to_mesh()
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    m = np.array(got.matrix_world)
    got.to_mesh_clear()
    return out.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def sewn_points():
    # The view before it is smoothed, where a closed seam is one point.
    view = ops.finished_view(bpy.context.scene)
    shown = [m.show_viewport for m in view.modifiers]
    for m in view.modifiers:
        m.show_viewport = m.name == "Sew"
    out = points(view)
    for m, was in zip(view.modifiers, shown):
        m.show_viewport = was
    return out


def follow(frames):
    # The farthest a solved point is from the view, over *frames*, how many
    # points the view has there, and how far the cloth itself moved.
    far, counts, moved, first = 0.0, set(), 0.0, None
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        solved = np.concatenate([points(bpy.data.objects[n]) for n in NAMES])
        seen = sewn_points()
        counts.add(len(seen))
        far = max(far, float(np.linalg.norm(solved[:, None] - seen[None], axis=2).min(axis=1).max()))
        first = solved if first is None else first
        moved = max(moved, float(np.abs(solved - first).max()))
    return {"far": round(far, 5), "counts": sorted(counts), "moved": round(moved, 5)}


def shown_state():
    scene = bpy.context.scene
    return [ops.finished_view(scene) is not None, [bpy.data.objects[n].hide_render for n in NAMES]]


def solve(frames):
    dh.build_and_wait(*dh.encode_payload(), message="finished_run:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=frames - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()


try:
    dh = DriverHelpers(pkg, result)
    ops = mod("mesh_ops.finished_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for k, name in enumerate(NAMES):
        sheet(name, k * (SIZE * (COLUMNS - 1) + 0.003))
    dh.save_blend(PROBE_DIR, "finished_run.blend")
    blend = bpy.data.filepath
    dh.configure_state(project_name="finished_run", frame_count=5)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for name in NAMES:
        cloth.add(name)
    cloth.param.use_group_bounding_box_diagonal = False
    cloth.param.contact_gap = 0.001
    text = lambda run: ", ".join(map(str, run))
    for a, b in (("Left", "Middle"), ("Middle", "Right")):
        dh.api.solver.sew_seam(a, text(column(COLUMNS - 1, JOINED)), b, text(column(0, JOINED)))
        dh.api.solver.set_merge_pair_properties(object_a=a, object_b=b, stitch_stiffness=20.0)
    # Two runs of JOINED vertices each become one; the last of each side is a slit.
    want = [3 * COLUMNS * ROWS - 2 * JOINED]
    on, off = [True, [True] * 3], [False, [False] * 3]

    # ----- A --------------------------------------------------------
    plain = dh.encode_payload()
    dh.api.solver.add_finished_view(wear=1.0)
    viewed = dh.encode_payload()
    seen = [bpy.data.objects[n].visible_get() for n in NAMES]
    record("A_transfer_unchanged", plain == viewed and all(seen),
           {"same": [x == y for x, y in zip(plain, viewed)], "visible": seen})

    # ----- B --------------------------------------------------------
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="finished_run")
    def worn():
        # Which frames the wear is measured on, and what the panel says of it.
        mod("core.finished_hold").settle(look=False)          # what the frame pump does
        view = ops.finished_view(bpy.context.scene)
        return view.get("ppf_wear_of", ""), mod("mesh_ops.wear_ops").missing(view)
    wears = [worn()]
    solve(5)
    wears.append(worn())
    got = follow(range(1, 6))
    problem = ops.view_problem(bpy.context.scene)
    record("B_follows_fetched_frames",
           got["counts"] == want and got["far"] < 0.004 and got["moved"] > 0.0005 and problem == "",
           {"got": got, "want": want, "problem": problem})

    # ----- C --------------------------------------------------------
    mod("core.animation").clear_animation_data(bpy.context)
    bpy.context.scene.frame_set(1)
    dh.groups.get_addon_data(bpy.context.scene).state.frame_count = 9
    solve(9)
    wears.append(worn())
    record("I_wear_follows_a_fetch",
           wears[0][0] == "" and wears[0][1].startswith("No frames yet") and wears[1][0] and wears[2][0]
           and wears[1][0] != wears[2][0] and wears[1][1] == wears[2][1] == "", {"wears": wears})
    again = follow(range(1, 10))
    record("C_follows_a_re_run",
           again["counts"] == want and again["far"] < 0.004 and again["moved"] > got["moved"],
           {"first": got, "again": again})

    # ----- H --------------------------------------------------------
    hold = mod("core.finished_hold")
    client = mod("core.client")
    evaluated = []

    def count(scene, depsgraph):
        view = ops.finished_view(scene)
        evaluated.extend(1 for u in depsgraph.updates if u.id.original == view and u.is_updated_geometry)

    def fetch_again():
        evaluated.clear()
        dh.fetch_and_drain()
        return len(evaluated)
    events = (bpy.app.handlers.frame_change_post, bpy.app.handlers.depsgraph_update_post)
    for event in events:
        event.append(count)
    try:
        counts = {"rests": fetch_again()}
        real, hold.hold = hold.hold, lambda scene: None
        try:
            counts["without"] = fetch_again()
        finally:
            hold.hold = real
    finally:
        for event in events:
            event.remove(count)
    view = ops.finished_view(bpy.context.scene)
    seen = lambda: [ops.finished_view(bpy.context.scene).hide_viewport, hold.HELD in ops.finished_view(bpy.context.scene)]
    ends = {"fetched": seen()}
    hold.hold(bpy.context.scene)
    ends["held"] = seen()
    client._refuse_apply("apply: a test failure")
    ends["failed"] = seen()
    hold.hold(bpy.context.scene)
    hold.settle(look=False)              # what the frame pump does after a cancel
    ends["cancelled"] = seen()
    view.hide_viewport = True            # as the artist set it
    hold.hold(bpy.context.scene)
    hold.release()
    ends["own"] = seen()
    view.hide_viewport = False

    # ----- E --------------------------------------------------------
    dh.api.solver.remove_finished_view()
    bpy.ops.ed.undo_push(message="off")
    bpy.ops.object.tailor_finished_view("EXEC_DEFAULT", True)
    steps = [shown_state()]
    bpy.ops.ed.undo()
    steps.append(shown_state())
    bpy.ops.ed.redo()
    steps.append(shown_state())
    after = follow((2, 9))
    record("E_undo", steps == [on, off, on] and after["counts"] == want, {"steps": steps, "after": after})

    # ----- F --------------------------------------------------------
    bpy.data.objects["Right"].name = "Sleeve"          # the view follows the object, not its name
    NAMES[2] = "Sleeve"
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    bpy.ops.wm.open_mainfile(filepath=blend)
    opened = [shown_state(), ops.view_problem(bpy.context.scene), ops.is_shown(bpy.context.scene)]
    loaded = follow(range(1, 10))
    hold.hold(bpy.context.scene)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    hold._held = False                   # another session opens it
    bpy.ops.wm.open_mainfile(filepath=blend)
    hold.settle(look=True)
    ends["opened"] = seen()
    record("H_rests_during_fetch",
           1 <= counts["rests"] <= 2 and counts["without"] >= 8
           and ends == {"fetched": [False, False], "held": [True, True], "failed": [False, False],
                        "cancelled": [False, False], "own": [True, False], "opened": [False, False]},
           {"counts": counts, "ends": ends})
    bpy.ops.object.tailor_remove_finished_view()
    closed = [shown_state(), [k for n in NAMES for k in bpy.data.objects[n].keys() if k.startswith("ppf_finished")],
              [g.name for g in bpy.data.node_groups if g.name.startswith("Finished View")]]
    record("F_saved",
           opened == [on, "", True] and loaded["counts"] == want and loaded["far"] < 0.004
           and loaded["moved"] > got["moved"] and closed == [off, [], []],
           {"opened": opened, "loaded": loaded, "closed": closed})

    # ----- G --------------------------------------------------------
    dh.api.solver.add_finished_view()
    mod("core.animation").clear_animation_data(bpy.context)
    bpy.context.scene.frame_set(1)
    for k in (1, 0):
        bpy.ops.object.tailor_remove_pair_seams(pair_index=k)
    left = [ops.view_problem(bpy.context.scene), ops.is_shown(bpy.context.scene),
            bpy.ops.object.tailor_remove_finished_view.poll()]
    baked = follow((1,))
    record("G_baked", left == ["", True, True] and baked["counts"] == want, {"left": left, "baked": baked})

    # ----- D, last: it makes the groups anew ------------------------
    for g in list(groups().values()):
        must("delete_group", group_uuid=g["uuid"])
    graph("G", [node("all", "find_objects", pattern="*"), node("mat", "material", {"object_type": "SHELL"}),
                node("cloth", "group", name="ByGraph")],
          [("all.objects", "cloth.objects"), ("mat.material", "cloth.material"), ("cloth.group", "Setup.groups")])
    must("apply_node_graph", name="G")
    taken = members(groups()["ByGraph"])
    record("D_node_editor_applies", taken == sorted(NAMES) and ops.is_shown(bpy.context.scene), {"taken": taken})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
