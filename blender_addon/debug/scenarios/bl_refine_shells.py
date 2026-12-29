# File: scenarios/bl_refine_shells.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Run in Passes on two small sheets sewn along an edge, one of them pinned: the
# button solves, refines and solves again, for real. The steps of the
# passes, their failures and Stop need no solver: addon_host_tests/_passes_.py.
#
#   A. passes_refine_and_run: the button runs the passes set in the panel. The
#      triangles grew within the increase, the animation fits the new mesh, and
#      Bake Animation is there to press.
#   B. the_setup_is_carried: the coarse vertices keep their numbers and places,
#      the pin holds the vertices of its edge and no other, and both sides of
#      the seam are chains of edges.
#   C. pin_and_seam_hold: in the last frame of the refined cloth.
#   D. restore_puts_the_first_mesh_back: vertices, seam, stitch and pin, of the
#      renamed object and with the very mesh it had.
#   E. bake_makes_it_final: refined again and one sheet baked, that one keeps the
#      refined mesh and its original is let go. The other can still go back.
#   F. terminate_ends_all_the_passes: in the middle of the first solve.
#   G. a_piece_can_keep_its_mesh: a third sheet, not refined in passes, is
#      solved with the others on its own mesh, and refine_shells without names
#      leaves it alone too. So does one of the two sewn sheets, and the seam holds.
#
# Kept small, since CI runs it.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_passes_refine_and_run",
    "B_the_setup_is_carried",
    "C_pin_and_seam_hold",
    "D_restore_puts_the_first_mesh_back",
    "E_bake_makes_it_final",
    "F_terminate_ends_all_the_passes",
    "G_a_piece_can_keep_its_mesh",
)

_DRIVER_BODY = r"""
import numpy as np

PROJECT = "refine_shells"
FRAMES = 10  # the least Frame Count takes
CUTS = 4
TRIANGLES = 2 * 2 * CUTS * CUTS
try:
    dh = DriverHelpers(pkg, result)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    def sheet(name, x):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=CUTS, y_subdivisions=CUTS, size=1.0, location=(x, 0.0, 0.0))
        bpy.context.object.name = name
        return bpy.context.object

    def points(obj):
        out = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        obj.data.vertices.foreach_get("co", out)
        return out.reshape(-1, 3)

    def side(obj, x):
        co = points(obj)
        found = np.flatnonzero(np.abs(co[:, 0] - x) < 1e-4)
        return [int(i) for i in found[np.argsort(co[found, 1])]]

    left, right, under = sheet("Left", 0.0), sheet("Right", 1.01), sheet("Under", 3.0)
    left.vertex_groups.new(name="Held").add(side(left, -0.5), 1.0, "REPLACE")
    dh.save_blend(PROBE_DIR, "refine_shells.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES, frame_rate=25, gravity=(0.0, 0.0, -9.8))
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=PROJECT)
    api = mod("ops.api").solver
    api.create_group("Cloth", type="SHELL").add("Left", "Right").create_pin("Left", "Held")
    api.create_group("Lining", type="SHELL").add("Under")
    lining = must("get_active_groups")["groups"][1]["uuid"]
    must("set_object_refine_in_passes", group_uuid=lining, object_name="Under", refine_in_passes=False)
    must("sew_seam", object_a="Left", vertices_a=side(left, 0.5), object_b="Right", vertices_b=side(right, -0.5))
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    pair = state.merge_pairs[0]
    sheets_ = (left, right)
    coarse = {obj.name: points(obj) for obj in sheets_}
    meshes = [obj.data for obj in sheets_]
    plain = under.data
    pc2 = mod("core.pc2")
    com = mod("core.client").communicator

    def sewn():
        return json.loads(pair.seams_json)

    first_seam, first_stitch = sewn(), json.loads(pair.cross_stitch_json)

    def pinned(obj):
        # Looked up anew: the group belongs to the mesh, which is another now.
        held = obj.vertex_groups["Held"].index
        return [v.index for v in obj.data.vertices if any(g.group == held for g in v.groups)]

    def is_chain(obj, run):
        edges = {frozenset(e.vertices) for e in obj.data.edges}
        return all(frozenset(p) in edges for p in zip(run, run[1:]))

    def frames(obj):
        path = dh.find_pc2_for(obj)
        return np.array(dh.read_pc2(path), dtype=np.float64) if path else np.empty((0, 0, 3))

    def session():
        state.run_passes, state.run_max_increase = 2, 2.0
        bpy.ops.object.run_shell_passes()
        waited, seen = 0.0, []
        while waited < 120.0:
            done = must("get_remote_status")["passes"]
            if done["pass"] not in seen:
                seen.append(done["pass"])
            if done["state"] != "RUNNING":
                break
            waited += 0.1
            yield 0.1
        now = [len(obj.data.polygons) for obj in sheets_]
        a, b = frames(left), frames(right)
        can_bake = bpy.ops.solver.bake_all_animation.poll() and bpy.ops.object.bake_animation.poll()
        fits = [a.shape[:2], b.shape[:2]] == [(FRAMES, len(obj.data.vertices)) for obj in sheets_]
        record("A_passes_refine_and_run",
               done["state"] == "FINISHED" and seen == [1, 2] and done["triangles"] == [sum(now)]
               and TRIANGLES < sum(now) <= 2 * TRIANGLES and fits and can_bake,
               {"status": done, "seen": seen, "triangles": now, "can_bake": can_bake, "shapes": [a.shape, b.shape]})

        alone = frames(under)
        whole = under.data == plain and len(plain.polygons) == CUTS * CUTS
        fell = float(alone[-1][:, 2].max()) if len(alone) else None

        kept = [float(np.abs(points(obj)[:len(coarse[obj.name])] - coarse[obj.name]).max()) for obj in sheets_]
        seam = sewn()[0]
        pins = pinned(left)
        record("B_the_setup_is_carried",
               max(kept) == 0.0 and pins == sorted(side(left, -0.5))
               and is_chain(left, seam["a"]) and is_chain(right, seam["b"])
               and sorted(seam["a"]) == sorted(side(left, 0.5)) and sorted(seam["b"]) == sorted(side(right, -0.5)),
               {"moved": kept, "pins": pins, "seam": seam})

        gap = still = drop = None
        if fits:
            ends = [(seam["a"][0], seam["b"][-1 if seam["reverse"] else 0]),
                    (seam["a"][-1], seam["b"][0 if seam["reverse"] else -1])]
            world = b[-1] + np.array(right.location)
            gap = max(float(np.linalg.norm(a[-1][i] - world[j])) for i, j in ends)
            still = float(np.abs(a[-1][pins] - a[0][pins]).max())
            drop = float(b[-1][:, 2].min())
        record("C_pin_and_seam_hold", fits and gap < 0.05 and still < 1e-3 and drop < -0.02,
               {"gap": gap, "still": still, "drop": drop})

        reply = must("refine_shells", max_increase=2.0)
        again = [len(obj.data.polygons) for obj in sheets_]
        named = sorted(row["name"] for row in reply["objects"])
        left.name = "Renamed"
        bpy.ops.object.restore_original_meshes()
        left.name = "Left"
        back = [bool(np.array_equal(points(obj), coarse[obj.name])) for obj in sheets_]
        record("D_restore_puts_the_first_mesh_back",
               all(back) and [obj.data for obj in sheets_] == meshes and sewn() == first_seam
               and json.loads(pair.cross_stitch_json) == first_stitch and pinned(left) == sorted(side(left, -0.5))
               and TRIANGLES < sum(again) <= 2 * TRIANGLES and not bpy.ops.object.restore_original_meshes.poll(),
               {"same": back, "seam": sewn(), "first": first_seam, "refined": reply})

        # A made-up animation, as only the bake is of interest here.
        def pretend(bend):
            for obj in sheets_:
                x = points(obj)
                wave = np.zeros_like(x)
                wave[:, 2] = bend * np.sin(9.0 * x[:, 0])
                path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
                pc2.write_pc2(path, [x + k * wave for k in range(FRAMES)])
                pc2.setup_mesh_cache_modifier(obj, path)
            for k in range(FRAMES):
                state.add_fetched_frame(k)

        # One of two sewn pieces keeps its mesh, and the seam still runs along edges of both.
        pretend(0.05)
        cloth = must("get_active_groups")["groups"][0]["uuid"]
        must("set_object_refine_in_passes", group_uuid=cloth, object_name="Right", refine_in_passes=False)
        one = [row["name"] for row in must("refine_shells", max_increase=2.0)["objects"]]
        between = sewn()[0]
        apart = right.data == meshes[1] and is_chain(left, between["a"]) and is_chain(right, between["b"])
        must("restore_original_meshes")
        must("set_object_refine_in_passes", group_uuid=cloth, object_name="Right", refine_in_passes=True)
        record("G_a_piece_can_keep_its_mesh",
               whole and alone.shape[:2] == (FRAMES, len(plain.vertices)) and fell < -0.02
               and named == ["Left", "Right"] and under.data == plain and under.ppf_refined.coarse is None
               and one == ["Left"] and apart and sewn() == first_seam,
               {"whole": whole, "shape": alone.shape, "fell": fell, "refined": named, "one": one, "seam": between})

        pretend(0.05)
        must("refine_shells", max_increase=2.0)
        many = len(right.data.vertices)
        pretend(0.01)
        group = must("get_active_groups")["groups"][0]["uuid"]
        baked = tool("bake_group_animation", group_uuid=group, object_name="Right")
        waited = 0.0
        while waited < 30.0 and must("get_modal_job_status")["running_jobs"]:
            waited += 0.1
            yield 0.1
        kept_left = left.ppf_refined.coarse == meshes[0]
        final = right.ppf_refined.coarse is None and len(right.data.vertices) == many
        must("restore_original_meshes")
        record("E_bake_makes_it_final",
               baked.get("status") != "error" and final and kept_left and left.data == meshes[0]
               and len(right.data.vertices) == many > len(coarse["Right"]),
               {"baked": baked, "final": final, "kept": kept_left, "vertices": many})

        # Long enough that Terminate comes in the middle of the first solve.
        state.frame_count = 2000
        bpy.ops.object.run_shell_passes()
        waited = 0.0
        while waited < 60.0 and not bpy.ops.solver.terminate.poll():
            waited += 0.1
            yield 0.1
        middle = must("get_remote_status")["passes"]
        bpy.ops.solver.terminate()
        while waited < 90.0 and com.info.status.in_progress():
            waited += 0.1
            yield 0.1
        yield 1.0
        ended = must("get_remote_status")["passes"]
        record("F_terminate_ends_all_the_passes",
               middle["state"] == "RUNNING" and middle["pass"] == 1 and ended["state"] == "STOPPED"
               and not com.info.status.in_progress() and left.data == meshes[0],
               {"middle": middle, "ended": ended, "solver": com.info.status.value})
    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=180.0)
