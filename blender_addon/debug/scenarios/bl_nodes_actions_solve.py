# File: scenarios/bl_nodes_actions_solve.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A graph that sets a scene up, solves it and brings the frames back by itself.
#
#   A. actions_solve_the_graph: Apply, Transfer, Run and Fetch run in order, each
#      after the one before it has ended, and the cloth has its animation.
#   B. the_solve_used_the_graph: the free edge fell, the pinned one did not.
#   C. a_failed_action_stops_the_rest: the refused step is named with its node, and
#      the step after it does not run.
#   D. stop_starts_nothing_more: a stopped run ends where it is.
#   E. an_action_without_a_graph_is_refused: a graph with no action says so.
#   F. a_chain_that_connects_runs_again: a graph whose chain starts with Connect
#      and Start Server runs while both are already done, as on its second run.
#
# Needs a server and a short solve.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_actions_solve_the_graph",
    "B_the_solve_used_the_graph",
    "C_a_failed_action_stops_the_rest",
    "D_stop_starts_nothing_more",
    "E_an_action_without_a_graph_is_refused",
    "F_a_chain_that_connects_runs_again",
)

_DRIVER_BODY = r"""
PROJECT = "nodes_actions_solve"
FRAMES = 3
try:
    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "nodes_actions_solve.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES, frame_rate=25, gravity=(0.0, 0.0, 0.0))
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=PROJECT)
    graph("Solve", [
        node("sheet", "objects", names="Sheet"), node("m", "material", {"object_type": "SHELL"}, friction=0.1),
        node("hold", "pin", {"source": "VERTEX_GROUP"}, vertex_group="AllPin"), node("cloth", "group", name="Cloth"),
        node("world", "scene_settings", gravity=[0.0, 0.0, -9.8]),
        node("setup", "apply_action"), node("send", "action", {"tool": "transfer_data"}),
        node("run", "action", {"tool": "run_simulation"}), node("ended", "wait_action", {"until": "RUN_FINISHED"}),
        node("fetch", "action", {"tool": "fetch_animation"}),
    ], [("sheet.objects", "cloth.objects"), ("m.material", "cloth.material"), ("hold.pin", "cloth.pins"),
        ("cloth.group", "Setup.groups"), ("world.scene", "Setup.scene"), ("setup.then", "send.after"),
        ("send.then", "run.after"), ("run.then", "ended.after"), ("ended.then", "fetch.after"),
        ("fetch.then", "Setup.actions")])

    def finish(limit):
        waited = 0.0
        while waited < limit:
            now = must("get_node_actions_status")
            if now["state"] != "RUNNING":
                return now
            waited += 0.25
            yield 0.25
        return now

    def session():
        must("run_node_actions", name="Solve")
        done = yield from finish(400.0)
        order = [row["node"] for row in done["done"]]
        cached = dh.has_mesh_cache(plane)
        record("A_actions_solve_the_graph",
               done["state"] == "FINISHED" and order == ["setup", "send", "run", "ended", "fetch"] and cached,
               {"state": done["state"], "message": done["message"], "order": order, "cached": cached})
        path = dh.find_pc2_for(plane)
        frames = dh.read_pc2(path) if path else []
        moved = [[float(b[2] - a[2]) for a, b in zip(frames[0], frames[-1])]] if len(frames) else [[]]
        drop = moved[0]
        record("B_the_solve_used_the_graph",
               len(drop) == 4 and max(abs(drop[0]), abs(drop[1])) < 1e-3 and max(drop[2], drop[3]) < -1e-3,
               {"frames": len(frames), "moved": drop})

        graph("Again", [node("join", "action", {"tool": "connect"}),
                        node("serve", "action", {"tool": "start_remote_server"}),
                        node("look", "action", {"tool": "update_remote_status"})],
              [("join.then", "serve.after"), ("serve.then", "look.after"), ("look.then", "Setup.actions")])
        must("run_node_actions", name="Again")
        again = yield from finish(60.0)
        record("F_a_chain_that_connects_runs_again",
               again["state"] == "FINISHED" and [row["node"] for row in again["done"]][-3:] == ["join", "serve", "look"],
               {"status": again})

        graph("Bad", [node("wrong", "action", {"tool": "delete_group"}, group_uuid="No such group"),
                      node("after", "action", {"tool": "clear_solver"})],
              [("wrong.then", "after.after"), ("after.then", "Setup.actions")])
        must("run_node_actions", name="Bad")
        bad = yield from finish(30.0)
        record("C_a_failed_action_stops_the_rest",
               bad["state"] == "FAILED" and "wrong" in bad["message"] and "No such group" in bad["message"]
               and not bad["done"] and "Cloth" in groups(), {"status": bad})

        graph("Long", [node("pause", "wait_action", {"until": "SECONDS"}, seconds=60.0),
                       node("after", "action", {"tool": "clear_solver"})],
              [("pause.then", "after.after"), ("after.then", "Setup.actions")])
        must("run_node_actions", name="Long")
        yield 0.6
        second = tool("run_node_actions", name="Bad")
        stopped = must("stop_node_actions")
        yield 0.6
        later = must("get_node_actions_status")
        record("D_stop_starts_nothing_more",
               second.get("status") == "error" and stopped["state"] == "STOPPED" and later["state"] == "STOPPED"
               and not later["done"] and "Cloth" in groups(), {"second": second, "later": later})
        graph("None", [], [])
        none = tool("run_node_actions", name="None")
        record("E_an_action_without_a_graph_is_refused",
               none.get("status") == "error" and "no actions" in none["message"], {"reply": none})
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
    return nl.verdict(ctx, _CHECKS, timeout=600.0)
