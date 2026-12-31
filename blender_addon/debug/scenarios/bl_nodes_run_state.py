# File: scenarios/bl_nodes_run_state.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a run of a graph's actions, Apply and the map do when the file, the
# graph or the add-on moves under them. The run is turned by hand, so it needs
# no window.
#
#   A. a_deleted_graph_stops_the_run.
#   B. a_renamed_scene_is_the_same_scene, and another one is not, also after
#      the last step.
#   C. stopping_the_server_keeps_the_steps: a queued step still runs.
#   D. stop_leaves_the_work_and_cancel_ends_it, a connection attempt too.
#   E. a_step_waits_for_an_unfinished_edit.
#   F. a_failure_that_reads_as_before_is_one.
#   G. a_script_not_shown_is_not_written.
#   H. apply_is_refused_before_the_first_write.
#   I. what_was_found_is_of_its_scene.
#   J. an_ok_of_apply_writes_only_what_was_shown.
#   K. a_map_of_a_deleted_graph_is_taken_off.
#   L. between_two_steps_nothing_else_takes_the_solver: a button or a tool is
#      refused while a run waits, and accepted once it is stopped. Captures,
#      Resolve, mesh edits and Apply (button, tool, Auto Apply) are among them.
#   M. a_call_not_at_work_lets_nothing_in: a step's call still queued, or
#      answered and not collected, refuses as between two steps.
#
# No server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_deleted_graph_stops_the_run",
    "B_a_renamed_scene_is_the_same_scene",
    "C_stopping_the_server_keeps_the_steps",
    "D_stop_leaves_the_work_and_cancel_ends_it",
    "E_a_step_waits_for_an_unfinished_edit",
    "F_a_failure_that_reads_as_before_is_one",
    "G_a_script_not_shown_is_not_written",
    "H_apply_is_refused_before_the_first_write",
    "I_what_was_found_is_of_its_scene",
    "J_an_ok_of_apply_writes_only_what_was_shown",
    "K_a_map_of_a_deleted_graph_is_taken_off",
    "L_between_two_steps_nothing_else_takes_the_solver",
    "M_a_call_not_at_work_lets_nothing_in",
)

_DRIVER_BODY = r"""
try:
    sheets()
    actions, tree_mod, editor = mod("nodes.actions"), mod("nodes.tree"), mod("nodes.editor")
    tasks, com = mod("mcp.task_system"), mod("core.client").communicator
    debug_ops = mod("ui.debug_ops")

    def chain(name, tools, extra=(), links=()):
        nodes = [node("s%d" % i, "action", {"tool": t}) for i, t in enumerate(tools)]
        wires = [("s%d.then" % i, "s%d.after" % (i + 1)) for i in range(len(tools) - 1)]
        graph(name, nodes + list(extra), wires + [("s%d.then" % (len(tools) - 1), "Setup.actions"), *links])
        return tree_mod.find_tree(name)

    def drive(turns=40):
        for _ in range(turns):
            if not actions.running():
                break
            actions._run.tick()
            tasks.process_mcp_tasks()
        return actions.status()

    two = ("set_current_frame", "set_current_frame")

    def quiet_chain(name):
        graph(name, [node("s0", "wait_action", {"until": "IDLE"}), node("s1", "wait_action", {"until": "IDLE"})],
              [("s0.then", "s1.after"), ("s1.then", "Setup.actions")])
        return tree_mod.find_tree(name)

    tree = quiet_chain("Gone")
    actions.start(tree)
    must("delete_node_graph", name="Gone")
    said = drive()
    record("A_a_deleted_graph_stops_the_run",
           said["state"] == "FAILED" and "deleted" in said["message"], said)

    scene = bpy.context.scene
    tree = quiet_chain("Renamed")
    actions.start(tree)
    scene.name = "Another name"
    renamed = drive()
    actions.start(tree)
    actions._run.at = len(actions._run.steps)
    actions._run.scene_uid += 1
    other = drive()
    record("B_a_renamed_scene_is_the_same_scene",
           renamed["state"] == "FINISHED" and other["state"] == "FAILED" and "another scene" in other["message"],
           {"renamed": renamed, "other": other})

    local = tasks.post_mcp_task("get_scene_info", {}, local=True)
    remote = tasks.post_mcp_task("get_scene_info", {})
    tasks.refuse_queued_tasks()
    tasks.process_mcp_tasks()
    ready, reply = tasks.try_get_mcp_result(local)
    try:
        refused = tasks.try_get_mcp_result(remote)
    except Exception as exc:
        refused = type(exc).__name__
    record("C_stopping_the_server_keeps_the_steps",
           ready and reply.get("status") != "error" and refused == "ProtocolError",
           {"reply": str(reply)[:200], "refused": str(refused)})

    # A call that answers later, held as one encoding the scene is.
    dropped, cancelled = [], []
    held = tasks._execute_blender_task
    deferred = mod("mcp.deferred").Deferred
    replies = []
    for name, how in (("Stops", lambda: actions.stop()), ("Cancels", lambda: actions.cancel())):
        stopped = []
        tasks._execute_blender_task = lambda kind, args: deferred(cancel=lambda: stopped.append(1))
        try:
            actions.start(chain(name, ["transfer_data"]), actions.Plan(
                [{"node": "s0", "kind": "action", "tool": "set_current_frame", "until": "", "args": {"frame": 1}}]))
            for _ in range(8):
                actions._run.tick()
                tasks.process_mcp_tasks(deferrable=True)
            how()
            replies.append(len(stopped))
        finally:
            tasks._execute_blender_task = held
            tasks._answering = None
    called = []
    held_connecting, com.is_connecting = com.is_connecting, lambda: True
    registry = mod("mcp.decorators").get_handler_registry()
    held_disconnect = registry["disconnect"]["func"]
    registry["disconnect"]["func"] = lambda args: called.append(1) or {"status": "success"}
    try:
        actions.start(quiet_chain("Connecting"))
        tool_name = actions.cancel()
    finally:
        com.is_connecting = held_connecting
        registry["disconnect"]["func"] = held_disconnect
    record("D_stop_leaves_the_work_and_cancel_ends_it",
           replies == [0, 1] and tool_name == "disconnect" and called == [1],
           {"stopped": replies, "tool": tool_name})

    dragged = chain("Dragging", ["set_current_frame"])
    undo_steps = mod("mcp.undo_steps")
    held_user = undo_steps.user_operator_running
    undo_steps.user_operator_running = lambda: "transform.translate"
    try:
        actions.start(dragged, actions.Plan(
            [{"node": "s0", "kind": "action", "tool": "set_current_frame", "until": "", "args": {"frame": 3}}]))
        waiting = drive(12)
    finally:
        undo_steps.user_operator_running = held_user
    went = drive()
    record("E_a_step_waits_for_an_unfinished_edit",
           waiting["state"] == "RUNNING" and "transform.translate" in waiting["waiting_for"]
           and went["state"] == "FINISHED" and bpy.context.scene.frame_current == 3,
           {"waiting": waiting, "went": went})

    outcomes = mod("ui.dynamics.job_outcomes")
    outcomes.keep_report("bake", "ERROR", "no frames")
    since = actions._errors()
    old = actions.failure(since, "set_current_frame")
    outcomes.keep_report("bake", "ERROR", "no frames")
    again = actions.failure(since, "set_current_frame")
    outcomes.clear_outcome("bake")
    nothing = actions._errors()
    unmade = actions.failure(nothing, "connect")
    stayed = actions.failure(nothing, "start_remote_server")
    record("F_a_failure_that_reads_as_before_is_one",
           old == "" and again == "no frames" and "connection" in unmade and "server" in stayed,
           {"old": old, "again": again, "connect": unmade, "server": stayed})

    graph("Force", [node("v", "vector", value=[1, 0, 0]), node("f", "force_script"),
                    node("w", "wait_action", {"until": "IDLE"}), node("a", "apply_action")],
          [("v.value", "f.acceleration"), ("f.scene", "Setup.scene"), ("w.then", "a.after"),
           ("a.then", "Setup.actions")])
    tree = tree_mod.find_tree("Force")
    plan = actions.prepare(tree, confirmed=True)
    shown = [a for a in plan.asks if a[1] == "code"]
    actions.start(tree, plan)
    edit("Force", {"op": "set", "id": "v", "values": {"value": [0, 0, 5]}})
    said = drive()
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    record("G_a_script_not_shown_is_not_written",
           len(shown) == 1 and said["state"] == "FAILED" and "script" in said["message"]
           and state.force_field_script is None, {"asks": str(plan.asks), "status": said})

    graph("Two", [node("o", "objects", names="Cloth0, Cloth1"), node("g", "group", name="Pair")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="Two")
    edit("Two", {"op": "set", "id": "g", "props": {"object_type": "SOLID"}},
         {"op": "set", "id": "o", "values": {"names": "Cloth0"}})
    held_render, debug_ops.is_render_anim_running = debug_ops.is_render_anim_running, lambda: True
    try:
        found = must("check_node_graph", name="Two")
        refused = tool("apply_node_graph", name="Two")
    finally:
        debug_ops.is_render_anim_running = held_render
    kept = groups()["Pair"]
    record("H_apply_is_refused_before_the_first_write",
           not found["valid"] and refused.get("status") == "error" and kept["object_type"] == "SHELL"
           and members(kept) == ["Cloth0", "Cloth1"], {"errors": found["errors"], "group": kept})

    tree = tree_mod.find_tree("Two")
    here = bpy.context.scene
    must("apply_node_graph", name="Two")
    editor.checked[tree.session_uid] = {**mod("nodes.service").check(tree), "scene_uid": here.session_uid}
    away = bpy.data.scenes.new("Away")
    away.zozo_contact_solver_nodes.tree = tree
    of_here = [text for _, text in editor.status(here, tree)]
    of_away = [text for _, text in editor.status(away, tree)]
    record("I_what_was_found_is_of_its_scene",
           "Applied" in of_here and "Applied" not in of_away and editor._checked(away, tree) is None
           and editor._checked(here, tree) is not None, {"here": of_here, "away": of_away})
    actions.forget_run()

    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    area.spaces.active.node_tree = tree
    region = next(r for r in area.regions if r.type == "WINDOW")
    # What a confirmation would have shown, before another graph takes the scene.
    shown = editor._shown(mod("nodes.service").check(tree))
    graph("Other", [node("o", "objects", names="Cloth1"), node("g", "group", name="Second")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="Other", allow_cache_loss=True)
    try:
        with bpy.context.temp_override(window=window, area=area, region=region, space_data=area.spaces.active):
            replied = str(bpy.ops.ppf_nodes.apply(shown=shown))
    except RuntimeError as exc:
        replied = str(exc)
    record("J_an_ok_of_apply_writes_only_what_was_shown", "press Apply again" in replied, {"reply": replied})

    map_view = mod("nodes.map_view")
    graph("Mapped", [], [])
    map_view.shown.update(tree=tree_mod.find_tree("Mapped").session_uid)
    bpy.data.node_groups.remove(tree_mod.find_tree("Mapped"))
    held_once, map_view.once = map_view.once, lambda what: what()
    try:
        map_view._on_edit(bpy.context.scene, None)
    finally:
        map_view.once = held_once
    record("K_a_map_of_a_deleted_graph_is_taken_off", not map_view.shown, {"shown": str(map_view.shown)})

    graph("Waiting", [node("s0", "wait_action", {"until": "SECONDS"}, seconds=60.0)],
          [("s0.then", "Setup.actions")])
    bake_ops, solver_ui = mod("ui.dynamics.bake_ops"), mod("ui.solver")
    transfer = mod("ui.dynamics.static_deform_ops")

    resolve, cleaning = mod("mesh_ops.intersection_ops"), mod("mesh_ops.cleaning_ops")

    def reasons():
        return [bake_ops._bake_refusal(), solver_ui.solver_cache_delete_refusal(),
                transfer.scene_job_refusal(), str(tool("bake_all_animation").get("message")),
                transfer.capture_start_refusal("STATIC"), transfer.capture_start_refusal("PIN"),
                transfer.capture_clear_refusal(), resolve.resolve_start_refusal(),
                cleaning.mesh_edit_refusal(), str(tool("apply_node_graph", name="Two").get("message"))]

    def button():
        with bpy.context.temp_override(window=window, area=area, region=region, space_data=area.spaces.active):
            return bpy.ops.ppf_nodes.apply.poll()

    area.spaces.active.node_tree = tree_mod.find_tree("Two")
    actions.start(tree_mod.find_tree("Waiting"))
    drive(8)
    held = reasons()
    held_button, held_auto = button(), editor._auto_apply_now()
    actions.stop()
    after = reasons()
    taken = "actions of a node graph are running"
    record("L_between_two_steps_nothing_else_takes_the_solver",
           all(taken in r for r in held) and not any(taken in r for r in after)
           and not held_button and button() and held_auto == editor._AUTO_DELAY_S,
           {"held": held, "after": after, "button": held_button, "auto": held_auto})

    passes = mod("nodes.passes")
    actions.start(chain("Queued", ["set_current_frame"]), actions.Plan(
        [{"node": "s0", "kind": "action", "tool": "set_current_frame", "until": "", "args": {"frame": 1}}]))
    for _ in range(12):
        if actions._run.task is not None:
            break
        actions._run.tick()
    queued = passes.step_refusal()
    tasks.process_mcp_tasks()
    answered = passes.step_refusal()
    posted = actions._run.task is not None
    said = drive()
    record("M_a_call_not_at_work_lets_nothing_in",
           posted and taken in queued and taken in answered and said["state"] == "FINISHED",
           {"queued": queued, "answered": answered, "status": said})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
