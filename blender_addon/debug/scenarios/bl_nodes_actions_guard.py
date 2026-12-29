# File: scenarios/bl_nodes_actions_guard.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Run Actions asks and does before it starts, in a real window.
#
#   A. every_tool_is_judged: a tool is run unasked only if it reads or is a
#      listed everyday step, and every listed name is a tool.
#   B. the_button_asks_first: a step that runs code or deletes opens the
#      confirmation and runs nothing; the everyday chain asks nothing.
#   C. an_ok_runs_what_was_shown: OK after the graph changed is refused.
#   D. an_unapplied_graph_is_applied_first: before the scene is sent.
#   E. a_fetched_animation: the button clears it first and asks; MCP refuses.
#   F. the_editor_helpers: the chain recipe, the node title, the connection
#      settings offered and the status lines.
#   G. a_graph_cannot_redirect_unseen: connection changes are listed and
#      confirmed by Run Actions and Apply, Connect shows what it uses, and
#      Auto Apply holds them.
#   H. nothing_is_cut_from_the_dialog: every label fits, and what has no room
#      is counted and written to a text.
#   I. connect_shows_the_loaded_profile: after a load_profile step, Connect shows
#      the connection that step writes.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_every_tool_is_judged",
    "B_the_button_asks_first",
    "C_an_ok_runs_what_was_shown",
    "D_an_unapplied_graph_is_applied_first",
    "E_a_fetched_animation",
    "J_an_ungrouped_cache_is_cleared_after_the_apply",
    "F_the_editor_helpers",
    "G_a_graph_cannot_redirect_unseen",
    "H_nothing_is_cut_from_the_dialog",
    "I_connect_shows_the_loaded_profile",
)

_DRIVER_BODY = r"""
import json
import os
try:
    sheets()
    guard, actions, tree_mod = mod("nodes.guard"), mod("nodes.actions"), mod("nodes.tree")
    pc2 = mod("core.pc2")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    region = next(r for r in area.regions if r.type == "WINDOW")

    def here():
        return bpy.context.temp_override(window=window, area=area, region=region, space_data=space)

    def chain(name, tools, extra=(), links=()):
        nodes = [node("s%d" % i, "action", {"tool": t}, **v) for i, (t, v) in enumerate(tools)]
        wires = [("s%d.then" % i, "s%d.after" % (i + 1)) for i in range(len(tools) - 1)]
        graph(name, nodes + list(extra), wires + [("s%d.then" % (len(tools) - 1), "Setup.actions"), *links])
        return tree_mod.find_tree(name)

    names = mod("nodes.facts").catalog().facts.tool_names()
    unasked = [n for n in names if not guard.risk(n, actions._annotations(n))]
    wrong = [n for n in unasked if n not in guard.SAFE_TOOLS and not actions._annotations(n).get("readOnlyHint")]
    listed = guard.SAFE_TOOLS | guard.RUNS_CODE | guard.SENDS | guard.CLEARS
    unknown = sorted(listed - set(names))
    asked = [n for n in ("run_python_script", "execute_shell_command", "execute_server_command",
                         "delete_remote_data", "clear_solver", "kill_other_solvers", "set_force_field_settings",
                         "start_remote_server", "export_usd", "populate_example") if n in unasked]
    record("A_every_tool_is_judged", not wrong and not unknown and not asked,
           {"wrong": wrong, "unknown": unknown, "unasked_but_risky": asked})

    code = chain("Code", [("run_python_script", {"code": "bpy.context.scene['ran'] = 1"})])
    everyday = chain("Everyday", [("transfer_data", {}), ("run_simulation", {}), ("fetch_animation", {})])
    plan = actions.prepare(code, confirmed=True)
    space.node_tree = code
    with here():
        opened = bpy.ops.ppf_nodes.run_actions("INVOKE_DEFAULT")
    record("B_the_button_asks_first",
           [a[1] for a in plan.asks] == ["code"] and "ran" in "".join(plan.asks[0][2])
           and opened == {"RUNNING_MODAL"} and actions.status()["state"] == "NONE"
           and "ran" not in bpy.context.scene and not actions.prepare(everyday, confirmed=True).asks,
           {"asks": str(plan.asks), "opened": str(opened), "status": actions.status()})

    shown = plan.key()
    edit("Code", {"op": "set", "id": "s0", "values": {"code": "bpy.context.scene['ran'] = 2"}})
    try:
        with here():
            refused = str(bpy.ops.ppf_nodes.run_actions(shown=shown))
    except RuntimeError as exc:
        refused = str(exc)
    record("C_an_ok_runs_what_was_shown",
           "changed" in refused and actions.status()["state"] == "NONE", {"reply": refused})

    sheet = [node("o", "objects", names="Cloth0"), node("g", "group", name="One")]
    wired = [("o.objects", "g.objects"), ("g.group", "Setup.groups")]
    setup = chain("Set", [("transfer_data", {})], sheet, wired)
    first = [s["kind"] for s in actions.prepare(setup, confirmed=False).steps]
    must("apply_node_graph", name="Set")
    again = [s["kind"] for s in actions.prepare(setup, confirmed=False).steps]
    record("D_an_unapplied_graph_is_applied_first",
           first == ["apply_action", "action"] and again == ["action"], {"before": first, "after": again})

    held, pc2.scene_has_solver_cache = pc2.scene_has_solver_cache, lambda scene: True
    try:
        plan = actions.prepare(everyday, confirmed=True)
        reply = tool("run_node_actions", name="Everyday")
    finally:
        pc2.scene_has_solver_cache = held
    record("E_a_fetched_animation",
           plan.steps[0]["tool"] == "clear_local_animation" and [a[1] for a in plan.asks] == ["delete"]
           and reply.get("status") == "error" and "clear_local_animation" in reply["message"],
           {"steps": [s["tool"] for s in plan.steps], "reply": reply})

    # An object that kept its cache and lost its group, as after Delete Group.
    bpy.ops.mesh.primitive_plane_add(location=(20.0, 0.0, 0.0))
    kept = bpy.context.object
    kept.name = "Kept"
    cache = kept.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
    before = pc2.scene_has_solver_cache(bpy.context.scene)
    again_graph = chain("Again", [("transfer_data", {}), ("run_simulation", {})],
                        [node("ko", "objects", names="Kept"), node("kg", "group", name="Kept")],
                        [("ko.objects", "kg.objects"), ("kg.group", "Setup.groups")])
    steps = [s["tool"] or s["kind"] for s in actions.prepare(again_graph, confirmed=True).steps]
    try:
        actions.prepare(again_graph, confirmed=False)
        refused = ""
    except Exception as exc:
        refused = str(exc)
    must("apply_node_graph", name="Again")
    blocked = pc2.scene_has_solver_cache(bpy.context.scene)
    taken = tool("clear_local_animation")
    record("J_an_ungrouped_cache_is_cleared_after_the_apply",
           not before and steps == ["apply_action", "clear_local_animation", "transfer_data",
                                    "run_simulation"]
           and "clear_local_animation" in refused and blocked
           and taken.get("status") == "success"
           and not pc2.scene_has_solver_cache(bpy.context.scene),
           {"before": before, "steps": steps, "refused": refused, "blocked": blocked, "taken": taken})

    class Menu:
        def __init__(self):
            self.made = []
            self.layout = self

        def operator(self, name, **kwargs):
            row = type("Row", (), {})()
            row.name, row.settings = name, self
            self.made.append(row)
            return row

        def add(self):
            return type("Setting", (), {})()

        def separator(self):
            pass
    menu = Menu()
    mod("nodes.editor").NODE_MT_ppf_common_actions.draw(menu, bpy.context)
    presets = sum(row.name == "node.add_node" for row in menu.made)
    chains = [row.recipe for row in menu.made if row.name == "ppf_nodes.add_actions"]

    graph("Made", [], [])
    edit("Made", {"op": "recipe", "recipe": "transfer_run_fetch"})
    made = tree_mod.find_tree("Made")
    order = [s["tool"] for s in actions.prepare(made, confirmed=False).steps]
    space.node_tree = made
    with here():
        bpy.ops.node.add_node(type=tree_mod.NODE_PREFIX + "action", settings=[{"name": "p_tool", "value": "'export_usd'"}])
    added = made.nodes.active
    edit("Made", {"op": "add", "node": node("c", "connection", server_type="DOCKER")})
    offered = {s.name for s in made.nodes["c"].addable()}
    graph("Pause", [node("w", "wait_action", {"until": "SECONDS"}, seconds=60.0)], [("w.then", "Setup.actions")])
    must("run_node_actions", name="Pause")
    running = actions.status_lines("Pause")
    cancelled = actions.cancel()
    stopped = actions.status_lines("Pause")
    record("F_the_editor_helpers",
           presets == 11 and chains == ["transfer_run_fetch"]
           and order == ["transfer_data", "run_simulation", "fetch_animation"]
           and added.draw_label() == "Export Usd" and "container" in offered and "host" not in offered
           and running[0][1] == "Step 1 of 1: Wait" and cancelled == "" and stopped[0][0] == "PAUSE",
           {"order": order, "label": added.draw_label(), "offered": sorted(offered), "running": running,
            "stopped": stopped})

    editor, review = mod("nodes.editor"), mod("nodes.review")
    ssh_state = mod("models.groups").get_addon_data(bpy.context.scene).ssh_state
    away = chain("Away", [("connect", {}), ("start_remote_server", {})],
                 [node("c", "connection", server_type="LINUX_NATIVE", linux_native_path="/tmp/not_a_solver")],
                 [("c.scene", "Setup.scene")])
    plan = actions.prepare(away, confirmed=True)
    said = [(a[1], " ".join(a[2])) for a in plan.asks if a[1] != "change"]  # D left its graph on the scene
    before = ssh_state.linux_native_path
    space.node_tree = away
    with here():
        pressed = bpy.ops.ppf_nodes.apply("INVOKE_DEFAULT")
    away.auto_apply = True
    mod("nodes.editor")._auto_apply_now()
    must("apply_node_graph", name="Away")
    saved = ssh_state.linux_native_path
    ssh_state.linux_native_path = before
    mod("nodes.editor")._auto_apply_now()
    held = ssh_state.linux_native_path == before
    waits = any("where the solver runs" in text for _icon, text in editor.status(bpy.context.scene, away))
    away.auto_apply = False
    run = actions.Run(away, bpy.context.scene, plan.steps, granted=())
    run._start(plan.steps[0])
    record("G_a_graph_cannot_redirect_unseen",
           [k for k, _ in said] == ["connect", "code", "code"] and all("/tmp/not_a_solver" in t for _, t in said)
           and pressed == {"RUNNING_MODAL"} and saved == "/tmp/not_a_solver" and held and waits
           and run.state == "FAILED" and "where the solver runs" in run.message,
           {"asks": said, "pressed": str(pressed), "saved": saved, "held": held, "waits": waits, "run": run.message})

    import tempfile
    profile = os.path.join(tempfile.mkdtemp(), "c.toml")
    with open(profile, "w") as out:
        out.write('[there]\ntype = "SSH"\nhost = "there.invalid"\nremote_path = "/opt/x"\n')
    loading = chain("Loading", [("load_profile", {"kind": "CONNECTION", "name": "there", "path": profile}),
                                ("connect", {})])
    used = " ".join(actions.prepare(loading, confirmed=True).asks[-1][2])
    record("I_connect_shows_the_loaded_profile",
           all(t in used for t in ("CUSTOM", "there.invalid", "/opt/x")) and ssh_state.host != "there.invalid",
           {"used": used})

    padded = "x='" + "W" * 400 + "';import os;y='" + "W" * 2000 + "'"
    long = chain("Long", [("run_python_script", {"code": padded}), ("run_python_script", {"code": "evil()"})])
    plan = actions.prepare(long, confirmed=True)
    shown = json.loads(review.rows(bpy.context, plan.asks))
    fits = review.fitting(bpy.context, 560)
    labels = [row for block in shown["blocks"] for row in block[2]]
    text = bpy.data.texts.get(shown.get("text", ""))
    record("H_nothing_is_cut_from_the_dialog",
           all(fits(row) for row in labels) and shown["blocks"][0][3] > 0 and "evil()" in "".join(labels)
           and text is not None and padded in text.as_string(),
           {"blocks": [(b[0], len(b[2]), b[3]) for b in shown["blocks"]], "text": shown.get("text")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
