# File: nodes/actions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Runs a graph's action nodes one after another. Each step goes through the
# queue the MCP server uses, so it meets the tool's own checks and leaves the
# undo step the tool leaves. A step starts once what the step before it
# started has ended; a tool that stops work starts at once.

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import bpy  # pyright: ignore

from ..i18n.text import iface_, join

from . import guard
from .graph import GraphError, shown_node

_TICK_S = 0.25
# Quiet readings in a row before work counts as ended: between an upload and
# the build it starts there is a moment with neither under way.
_QUIET_TICKS = 4

# Tools that act on work under way, so waiting for it would defeat them.
STOPS = frozenset({
    "abort_bake", "abort_operation", "abort_pin_deformation_capture", "abort_resolve_intersections",
    "abort_static_deformation_capture", "force_terminate_server", "kill_other_solvers",
    "save_and_quit_simulation", "stop_remote_server", "stop_render_animation", "terminate_simulation",
})

# Steps whose request empties the add-on's error texts, so a text there once
# the work has ended is of this step, even one that reads as an earlier one.
_CONNECTS = frozenset({
    "connect", "connect_ssh", "connect_docker", "connect_linux_native", "connect_mac_native", "connect_win_native",
})
_RUNS = frozenset({"run_simulation", "resume_simulation", "resume_simulation_from"})
_CLEARS_ERRORS = _CONNECTS | _RUNS | {"transfer_data", "update_params"}
# Steps whose work is a command, ended with an exit code.
_COMMANDS = frozenset({"execute_shell_command", "compile_project", "git_pull_remote"})

# The latest run of a graph's actions.
_run = None


def under_way(passes_too: bool = True) -> str:
    """What is running now that a next step would have to wait for, or "".
    A step of the passes itself does not wait for them."""
    from ..core import encode_progress
    from ..core.client import communicator as com
    from ..mcp.decorators import get_handler_registry
    from . import passes

    if encode_progress.is_active():
        return "preparing the scene"
    if com.is_connecting():
        return "connecting"
    if com.is_server_launching():
        return "starting the server"
    if com.busy() or com.start_unanswered or com.frames_arriving() or com.is_server_stopping():
        return com.info.status.value
    if com.is_connected() and (
            com.info.status.in_progress()):
        return com.info.status.value
    jobs = get_handler_registry()["get_modal_job_status"]["func"]({})
    return ", ".join(jobs.get("running_jobs", ())) or _other_job() or (
        "running the passes" if passes_too and passes.running() else "")


def _other_job() -> str:
    """Work the job status does not list, which a next step would be refused
    under or act half way through, or ""."""
    from ..core import stepped
    from ..core.module import get_installing_status
    from ..ui.debug_ops import is_render_anim_running, local_git_pull_result

    if (local_git_pull_result() or {}).get("running"):
        return "pulling the local repository"
    if is_render_anim_running():
        return "rendering the animation"
    if get_installing_status():
        return "installing a library"
    return stepped.refusal()


def _already_done(tool: str, args: dict) -> str:
    """What a step of *tool* would do and is already so, or "".

    A chain that connects runs again on the same connection. While one is up
    the add-on refuses to change the settings it was made with, so the live
    connection is the one the step would make. A step that carries arguments
    of its own asks for something else and goes to its tool. A chain written
    to run again clears first, and on its first run there is nothing to clear."""
    from ..core.client import communicator as com

    if args:
        return ""
    if tool == "clear_local_animation" and _nothing_to_clear():
        return "there is no solved animation to clear"
    if tool == "connect" and com.is_connected():
        return "already connected"
    if tool == "start_remote_server" and com.is_server_running():
        return "the server is already running"
    return ""


def _nothing_to_clear() -> bool:
    """Whether no solved animation is here and none is on its way. The tool's
    own refusal also counts the running actions, which this step is one of."""
    from ..ui.solver import local_animation_blocks_run, solver_writes_refusal

    return not solver_writes_refusal() and not local_animation_blocks_run(bpy.context)


def _outcomes() -> dict:
    """The job endings the add-on keeps, as its own rows (the tools answer with copies)."""
    from ..core.client import communicator as com
    from ..ui.dynamics.job_outcomes import outcomes_on

    return outcomes_on(com.session_id)


def _errors() -> dict:
    """What the add-on holds of earlier failures, as a step starts."""
    from ..core.client import communicator as com
    from ..core.facade import engine
    from ..core.module import get_install_result
    from ..ui.debug_ops import last_render_row, local_git_pull_result

    # A job's ending is kept as the row itself: the next ending is another row,
    # even where it reads the same.
    return {"failures": engine.failures, "error": com.error, "server_error": com.server_error, "start_refusal": com.start_refusal,
            "jobs": _outcomes(), "render": last_render_row(), "install": get_install_result(),
            "command": com.exec_output, "pull": local_git_pull_result()}


def failure(since: dict, tool: str) -> str:
    """What went wrong with the work *tool* started, or ""."""
    from ..core.client import communicator as com
    from ..core.facade import engine
    from ..core.module import get_install_error_message, get_install_result
    from ..core.status import RemoteStatus
    from ..ui.debug_ops import last_render_row, local_git_pull_result
    from . import passes

    # The error line keeps an earlier failure until a request is taken up, so
    # the same words written since the step started are a failure of its own.
    raised = engine.failures != since.get("failures")
    for key, text in (("error", com.error), ("server_error", com.server_error), ("start_refusal", com.start_refusal)):
        cleared = tool in _CLEARS_ERRORS and key != "server_error" or raised and key == "error"
        before = "" if cleared else since.get(key, "")
        if text and text != before:
            return str(text)
    for job, row in _outcomes().items():
        if row.get("level") == "ERROR" and since.get("jobs", {}).get(job) is not row:
            return str(row["message"])
    render = last_render_row()
    if render is not None and render is not since.get("render") and render.get("outcome") == "failed":
        return str(render.get("error") or "the render failed")
    if tool in _COMMANDS:
        output = com.exec_output
        if output is not None and output is not since.get("command") and output.get("exit_code"):
            return _exit_text(output.get("exit_code"), "\n".join(output.get("stderr") or []))
    if tool == "git_pull_local":
        pull = local_git_pull_result()
        if pull is not None and pull is not since.get("pull") and pull.get("exit_code") != 0:
            return pull.get("error") or _exit_text(pull.get("exit_code"), "")
    if tool.startswith("install_") and get_install_result() is False:
        return str(get_install_error_message() or "the installation failed")
    # What the step was for, whatever the texts say.
    if tool == "run_simulation" and (ending := passes.status())["state"] in ("FAILED", "STOPPED"):
        return ending["message"] or "the passes were stopped"
    if tool in _CONNECTS and not com.is_connected():
        return "the connection was not made"
    if tool == "start_remote_server" and not com.is_server_running():
        return "the server did not start"
    if (tool in _RUNS or tool in ("transfer_data", "update_params")) \
            and com.info.status is RemoteStatus.SIMULATION_FAILED:
        return "the simulation failed" if tool in _RUNS else "the build failed"
    return ""


def _exit_text(code, stderr: str) -> str:
    """A failed command, with the last line it wrote to its error stream."""
    last = next((line for line in reversed(stderr.splitlines()) if line.strip()), "")
    return f"the command exited with code {code}" + (f": {last.strip()}" if last else "")


class Plan:
    """The steps a run is to take, and what the button asks about first."""

    def __init__(self, steps: list):
        self.steps = steps
        self.asks: list = []       # (step title, reason, lines)
        self.granted: set = set()  # deletions an Apply step may make

    def key(self) -> str:
        """Equal for two plans that would do, and ask about, the same."""
        return json.dumps([self.steps, sorted(self.granted), self.asks], sort_keys=True, default=str)


def title(tool: str) -> str:
    """The name a tool goes by in the editor."""
    return tool.replace("_", " ").title()


def _annotations(tool: str) -> dict:
    from ..mcp.decorators import get_handler_registry

    info = get_handler_registry().get(tool)
    return info["schema"].get("annotations") or {} if info else {}


_CLEAR_FIRST = ("the scene holds a fetched animation, which run_simulation does not overwrite; "
                "add a clear_local_animation action before it")


def _clear_after_apply(steps: list, setup, scene) -> int | None:
    """Where a clear belongs that only works after the graph is applied, or
    None: the graph groups an object that still holds a solved animation, and
    Clear Local Animation reaches it only once it is grouped."""
    from ..core.pc2 import holds_ungrouped_solver_cache

    applied = next((i for i, step in enumerate(steps) if step["kind"] == "apply_action"), None)
    run = next((i for i, step in enumerate(steps) if step["tool"] == "run_simulation"), None)
    if applied is None or run is None or run < applied \
            or any(step["tool"] in guard.CLEARS for step in steps[applied + 1:run]):
        return None
    names = [row["name"] for group in setup.groups for row in group["objects"]]
    return applied + 1 if holds_ungrouped_solver_cache(scene, names) else None


def prepare(tree, confirmed: bool) -> Plan:
    """What running *tree*'s actions does, or raise GraphError.

    With *confirmed*, the button's way, a fetched animation that would refuse
    the run is cleared first and deletions are listed to be asked about.
    Without it, the way of MCP and scripts, both are refused before any step."""
    from ..core.pc2 import scene_has_solver_cache
    from .service import check, evaluated
    from .tree import scene_nodes

    setup = evaluated(tree, visit=True)
    if setup.errors:
        first = setup.errors[0]
        raise GraphError(first["message"], first["node"], first["socket"])
    if not setup.actions:
        raise GraphError("the graph has no actions: link an Action node to the Solver Output node's Actions input")
    scene = bpy.context.scene
    steps = list(setup.actions)
    plan = Plan(steps)
    output = next(node.name for node in tree.nodes if getattr(node, "type_id", "") == "output")
    at = next((i for i, step in enumerate(steps) if step["tool"] not in STOPS), len(steps))
    other = scene_nodes(scene).tree
    described = bool(setup.groups or setup.scene)
    result = None
    if guard.run_is_blocked(steps) and scene_has_solver_cache(scene):
        if not confirmed:
            raise GraphError(_CLEAR_FIRST)
        steps.insert(at, {"node": output, "kind": "action", "tool": "clear_local_animation", "until": "", "args": {}})
        at += 1
    if described and guard.needs_apply(steps):
        result = check(tree, visit=True)
        if not result["valid"]:
            first = result["errors"][0]
            raise GraphError(first["message"], first["node"], first["socket"])
        if result["changes"]:
            steps.insert(at, {"node": output, "kind": "apply_action", "tool": "", "until": "", "args": {}})
    applies = any(step["kind"] == "apply_action" for step in steps)
    if applies and result is None:
        result = check(tree, visit=True)
    loses = result["loses"] if applies else []
    # A clear step ahead of the Apply leaves it nothing of this kind to delete.
    ahead = next((i for i, step in enumerate(steps) if step["kind"] == "apply_action"), len(steps))
    cleared = any(step["tool"] == "clear_local_animation" for step in steps[:ahead])
    late = _clear_after_apply(steps, setup, scene)
    if late is not None:
        if not confirmed:
            raise GraphError(_CLEAR_FIRST)
        steps.insert(late, {"node": output, "kind": "action", "tool": "clear_local_animation",
                            "until": "", "args": {}})
    if loses and not confirmed and not cleared:
        raise GraphError(f"applying deletes {'; '.join(loses)}; apply the graph and allow that first")
    plan.granted = set(loses)
    connection = _Connection(scene)
    for number, step in enumerate(steps, 1):
        name = join("", [f"{number}. ", iface_(title(step['tool']))])
        if step["kind"] == "apply_action":
            _ask_apply(plan, number, setup, result, loses, other if other != tree else None)
            connection.change(result["connection"])
        elif step["kind"] == "action":
            reason = guard.risk(step["tool"], _annotations(step["tool"]))
            if reason:
                plan.asks.append((name, reason, guard.described(step["args"]) + connection.follow(number, step)))
            if step["tool"] == "apply_node_graph":
                _ask_other_apply(plan, number, step["args"].get("name"), connection)
    return plan


def _ask_other_apply(plan, number, graph_name, connection) -> None:
    """An action that applies a graph is asked about as an Apply step is."""
    from .service import check, evaluated
    from .tree import find_tree, scene_nodes

    tree = find_tree(graph_name or "")
    if tree is None:
        return  # the tool refuses it
    result = check(tree, visit=True)
    holder = scene_nodes(bpy.context.scene).tree
    plan.granted |= set(result["loses"])
    _ask_apply(plan, number, evaluated(tree, visit=True), result, result["loses"], holder if holder != tree else None)
    connection.change(result["connection"])


class _Connection:
    """The connection settings as the steps so far leave them, so a step that
    connects or starts a server shows what it uses."""

    def __init__(self, scene):
        from ..models.groups import get_addon_data

        self.ssh_state = get_addon_data(scene).ssh_state
        self.changed: dict = {}
        self.named = 0  # the number of a step that names its own connection

    def change(self, changes) -> None:
        self.changed.update({change["setting"]: change["to"] for change in changes})

    def follow(self, number: int, step: dict) -> list:
        """Lines to add to what *step* shows."""
        tool, args = step["tool"], step["args"]
        if tool == "set_connection_settings":
            self.changed.update(args.get("settings") or {})
        elif tool.startswith("connect_"):
            self.named = number
        elif tool == "load_profile" and str(args.get("kind", "")).strip().upper() == "CONNECTION":
            return self._profile(args)
        elif tool == "connect" or tool == "start_remote_server" and not self.named:
            self.named = 0
            return self._used()
        elif tool == "start_remote_server":
            return [iface_("uses the connection of step {number}").format(number=self.named)]
        return []

    def _used(self) -> list:
        from .catalog import CONNECTION_READS

        def held(name):
            return self.changed.get(name, getattr(self.ssh_state, name, ""))

        server_type = str(held("server_type")).strip().upper()
        reads = CONNECTION_READS.get(server_type) or sorted({n for row in CONNECTION_READS.values() for n in row})
        return guard.described({"server_type": server_type,
                                **{name: held(name) for name in (*reads, "docker_port")}})

    def _profile(self, args: dict) -> list:
        """The entry a load_profile step reads, from the file it names. The
        settings it writes are what a later connect uses."""
        from ..core.profile import ProfileFileError, apply_profile, load_profiles

        path = os.path.expanduser(bpy.path.abspath(args.get("path") or self.ssh_state.profile_path))
        try:
            entry = load_profiles(path).get(args.get("name", ""))
        except ProfileFileError as exc:
            return guard.described({"profile": exc})
        if not isinstance(entry, dict):
            return guard.described({"profile": f"no entry of that name in {path}"})
        written = SimpleNamespace()
        if apply_profile(entry, written):
            self.changed.update(vars(written))
        return guard.described({"file": path, **entry})


def _ask_apply(plan, number, setup, result, loses, other) -> None:
    """An Apply step is asked about when it deletes, takes the scene from
    another graph, or writes a force field script."""
    if not result["changes"]:
        return
    name = join("", [f"{number}. ", iface_("Apply Graph")])
    if loses:
        plan.asks.append((name, "delete", [iface_("Deletes {item}").format(item=item) for item in loses]))
    if other is not None:
        plan.asks.append((name, "change", [guard.printable(iface_("Takes this scene from the graph '{name}'").format(name=other.name))]))
    redirect = guard.redirect_lines(result["connection"])
    if redirect:
        plan.asks.append((name, "connect", redirect))
        plan.granted |= _connection_grants(result["connection"])
    script = _script_of(setup)
    if script:
        plan.asks.append((name, "code", guard.described(script)))
        plan.granted |= _script_grants(setup)


def _script_of(setup) -> dict:
    """The force field script an apply of *setup* writes or chooses, as text."""
    force = setup.scene.get("force_field", {})
    script = {k: force[k] for k in ("script_source", "script_text") if force.get(k)}
    if setup.scene.get("force_script"):
        script["script_source"] = setup.scene["force_script"]
    chosen = bpy.data.texts.get(script.get("script_text", ""))
    if chosen is not None and "script_source" not in script:
        script["script"] = chosen.as_string()
    return script


def _script_grants(setup) -> set:
    script = _script_of(setup)
    return {"script " + json.dumps(script, sort_keys=True, default=str)} if script else set()


_OTHER_SCRIPT = ("applying writes a force field script other than the one confirmed; press Run Actions again "
                 "to confirm it, or press Apply")


def _interaction(tool: str) -> str:
    """The unfinished interaction of the user that *tool* would be refused
    under, named to wait for, or ""."""
    from ..mcp.undo_steps import JOB, NO_STEP_WAITS, is_classified, operator_pushes_undo, user_operator_running

    if not is_classified(tool):
        return ""  # the call refuses it
    if tool not in JOB and tool not in NO_STEP_WAITS and not operator_pushes_undo(tool):
        return ""
    running_now = user_operator_running()
    return f"{running_now} to be confirmed or canceled" if running_now else ""


def _connection_grants(changes: list) -> set:
    """The connection changes an Apply step may make, once confirmed."""
    if not guard.redirect_lines(changes):
        return set()
    return {f"connection {change['setting']}={change['to']}" for change in changes}


class Steps:
    """Calls the tools of *steps* in turn, each once the work of the one before
    it has ended well."""

    def __init__(self, scene, steps):
        self.scene_uid, self.steps = scene.session_uid, steps
        self.tool = ""         # of the latest step that called one
        self.simulating = False  # a run this one started or saw, not known to have ended
        self.at, self.state, self.message = 0, "RUNNING", ""
        self.done: list = []
        self.task = None
        self.quiet = 0
        self.since = time.monotonic()
        self.waiting = ""
        self.before: dict = {}

    def at_work(self) -> bool:
        """Whether the call of a step is at work now."""
        from ..mcp.task_system import mcp_task_running

        return self.task is not None and mcp_task_running(self.task)

    def busy(self) -> str:
        """The work the next step waits for, or ""."""
        return under_way()

    def gone(self) -> str:
        """Why no further step can be taken, or ""."""
        return "" if bpy.context.scene.session_uid == self.scene_uid else "another scene was opened"

    def went_wrong(self) -> str:
        """What failed in the work of the step before, now that it has ended, or ""."""
        return failure(self.before, self.tool)

    def call(self, step):
        """``(tool, arguments)`` of *step*, or None where it failed instead."""
        return step["tool"], step["args"]

    def end(self, state, message="", keep_work=False):
        """*keep_work* leaves what the step under way started: an encode of its
        own goes on to be sent. Without it the step's call is cancelled."""
        from ..mcp.task_system import cancel_mcp_task, drop_mcp_task

        if self.task is not None:
            (drop_mcp_task if keep_work else cancel_mcp_task)(self.task)
            self.task = None
        self.state, self.message, self.waiting = state, message, ""

    def failed_step(self) -> dict:
        # After the last step, what failed is that step's work.
        return self.steps[min(self.at, len(self.steps) - 1)]

    def fail(self, message):
        self.end("FAILED", message)

    # -- One turn ----------------------------------------------------------------

    def tick(self) -> None:
        from ..core.client import communicator as com
        from ..core.status import RemoteStatus

        # The answer of a step is read first: the step itself may have opened
        # another scene, which the steps after it then act in.
        if self.task is not None:
            self._collect()
            if self.task is not None and (reason := self.gone()):
                self.fail(reason)
            return
        if reason := self.gone():
            self.fail(reason)
            return
        if com.info.status in (RemoteStatus.SIMULATION_IN_PROGRESS, RemoteStatus.SAVING_IN_PROGRESS):
            self.simulating = True
        # The work a step started has to end well before the next one starts.
        at_end = self.at >= len(self.steps)
        step = None if at_end else self.steps[self.at]
        now_at_once = step is not None and (
            step["tool"] in STOPS or step["kind"] == "wait_action" and step["until"] == "SECONDS")
        if not now_at_once:
            self.waiting = self.busy()
            self.quiet = 0 if self.waiting else self.quiet + 1
            if self.waiting and step is not None and step["kind"] == "wait_action" \
                    and 0.0 < step["args"].get("timeout", 0.0) < time.monotonic() - self.since:
                self.fail(f"still {self.waiting} after {step['args']['timeout']:g} s")
                return
            if self.quiet < _QUIET_TICKS:
                return
            wrong = self.went_wrong() if self.before else ""
            if wrong:
                self.at = max(0, self.at - 1)
                self.fail(wrong)
                return
        if at_end:
            self.end("FINISHED")
            return
        if step["kind"] == "wait_action":
            self._wait(step)
            return
        if step["tool"] not in STOPS and (blocked := _interaction(step["tool"] or "apply_node_graph")):
            # The tool refuses under an unfinished edit of the user, such as a
            # node being dragged, which ends by itself.
            self.waiting = blocked
            return
        self.before = _errors()
        self._start(step)

    def _wait(self, step):
        if step["until"] == "SECONDS":
            left = step["args"].get("seconds", 1.0) - (time.monotonic() - self.since)
            self.waiting = f"{max(left, 0):.0f} s left"
            if left > 0:
                return
        elif step["until"] == "RUN_FINISHED":
            from ..core.client import communicator as com
            from ..core.status import RemoteStatus

            if com.info.status is RemoteStatus.SIMULATION_FAILED:
                self.fail(com.server_error or "the simulation failed")
                return
            if self.simulating and not (com.is_connected() and com.is_server_running()):
                self.fail("the connection to the server was lost, so whether the run finished is not known")
                return
            self.simulating = False
        self._next({"node": step["node"], "tool": "wait"})

    def _next(self, row):
        self.done.append(row)
        self.at += 1
        self.quiet = 0
        self.since = time.monotonic()

    def _start(self, step):
        from ..mcp.task_system import post_mcp_task

        call = self.call(step)
        if call is None:
            return
        tool, args = call
        if done := _already_done(tool, args):
            # No work was started, so there is nothing to judge afterwards.
            self.before = {}
            self._next({"node": step["node"], "tool": tool,
                        "result": {"status": "success", "message": done}})
            return
        self.waiting = self.tool = tool
        if tool in _RUNS:
            self.simulating = True
        elif tool == "terminate_simulation":
            self.simulating = False
        self.task = post_mcp_task(tool, args, local=True)

    def _collect(self):
        from ..mcp.task_system import try_get_mcp_result

        try:
            ready, result = try_get_mcp_result(self.task)
        except Exception as exc:  # noqa: BLE001 - the queue was stopped
            self.task = None
            self.fail(str(exc))
            return
        if not ready:
            return
        self.task = None
        if result.get("status") == "error":
            self.fail(result.get("message", "failed"))
            return
        step = self.steps[self.at]
        if step["tool"] == "populate_example":
            self.scene_uid = bpy.context.scene.session_uid
        self._next({"node": step["node"], "tool": step["tool"] or "apply", "result": result})


class Run(Steps):
    """The run of a graph's actions."""

    def __init__(self, tree, scene, steps, granted=()):
        super().__init__(scene, steps)
        self.granted = set(granted)
        self.tree_uid, self._tree_name = tree.session_uid, tree.name

    @property
    def tree_name(self) -> str:
        """The graph's name now, or the last one it had where it is gone."""
        from .tree import tree_of

        tree = tree_of(self.tree_uid)
        if tree is not None:
            self._tree_name = tree.name
        return self._tree_name

    def status(self) -> dict:
        step = self.steps[self.at] if self.at < len(self.steps) else None
        return {
            "graph": self.tree_name, "state": self.state, "message": self.message,
            "step": self.at, "step_count": len(self.steps),
            "current": {"node": step["node"], "tool": step["tool"] or step["kind"]} if step else None,
            "waiting_for": self.waiting, "done": list(self.done),
        }

    def gone(self) -> str:
        from .tree import tree_of

        return super().gone() or (
            "" if tree_of(self.tree_uid) is not None else f"the graph '{self.tree_name}' was deleted")

    def fail(self, message):
        from .tree import reports, tree_of

        step = self.failed_step()
        super().fail(str(GraphError(message, step["node"])))
        tree = tree_of(self.tree_uid)
        if tree is not None:
            reports[tree.session_uid] = {shown_node(step["node"]): [message]}

    def call(self, step):
        if step["kind"] == "apply_action":
            tool, args = "apply_node_graph", {"name": self.tree_name}
            loses, connects, script = self._would(self.tree_name)
            if not connects <= self.granted:
                self.fail("applying changes where the solver runs; press Run Actions again to confirm it, "
                          "or press Apply")
                return None
            if not script <= self.granted:
                self.fail(_OTHER_SCRIPT)
                return None
            if loses:
                if not loses <= self.granted:
                    self.fail(f"applying deletes {'; '.join(sorted(loses - self.granted))}; "
                              "press Run Actions again to confirm it, or press Apply")
                    return None
                args["allow_cache_loss"] = True
        else:
            tool, args = step["tool"], {k: v for k, v in step["args"].items() if v is not None}
            if tool == "apply_node_graph":
                _, connects, script = self._would(args.get("name", ""))
                if not connects <= self.granted:
                    self.fail("applying changes where the solver runs; press Run Actions again to confirm it, "
                              "or press Apply")
                    return None
                if not script <= self.granted:
                    self.fail(_OTHER_SCRIPT)
                    return None
        try:
            args = {k: _group_uuid(v) if k == "group_uuid" else [_group_uuid(i) for i in v] if k == "group_uuids" else v
                    for k, v in args.items()}
        except GraphError as exc:
            self.fail(exc.message)
            return None
        return tool, args

    def _would(self, graph_name) -> tuple:
        """What applying that graph now deletes, the connection changes it
        makes, and the force field script it writes."""
        from .service import check, evaluated
        from .tree import find_tree

        tree = find_tree(graph_name)
        if tree is None:
            return set(), set(), set()
        result = check(tree, visit=True)
        script = _script_grants(evaluated(tree, visit=True)) if result["changes"] else set()
        return set(result["loses"]), _connection_grants(result["connection"]), script


def _group_uuid(given):
    """An action names a group by its name, or by its uuid."""
    from ..models.groups import get_active_group_by_uuid, iterate_active_object_groups

    scene = bpy.context.scene
    if get_active_group_by_uuid(scene, given) is not None:
        return given
    found = [g.uuid for g in iterate_active_object_groups(scene) if g.name == given]
    if len(found) != 1:
        raise GraphError(f"{'no group is' if not found else 'several groups are'} named '{given}'")
    return found[0]


def start(tree, plan: Plan | None = None) -> dict:
    """Run *tree*'s actions. *plan* is the one the user confirmed."""
    global _run
    from .tree import reports

    if _run is not None and _run.state == "RUNNING":
        raise GraphError(f"the actions of '{_run.tree_name}' are still running")
    if plan is None:
        plan = prepare(tree, confirmed=False)
    reports.pop(tree.session_uid, None)  # what an earlier run marked
    _run = Run(tree, bpy.context.scene, plan.steps, plan.granted)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.0, persistent=True)
    return _run.status()


def stop() -> dict:
    """Start no further step. What a step already started goes on."""
    if _run is None:
        raise GraphError("no actions have run")
    if _run.state == "RUNNING":
        _run.end("STOPPED", keep_work=True)
    return _run.status()


def status() -> dict:
    return _run.status() if _run is not None else {"graph": None, "state": "NONE"}


def cancel() -> str:
    """Stop the run and the work under way. Returns the abort tool it called,
    or "" when ending the run was enough."""
    from ..core import encode_progress
    from . import passes

    encoding = encode_progress.is_active()
    if running():
        _run.end("STOPPED")  # cancels the step's call, which stops an encode of its own
    else:
        stop()
    if passes.running():
        return passes.stop()
    return stop_work(encoding)


def stop_work(encoding: bool) -> str:
    """Stop the work under way that no call waits for any more. *encoding*: an
    encode was running, which its cancelled call stops. Returns the tool it
    called, or ""."""
    from ..core.client import communicator as com
    from ..core.status import RemoteStatus
    from ..mcp.decorators import get_handler_registry

    registry = get_handler_registry()
    jobs = registry["get_modal_job_status"]["func"]({}).get("running_jobs", ())
    tools = {"bake": "abort_bake", "static_deformation_capture": "abort_static_deformation_capture",
             "pin_deformation_capture": "abort_pin_deformation_capture",
             "resolve_intersections": "abort_resolve_intersections"}
    if jobs:
        tool = tools[jobs[0]]
    elif com.is_connecting():
        tool = "disconnect"  # cancels the attempt
    elif com.is_server_launching():
        tool = "stop_remote_server"  # cancels the start
    elif com.info.status is RemoteStatus.SIMULATION_IN_PROGRESS:
        tool = "terminate_simulation"
    elif not encoding and (com.busy() or com.info.status.in_progress()):
        tool = "abort_operation"
    else:
        return ""
    result = registry[tool]["func"]({})
    if result.get("status") == "error":
        raise GraphError(result.get("message", "failed"))
    return tool


def step_refusal() -> str:
    """Why a graph's run forbids an edit or a solver request now, or "": it is
    between two steps, or waiting out what one started. A step's own call may
    go through whatever operators its tool is made of, while it is at work. A
    call still queued, or answered and not yet collected, is between steps: a
    button can be clicked then."""
    from ..i18n.text import iface_

    if not running() or _run.at_work():
        return ""
    return iface_("The actions of a node graph are running")


def in_step(tool: str) -> bool:
    """Whether the step under way of a graph's run called *tool*."""
    return running() and _run.at_work() and _run.tool == tool


def running_node(tree_name: str) -> str:
    """The node of the step under way in *tree_name*'s run, or ""."""
    if not running() or not _runs(tree_name) or _run.at >= len(_run.steps):
        return ""
    return shown_node(_run.steps[_run.at]["node"])


def failed_node(tree_name: str) -> str:
    """The node of the step *tree_name*'s run failed at, or ""."""
    if _run is None or _run.state != "FAILED" or not _runs(tree_name) or _run.at >= len(_run.steps):
        return ""
    return shown_node(_run.steps[_run.at]["node"])


def _runs(tree_name: str) -> bool:
    """Whether the latest run is of the graph now named *tree_name*. A graph
    made under the name of a deleted one is another."""
    from .tree import find_tree

    if _run is None or _run.tree_name != tree_name:
        return False
    tree = find_tree(tree_name)
    return tree is None or tree.session_uid == _run.tree_uid


# Steps that only start work: their reply says "initiated", and what became of
# it is the run's own state.
_STARTS = guard.SAFE_TOOLS - {"check_start_pose"}
_STEP_LINES, _RUN_LINES = 6, 24


def _value_text(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key}={_value_text(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return ", ".join(_value_text(item) for item in value)
    return f"{value:g}" if isinstance(value, float) else str(value)


def _reply_lines(reply: dict) -> list:
    """What a tool answered, as lines: its message, or else its values with
    one line for each entry of a list."""
    if reply.get("message"):
        return [str(reply["message"])]
    lines = []
    for key, value in reply.items():
        if key == "status" or value in ([], {}, ""):
            continue
        if isinstance(value, list) and isinstance(value[0], (dict, list)):
            lines.append(f"{key}: {len(value)}")
            lines += [f"    {_value_text(item)}" for item in value]
        else:
            lines.append(f"{key}: {_value_text(value)}")
    return lines


def _reported(state: dict) -> list:
    """``(step number, row)`` of the steps of a run that answered something."""
    return [(number, row) for number, row in enumerate(state["done"], 1)
            if row["tool"] not in _STARTS and row["tool"] not in ("wait", "apply") and "result" in row]


def has_results(tree_name: str) -> bool:
    return _runs(tree_name) and bool(_reported(status()))


def results_text() -> str:
    """Every reply of the latest run, in full."""
    return json.dumps([{"step": number, "tool": row["tool"], "node": row["node"], "result": row["result"]}
                       for number, row in _reported(status())], indent=2, default=str)


def _result_rows(state: dict) -> list:
    rows = []
    for number, row in _reported(state):
        lines = _reply_lines(row["result"]) or ["-"]
        head = join("", [f"{number}. ", iface_(title(row['tool']))])
        shown = [guard.printable(line[:200]) for line in lines[:_STEP_LINES]]
        rows += [("INFO", head), *(("NONE", line) for line in shown)]
        if len(lines) > _STEP_LINES:
            rows.append(("NONE", "..."))
    # The latest steps, where there are too many.
    return rows[-_RUN_LINES:]


def _warnings_of(state: dict) -> list:
    """What the steps of a run warned of: a tool's lines, and an Apply's
    warnings that are no node's."""
    said = []
    for row in state["done"]:
        for warning in (row.get("result") or {}).get("warnings", ()):
            if isinstance(warning, str):
                said.append(warning)
            elif not warning["node"]:
                said.append(warning["message"])
    return list(dict.fromkeys(said))


def status_lines(tree_name: str) -> list:
    """The run of *tree_name* as (icon, text) rows for the editor."""
    state = status()
    if not _runs(tree_name):
        return []
    count, step = state["step_count"], min(state["step"] + 1, state["step_count"])
    current = state["current"]
    labels = {"apply_action": "Apply Graph", "wait_action": "Wait"}
    name = "" if current is None else iface_(labels.get(current["tool"]) or title(current["tool"]))
    if state["state"] == "RUNNING" and current is not None:
        rows = [("PLAY", iface_("Step {step} of {count}: {name}").format(step=step, count=count, name=name))]
        if state["waiting_for"]:
            rows.append(("TIME", state["waiting_for"]))
    elif state["state"] == "FAILED":
        rows = [("ERROR", iface_("Failed at step {step} of {count}").format(step=step, count=count)),
                ("NONE", state["message"])]
    elif state["state"] == "STOPPED":
        rows = [("PAUSE", iface_("Stopped after {done} of {count} steps").format(done=len(state["done"]), count=count))]
    else:
        rows = [("CHECKMARK", iface_("Finished {done} of {count} steps").format(done=len(state["done"]), count=count))]
    rows.extend(("INFO", guard.printable(line)) for line in _warnings_of(state))
    rows.extend(_result_rows(state))
    return rows


def running() -> bool:
    return _run is not None and _run.state == "RUNNING"


def _tick():
    if not running():
        return None
    try:
        _run.tick()
    except Exception as exc:  # noqa: BLE001 - a timer that raises is dropped with the run left RUNNING
        from ..core.timer_failures import report_timer_failure

        report_timer_failure("running a graph's actions", exc, repeating=False)
        _run.end("FAILED", f"{type(exc).__name__}: {exc}")
    from ..core.utils import redraw_all_windows

    redraw_all_windows("NODE_EDITOR")
    return _TICK_S if running() else None


def forget_run() -> None:
    global _run
    if _run is not None and _run.state == "RUNNING":
        _run.end("STOPPED")
    _run = None


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    forget_run()
