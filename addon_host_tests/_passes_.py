# File: addon_host_tests/_passes_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The steps of Run with several passes (nodes/passes.py) on a fake run: their order and
# budget, Stop in the middle, a failure, and another scene. The rig solves for
# real (bl_refine_shells).
#
#   python -m pytest addon_host_tests/_passes_.py

from __future__ import annotations

import ast
import enum
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"
PKG = "ppf_passes_host"


class Status(enum.Enum):
    READY = 0
    SIMULATION_IN_PROGRESS = 1
    SAVING_IN_PROGRESS = 2
    SIMULATION_FAILED = 3


class World:
    """What the passes see of the add-on: a queue that answers at once, and a
    solver that runs until the test ends the run."""

    def __init__(self):
        self.calls, self.answers, self.busy, self.wrong = [], {}, "", ""
        self.fetched, self.cancelled = 4, 0
        self.refined, self.animated, self.wanted = [], False, [1]
        self.lost = ""
        self.at_work = set()
        self.shells = {"id-a": SimpleNamespace(name="A")}
        self.com = SimpleNamespace(
            info=SimpleNamespace(status=Status.READY), server_error="",
            is_connected=lambda: True, is_server_running=lambda: True)

    def at(self, task):
        """Whether the call *task* is at work, not queued or answered."""
        return task in self.at_work

    def post(self, tool, args, local=False):
        self.calls.append((tool, args))
        if tool == "run_simulation":
            self.busy, self.com.info.status = "simulating", Status.SIMULATION_IN_PROGRESS
        return tool

    def result(self, tool):
        given = {"status": "success"}
        if tool == "refine_shells":
            given.update(triangles=128)
        return True, self.answers.get(tool, given)

    def solved(self):
        self.busy, self.com.info.status = "", Status.READY

    def cancel(self, _task):
        self.cancelled += 1


@pytest.fixture
def played(monkeypatch):
    world = World()
    scene = SimpleNamespace(session_uid=1)
    timers = SimpleNamespace(is_registered=lambda _f: True)

    def module(name, **values):
        made = ModuleType(name)
        made.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, made)
        return made

    module("bpy", context=SimpleNamespace(scene=scene), app=SimpleNamespace(timers=timers))
    for name in ("", ".core", ".i18n", ".models", ".mcp", ".mesh_ops", ".ui", ".nodes"):
        module(PKG + name).__path__ = []
    refine_ops = module(
        PKG + ".mesh_ops.refine_ops", shells=lambda _s: [(None, None, 1)], wanted=lambda _s: world.wanted, refusal=lambda _s: "",
        held=lambda _s: world.refined, refined=lambda _o: world.refined, lost_start_refusal=lambda _o: world.lost, check=lambda _s, _o: None, MOST_INCREASE=1000.0)
    sys.modules[PKG + ".mesh_ops"].refine_ops = refine_ops
    sys.modules[PKG + ".core"].encode_progress = module(PKG + ".core.encode_progress", is_active=lambda: False)
    module(PKG + ".core.client", communicator=world.com)
    module(PKG + ".core.status", RemoteStatus=Status)
    module(PKG + ".core.utils", redraw_all_areas=lambda _c: None)
    module(PKG + ".core.uuid_registry", get_object_by_uuid=world.shells.get, get_object_uuid=lambda _o: "id-a")
    module(PKG + ".i18n.text", iface_=lambda text: text,
           join=lambda separator, parts: separator.join(parts))
    module(PKG + ".ui.solver", local_animation_blocks_run=lambda _c: world.animated,
           solver_writes_refusal=lambda: "")
    module(PKG + ".models.groups", get_addon_data=lambda _s: SimpleNamespace(state=SimpleNamespace(
        frame_count=5, convert_fetched_frames_to_list=lambda: list(range(world.fetched)))))
    module(PKG + ".nodes.graph", GraphError=ValueError, shown_node=str)
    module(PKG + ".mcp.task_system", post_mcp_task=world.post, try_get_mcp_result=world.result,
           cancel_mcp_task=world.cancel, drop_mcp_task=world.cancel,
           mcp_task_running=world.at)
    for name in ("guard", "actions", "passes"):
        spec = importlib.util.spec_from_file_location(f"{PKG}.nodes.{name}", NODES / f"{name}.py")
        made = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, made)
        setattr(sys.modules[PKG + ".nodes"], name, made)
        spec.loader.exec_module(made)
    actions = sys.modules[PKG + ".nodes.actions"]
    monkeypatch.setattr(actions, "under_way", lambda passes_too=True: world.busy)
    monkeypatch.setattr(actions, "failure", lambda _before, _tool: world.wrong)
    monkeypatch.setattr(actions, "_errors", lambda: {"shown": ""})
    monkeypatch.setattr(actions, "_interaction", lambda _tool: "")
    monkeypatch.setattr(actions, "stop_work", lambda _encoding: "terminate_simulation" if world.busy else "")
    world.passes, world.scene = sys.modules[PKG + ".nodes.passes"], scene
    return world


def turn(world, until=lambda now: False, count=200):
    """Timer ticks until the passes end or *until* the status says so. A string
    waits for that work to be under way."""
    if isinstance(until, str):
        until = lambda now, work=until: world.busy == work and now["doing"] == "wait"  # noqa: E731
    for _ in range(count):
        now = world.passes.status()
        if now["state"] != "RUNNING" or until(now):
            break
        world.passes._tick()
    return world.passes.status()


def test_each_pass_runs_and_refines_within_equal_factors(played):
    played.passes.start(played.scene, 3, 4.0)
    shown = []
    for _ in range(3):
        now = turn(played, "simulating")
        shown.append((now["pass"], now["passes"], now["state"]))
        played.solved()
        played.passes._tick()
    now = turn(played)
    assert now["state"] == "FINISHED" and shown == [(k, 3, "RUNNING") for k in (1, 2, 3)]
    one = ["transfer_data", "run_simulation", "fetch_animation"]
    assert [tool for tool, _ in played.calls] == (one + ["refine_shells"]) * 2 + one
    asked = [args for tool, args in played.calls if tool == "refine_shells"]
    assert [args["max_increase"] for args in asked] == pytest.approx([2.0, 4.0])
    assert all(args["object_names"] == ["A"] for args in asked)
    assert now["triangles"] == [128, 128]


def test_it_starts_from_the_original_meshes_without_asking(played):
    played.refined, played.animated = [played.shells["id-a"]], True
    played.passes.start(played.scene, 2, 3.0)
    turn(played, "simulating")
    assert [tool for tool, _ in played.calls] == [
        "clear_local_animation", "restore_original_meshes", "transfer_data", "run_simulation"]


def test_what_no_pass_could_do_is_refused_before_the_first(played, monkeypatch):
    def refused(_scene, _objects):
        raise ValueError("The pin 'Collar' of 'Shirt' has a captured deformation")

    monkeypatch.setattr(sys.modules[PKG + ".mesh_ops.refine_ops"], "check", refused)
    with pytest.raises(ValueError, match="^The pin 'Collar'"):
        played.passes.start(played.scene, 2, 3.0)
    assert played.calls == [] and played.passes.status()["state"] == "NONE"


def test_passes_that_would_take_a_start_back_are_refused(played):
    played.lost = "'A' was given another start after it was refined"
    with pytest.raises(ValueError, match="another start"):
        played.passes.start(played.scene, 2, 3.0)
    assert played.calls == []


def test_passes_need_cloth_that_is_refined(played):
    played.wanted = []
    with pytest.raises(ValueError, match="Turn it on in the list"):
        played.passes.start(played.scene, 2, 3.0)
    assert not played.calls


def test_an_animation_that_is_not_of_a_refined_mesh_is_not_cleared(played):
    played.animated = True
    with pytest.raises(ValueError, match="solved animation"):
        played.passes.start(played.scene, 2, 3.0)
    assert played.calls == []


def test_no_shell_is_refused_before_anything_starts(played, monkeypatch):
    monkeypatch.setattr(sys.modules[PKG + ".mesh_ops.refine_ops"], "shells", lambda _s: [])
    with pytest.raises(ValueError, match="needs cloth"):
        played.passes.start(played.scene, 2, 3.0)
    assert played.calls == []


def test_a_plain_run_forgets_how_the_passes_ended(played):
    played.passes.start(played.scene, 2, 3.0)
    played.passes.forget_ended()
    assert played.passes.running()
    played.passes.abandon()
    played.passes.forget_ended()
    assert played.passes.status()["state"] == "NONE"


def test_stop_in_the_middle_starts_nothing_more(played):
    played.passes.start(played.scene, 3, 3.0)
    assert turn(played, "simulating")["pass"] == 1
    with pytest.raises(ValueError, match="passes are running"):
        played.passes.start(played.scene, 2, 3.0)
    assert played.passes.stop() == "terminate_simulation"
    played.solved()
    calls = list(played.calls)
    assert played.passes._tick() is None and turn(played)["state"] == "STOPPED"
    assert played.calls == calls and played.passes.stop() == ""


def test_stop_cancels_the_step_that_has_not_answered(played, monkeypatch):
    monkeypatch.setattr(sys.modules[PKG + ".mcp.task_system"], "try_get_mcp_result", lambda _t: (False, None))
    played.passes.start(played.scene, 2, 3.0)
    turn(played, lambda now: now["doing"] == "transfer_data" and bool(played.calls))
    played.passes.stop()
    assert played.cancelled == 1


@pytest.mark.parametrize("breaks, says", [
    (lambda w: w.answers.update(refine_shells={"status": "error", "message": "no"}), "Pass 1 of 2: no"),
    (lambda w: setattr(w, "fetched", 2), "Pass 1 of 2: the run ended before its last frame"),
    (lambda w: w.shells.clear(), "Pass 1 of 2: a shell was deleted"),
    (lambda w: setattr(w, "wrong", "server gone"), "Pass 1 of 2: server gone"),
    (lambda w: setattr(w.scene, "session_uid", 2), "Pass 1 of 2: another scene was opened"),
    (lambda w: setattr(w.com.info, "status", Status.SIMULATION_FAILED), "Pass 1 of 2: the simulation failed"),
    (lambda w: setattr(w.com, "is_connected", lambda: False), "Pass 1 of 2: the connection to the server was lost"),
])
def test_a_failure_names_its_pass_and_stops_the_rest(played, breaks, says):
    played.passes.start(played.scene, 2, 3.0)
    turn(played, "simulating")
    played.solved()
    breaks(played)
    now = turn(played)
    assert now["state"] == "FAILED" and now["message"].startswith(says)
    assert [tool for tool, _ in played.calls].count("transfer_data") == 1


def test_the_number_of_passes_is_bounded(played):
    for count in (0, 1, played.passes.MOST_PASSES + 1):
        with pytest.raises(ValueError, match="passes must be"):
            played.passes.start(played.scene, count, 3.0)


def test_the_length_of_the_run_is_the_one_it_started_with(played, monkeypatch):
    state = SimpleNamespace(frame_count=5, convert_fetched_frames_to_list=lambda: list(range(4)))
    monkeypatch.setattr(sys.modules[PKG + ".nodes.passes"], "get_addon_data", lambda _s: SimpleNamespace(state=state))
    played.passes.start(played.scene, 2, 3.0)
    turn(played, "simulating")
    state.frame_count = 100  # the panel's Frame Count, edited while it solves
    played.solved()
    turn(played, lambda now: now["pass"] == 2)
    assert played.passes.status()["state"] == "RUNNING"


def test_the_passes_keep_the_solver_between_their_steps(played):
    step_refusal = played.passes.step_refusal
    assert step_refusal() == ""
    played.passes.start(played.scene, 2, 3.0)
    assert step_refusal("run_simulation") == "The passes are running"
    turn(played, lambda now: bool(played.calls) and played.passes._run.task == "transfer_data", count=50)
    # Still queued, its call lets nothing in.
    assert step_refusal("transfer_data") == "The passes are running"
    played.at_work = {"transfer_data"}
    assert step_refusal("transfer_data") == "" and step_refusal("run_simulation") and step_refusal()
    played.passes.abandon()
    assert step_refusal() == ""


ADDON = NODES.parent


def _functions(path):
    """``{(class, function): source}`` of every method in *path*."""
    text = path.read_text(encoding="utf-8")
    return {(c.name, f.name): ast.get_source_segment(text, f)
            for c in ast.parse(text).body if isinstance(c, ast.ClassDef)
            for f in c.body if isinstance(f, ast.FunctionDef)}


def test_every_run_and_resume_forgets_how_the_passes_ended():
    """A method that asks the server for a run is one, or is called by one, of
    a class that forgets the passes' ending and is refused between their steps."""
    asks = ("com.run(context", "com.resume(context")
    sources = [p for p in ADDON.rglob("*.py")
               if "debug" not in p.parts and any(a in p.read_text(encoding="utf-8") for a in asks)]
    askers = []
    for path in sources:
        methods = _functions(path)
        for cls in (c for (c, _), body in methods.items() if any(a in body for a in asks)):
            whole = "".join(v for (c, _f), v in methods.items() if c == cls)
            assert "passes.forget_ended()" in whole, cls
            assert "_poll_passes(cls" in methods[cls, "poll"], cls
            askers.append(cls)
    assert len(askers) >= 4


def test_every_bake_makes_the_refined_mesh_final():
    """A bake writes the solved shape and takes the object out of its group, in
    three places, and each lets the original mesh go once that has worked."""
    text = (NODES.parent / "ui" / "dynamics" / "bake_ops.py").read_text(encoding="utf-8")
    assert text.count("cleanup_group_references_for_object") >= 3
    after = [text[at - 400:at] for at in range(len(text)) if text.startswith("make_final(obj)", at)]
    assert len(after) == 3
    assert sum("_write_pose(obj, " in part for part in after) == 2
    assert sum('entry["frames_done"] > 0' in part for part in after) == 1


def test_a_graphs_run_keeps_the_solver_between_its_steps(played):
    actions = sys.modules[PKG + ".nodes.actions"]
    run = actions.Steps(played.scene, [{"node": "", "kind": "action", "tool": "transfer_data", "until": "", "args": {}}])
    refused = "The actions of a node graph are running"
    assert played.passes.step_refusal("transfer_data") == ""
    actions._run = run
    # Between two steps nothing may edit or ask the solver, whatever the tool.
    assert played.passes.step_refusal() == refused and played.passes.step_refusal("transfer_data") == refused
    # Its call still queued, or answered and not collected: a click can come.
    run.task = "posted"
    assert played.passes.step_refusal() == refused
    # At work, it goes through the operators its tool is made of.
    played.at_work = {"posted"}
    assert played.passes.step_refusal() == played.passes.step_refusal("transfer_data") == ""
    run.task = None
    # Passes a step started allow their own steps, and nothing else.
    played.passes._run = played.passes.Passes(played.scene, played.passes._steps(2, 2.0), [])
    played.passes._run.task, played.passes._run.tool = "posted", "transfer_data"
    played.at_work = set()
    assert played.passes.step_refusal("transfer_data") == "The passes are running"
    played.at_work = {"posted"}
    assert played.passes.step_refusal("transfer_data") == ""
    assert played.passes.step_refusal("run_simulation") == "The passes are running"
    run.state = played.passes._run.state = "FINISHED"
    assert played.passes.step_refusal() == ""


def test_only_a_capture_jobs_own_start_asks_past_the_passes():
    """A poll or a tool that asks ``capture_refusal`` for a capture would let
    it start between the steps of the passes or of a graph's run.
    ``capture_start_refusal`` is what they ask."""
    past = []
    for path in sorted(NODES.parent.rglob("*.py")):
        if "debug" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            for call in ast.walk(node):
                if (isinstance(call, ast.Call) and getattr(call.func, "id", getattr(call.func, "attr", "")) == "capture_refusal"
                        and call.args and getattr(call.args[0], "value", None) in ("STATIC", "PIN")):
                    past.append((path.name, node.name))
    assert sorted(set(past)) == [("pin_capture_ops.py", "_start_job"), ("static_deform_ops.py", "_start_job")]
