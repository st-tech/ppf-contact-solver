# File: _solve_command_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# debug/solve.py ends a solve that did not happen with the step and the reason:
# a refused tool, a build the server rejects, a run that ends early and a state
# that stops moving. The steps run here against a stand-in for Blender's MCP
# server, so no Blender and no solver are needed.

import importlib.util
import json
import os

import pytest

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "blender_addon", "debug", "solve.py")
_SPEC = importlib.util.spec_from_file_location("solve_command", _PATH)
solve_command = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(solve_command)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def remote(status, frame=None, **extra):
    return {"status": "success", "current_status": status, "frames_arriving": False,
            "progress": 0.0, "violations": [],
            "server_response": {} if frame is None else {"frame": frame}, **extra}


def make(tmp_path, replies, **kwargs):
    """A Solve whose tools answer from *replies*: one reply, or a list used in
    order with the last one repeating."""
    asked = []

    def call(name, arguments, timeout):
        asked.append(name)
        reply = replies.get(name, {"status": "success"})
        if isinstance(reply, list):
            return reply.pop(0) if len(reply) > 1 else reply[0]
        return reply

    clock = Clock()
    return solve_command.Solve(call, str(tmp_path), clock=clock, sleep=clock.sleep,
                               echo=lambda line: None, **kwargs), asked


def report(tmp_path):
    with open(tmp_path / "report.json", encoding="utf-8") as f:
        return json.load(f)


def test_a_refused_tool_names_the_step_and_the_reason(tmp_path):
    solve, _ = make(tmp_path, {"transfer_data": {"status": "error", "message": "no group"}})
    with pytest.raises(solve_command.StepError, match="no group") as caught:
        solve.transfer()
    solve.finish(str(caught.value))
    said = report(tmp_path)
    assert (said["ok"], said["failed_step"]) == (False, "transfer")
    assert "no group" in said["error"]


def test_a_build_the_server_rejects_fails_with_its_violations(tmp_path):
    rejected = remote("Waiting for Build", server_error="1 self-intersection",
                      violations=[{"type": "self_intersection"}])
    solve, _ = make(tmp_path, {"get_remote_status": rejected})
    with pytest.raises(solve_command.StepError, match="self_intersection"):
        solve.transfer()


def test_a_run_is_done_at_its_last_frame(tmp_path):
    solve, _ = make(tmp_path, {"get_remote_status": [
        remote("Ready to Run"), remote("Simulation Running...", 4), remote("Ready to Run", 9)]})
    solve.run(10)


def test_a_run_that_ends_early_fails(tmp_path):
    solve, _ = make(tmp_path, {"get_remote_status": remote("Resumable", 4)})
    with pytest.raises(solve_command.StepError, match="ended at frame 4 of 9"):
        solve.run(10)


def test_a_state_that_stops_moving_fails(tmp_path):
    solve, _ = make(tmp_path, {"get_remote_status": remote("Simulation Running...", 2)}, stall=60)
    with pytest.raises(solve_command.StepError, match="nothing changed for 60 s"):
        solve.run(10)


def test_a_dead_blender_is_named(tmp_path):
    solve, asked = make(tmp_path, {}, alive=lambda: "Blender exited with status -11")
    with pytest.raises(solve_command.StepError, match="status -11"):
        solve.fetch()
    assert asked == []


def test_a_save_without_a_cache_fails(tmp_path):
    solve, _ = make(tmp_path, {})
    with pytest.raises(solve_command.StepError, match="no animation cache"):
        solve.save(str(tmp_path / "scene.blend"))


@pytest.mark.parametrize("argv", [
    ["--out", "o"],
    ["--example", "a", "--blend", "b", "--out", "o"],
    ["--blend", "missing.blend", "--out", "o"],
    ["--example", "a", "--params", "[1]", "--out", "o"],
])
def test_arguments_that_name_no_solve_are_refused(argv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as caught:
        solve_command.main(argv)
    assert caught.value.code == 2
