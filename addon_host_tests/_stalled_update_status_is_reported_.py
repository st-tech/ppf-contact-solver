# File: _stalled_update_status_is_reported_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Update Status is a plain poll. A server that accepted the connection and
# stalled reported nothing, so the add-on stayed shown executing until some
# later poll happened to be answered.

from conftest import load_addon_module

RM = load_addon_module("core.effect_runner")
S = load_addon_module("core.state")
T = load_addon_module("core.transitions")
EV = load_addon_module("core.events")


class Backend:
    def query(self, *a, **k):
        return ({}, False)

    def is_alive(self):
        return True


def poll(state):
    got = []

    class Engine:
        def dispatch(self, e):
            got.append(e)

    Engine.state = state
    r = RM.EffectRunner(Engine())
    r.stop()
    r._backend = Backend()
    r._project_name = "p"
    r._do_query({})
    return got


def test_a_stalled_update_status_ends_with_an_error():
    state = S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                       activity=S.Activity.EXECUTING)
    (event,) = poll(state)
    assert isinstance(event, EV.ErrorOccurred) and event.query_failed
    new, _ = T.transition(state, event)
    assert new.activity == S.Activity.IDLE and new.error


def test_a_stalled_background_poll_stays_quiet():
    state = S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING)
    assert poll(state) == []


def test_a_stalled_poll_leaves_a_shell_command_shown():
    state = S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                       activity=S.Activity.EXECUTING, command_id=3)
    assert poll(state) == []
