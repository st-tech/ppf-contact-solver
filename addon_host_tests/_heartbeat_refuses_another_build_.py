# File: _heartbeat_refuses_another_build_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# After the server was lost, the heartbeat took up whatever answered on the
# port, a server of the other Compute Device's build included.

from conftest import load_addon_module

RM = load_addon_module("core.effect_runner")
S = load_addon_module("core.state")
EV = load_addon_module("core.events")


class Backend:
    def __init__(self, matches):
        self.matches = matches

    def query(self, *a, **k):
        return ({"status": "NO_DATA"}, True)

    def is_alive(self):
        return True

    def other_build_refusal(self, response):
        return "" if self.matches else "another build"


def heartbeat(server, matches, error="", activity=None):
    got = []

    class Engine:
        state = S.AppState(phase=S.Phase.ONLINE, server=server, error=error,
                           activity=activity or S.Activity.IDLE)

        def dispatch(self, e):
            got.append(e)

    # The stand-in is one of the backends the status poll holds to a build.
    r = RM.EffectRunner(Engine())
    r.stop()
    r._backend = Backend(matches)
    r._project_name = "p"
    checked, RM.BUILD_CHECKED_BACKEND_CLASSES = (
        RM.BUILD_CHECKED_BACKEND_CLASSES, (Backend,))
    try:
        r._do_query({})
    finally:
        RM.BUILD_CHECKED_BACKEND_CLASSES = checked
    return got


def test_another_build_is_refused_once():
    for server in (S.Server.UNKNOWN, S.Server.RUNNING):
        lost, event = heartbeat(server, matches=False)
        assert isinstance(lost, EV.ServerLost)
        assert isinstance(event, EV.ErrorOccurred) and event.error == "another build"
        assert not event.query_failed
    assert heartbeat(S.Server.UNKNOWN, matches=False, error="another build") == []


def test_update_status_is_ended_by_the_refusal():
    _, event = heartbeat(S.Server.UNKNOWN, matches=False, error="another build",
                         activity=S.Activity.EXECUTING)
    assert event.error == "another build" and event.query_failed


def test_the_selected_build_is_taken_up():
    (event,) = heartbeat(S.Server.UNKNOWN, matches=True)
    assert isinstance(event, EV.ServerPolled)
