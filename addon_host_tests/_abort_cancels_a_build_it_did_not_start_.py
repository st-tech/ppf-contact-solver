# File: _abort_cancels_a_build_it_did_not_start_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A build the add-on did not start (another client's) shows BUILDING with no
# activity, and Abort was greyed out and refused for it.

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def _online(**kw):
    return S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING, **kw)


def test_abort_cancels_the_servers_build_and_waits_for_it():
    new, effects = T.transition(_online(solver=S.Solver.BUILDING), E.AbortRequested())
    assert new.activity == S.Activity.ABORTING
    assert any(getattr(e, "request", None) == {"request": "cancel_build"}
               for e in effects)


def test_abort_with_nothing_running_is_still_refused():
    state = _online(solver=S.Solver.READY)
    assert T.transition(state, E.AbortRequested()) == (state, [])
