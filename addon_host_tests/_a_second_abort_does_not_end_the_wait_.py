# File: _a_second_abort_does_not_end_the_wait_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An Abort asked while the first still waits (activity ABORTING) found no
# build to wait on and ended the wait at once: the add-on showed idle and
# offered Build, Transfer and Fetch while the server was still cancelling.

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def _aborting():
    return S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                      solver=S.Solver.BUILDING, activity=S.Activity.ABORTING)


def test_a_second_abort_during_aborting_changes_nothing():
    state = _aborting()
    new, effects = T.transition(state, E.AbortRequested())
    assert new.activity == S.Activity.ABORTING
    assert effects == []


def test_a_first_abort_of_a_build_still_waits():
    state = S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                       solver=S.Solver.BUILDING, activity=S.Activity.BUILDING)
    new, _ = T.transition(state, E.AbortRequested())
    assert new.activity == S.Activity.ABORTING
