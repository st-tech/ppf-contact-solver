# File: tests/_solver_stop_messages_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# What a script is told when the solver stops on a scene: the parameter that
# was out of range, or what kind of failure the step ran into.

import pytest

from frontend import App


def _run(app_name, key, value):
    app = App.create(app_name)
    V, F = app.mesh.square(res=10, ex=[1, 0, 0], ey=[0, 0, 1])
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    sheet = scene.add("sheet")
    sheet.pin(sheet.grab([1, 0, -1]) + sheet.grab([-1, 0, -1]))
    sheet.param.set(key, value)
    session = app.session.create(scene.build())
    session.param.set("frames", 2)
    session.build().start(force=True, blocking=True)


def test_a_material_out_of_range_names_its_key_and_value():
    with pytest.raises(Exception, match="'density' is 0"):
        _run("material-message", "density", 0.0)


def test_a_step_that_cannot_advance_says_why():
    with pytest.raises(Exception, match="failed to advance: Newton solve made no"):
        _run("advance-message", "pressure", 1e9)
