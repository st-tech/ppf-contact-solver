# File: tests/_blocked_start_raises_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A blocking start that does not start raises instead of returning.

import numpy as np
import pytest

V = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]])
F = np.array([[0, 1, 2]], dtype=np.int32)


def _session(app_name):
    from frontend import App

    app = App.create(app_name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    scene.add("sheet")
    return app.session.create(scene.build())


def test_blocking_start_beside_a_running_solver_raises(monkeypatch):
    from frontend import _session_

    session = _session("blocked-start").build()
    monkeypatch.setattr(_session_.Utils, "check_gpu", lambda: None)
    monkeypatch.setattr(_session_.Utils, "busy", lambda: True)
    monkeypatch.setattr(type(session), "other_solvers", lambda self: [4242])
    with pytest.raises(RuntimeError, match="pid 4242"):
        session.start(blocking=True)
