# File: tests/_negative_index_refused_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A negative element index of a mesh a scene uses is refused by value instead
# of wrapping around. Adding the asset only warns: an asset no scene used, and
# the tetrahedra of a static object, ran.

import numpy as np
import pytest

V = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]])
F = np.array([[0, 1, 2]], dtype=np.int32)


def test_a_negative_index_is_refused_when_the_scene_uses_it():
    from frontend import App

    app = App.create("negative-index")
    with pytest.warns(FutureWarning, match="index -1"):
        app.asset.add.tri("sheet", V, np.array([[0, 1, -1]], dtype=np.int32))
    scene = app.scene.create()
    scene.add("sheet")
    with pytest.raises(ValueError, match="'sheet' contains index -1"):
        scene.build(quiet=True)


def test_a_negative_index_in_an_unused_asset_builds():
    from frontend import App

    app = App.create("negative-index-unused")
    app.asset.add.tri("sheet", V, F)
    with pytest.warns(FutureWarning, match="index -1"):
        app.asset.add.tri("spare", V, np.array([[0, 1, -1]], dtype=np.int32))
    scene = app.scene.create()
    scene.add("sheet")
    scene.build(quiet=True)
