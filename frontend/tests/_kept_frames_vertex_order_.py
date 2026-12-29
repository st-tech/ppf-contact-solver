# File: frontend/tests/_kept_frames_vertex_order_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Frames a build keeps stay readable through the map it writes beside them.
#
# The solver writes a frame in its own vertex order, and the session's
# map.pickle says which vertex each entry is. Update Params builds the scene
# again and keeps the output, so a build that numbers the vertices otherwise
# (another version, or a scene the update changed) would leave the frames
# beside a map that is not theirs, and the add-on would show scrambled objects.

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

N = 40


class _Params:
    """The param decoder's calls ``BlenderApp.make`` makes, doing nothing."""

    cross_stitch: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def _sheet():
    """A sheet whose vertices are named in an order far from its layout."""
    k = np.arange(N * N)
    name = k * 1009 % (N * N)
    vert = np.empty((N * N, 3))
    vert[name] = np.stack([k % N / N, np.full(N * N, 0.5), k // N / N], axis=1)
    c = k.reshape(N, N)
    quad = np.stack([c[:-1, :-1], c[:-1, 1:], c[1:, 1:], c[1:, :-1]], axis=-1).reshape(-1, 4)
    face = name[np.concatenate([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])]
    return vert, face[np.arange(len(face)) * 1511 % len(face)].astype(np.uint32)


class _Project:
    def __init__(self, root: Path):
        self.root = root
        self.session = root / "session"
        self.output = self.session / "output"
        self.vert, self.face = _sheet()

    def make(self, preserve_output, pinned=False):
        from frontend._asset_ import AssetManager
        from frontend._decoder_ import BlenderApp
        from frontend._plot_ import PlotManager
        from frontend._scene_ import Scene

        app = BlenderApp.__new__(BlenderApp)
        asset = AssetManager()
        asset.add.tri("sheet", self.vert, self.face)
        scene = Scene("scene", PlotManager(), asset)
        scene.add("sheet", "sheet")
        # A second sheet that a pin on every vertex takes out of the solve.
        still = scene.add("sheet", "still").at(0, 1, 0)
        if pinned:
            still.pin()
        app.__dict__.update(
            _name="kept", _root=str(self.root), _data_dirpath=str(self.root), _verbose=False,
            _progress_callback=None, _scene=scene, _scene_decoder=None, _param_decoder=_Params())
        (self.root / "param.pickle").write_bytes(b"")
        app.make(preserve_output=preserve_output)

    def write_frame(self, order):
        frame = np.empty((sum(len(slots) for slots in order.values()), 3), dtype="<f4")
        for slots in order.values():
            frame[slots] = self.vert
        self.output.mkdir(exist_ok=True)
        frame.tofile(self.output / "vert_1.bin")

    def order(self):
        from frontend._cbor_bridge_ import loads_vertex_map

        return loads_vertex_map((self.session / "map.pickle").read_bytes())

    def write_order(self, order):
        from frontend._cbor_bridge_ import KIND_VERTEX_MAP, dumps_envelope

        (self.session / "map.pickle").write_bytes(dumps_envelope(KIND_VERTEX_MAP, order))

    def fetched(self, name):
        """The frame's positions of an object, as the add-on reads them."""
        frame = np.fromfile(self.output / "vert_1.bin", dtype="<f4").reshape(-1, 3)
        return frame[self.order()[name]]

    def listing(self):
        return {str(p.relative_to(self.session)): p.read_bytes()
                for p in self.session.rglob("*") if p.is_file()}


@pytest.fixture
def project(tmp_path):
    """A built project with a frame written in the order an earlier version
    gave its vertices: the one its faces first name them in."""
    p = _Project(tmp_path)
    p.make(preserve_output=False)
    first = np.empty(N * N, dtype=np.int64)
    _, seen = np.unique(p.face.ravel(), return_index=True)
    first[p.face.ravel()[np.sort(seen)]] = np.arange(N * N)
    earlier = {"sheet": first, "still": first + N * N}
    own = p.order()
    assert earlier.keys() == own.keys()
    assert any(not np.array_equal(earlier[k], own[k]) for k in own)
    p.write_order(earlier)
    p.write_frame(earlier)
    return p


def test_a_build_that_keeps_the_frames_keeps_their_order(project):
    project.make(preserve_output=True)
    for name in ("sheet", "still"):
        assert np.array_equal(project.fetched(name), project.vert.astype("<f4")), name


def test_a_build_without_frames_takes_its_own_order(project):
    earlier = project.order()
    os.remove(project.output / "vert_1.bin")
    project.make(preserve_output=True)
    assert not np.array_equal(project.order()["sheet"], earlier["sheet"])


@pytest.mark.parametrize("case", ["another scene", "no map", "torn map"])
def test_frames_whose_order_cannot_be_kept_are_refused(project, case):
    if case == "no map":
        os.remove(project.session / "map.pickle")
    elif case == "torn map":
        data = (project.session / "map.pickle").read_bytes()
        (project.session / "map.pickle").write_bytes(data[:len(data) // 2])
    before = project.listing()
    why = "another vertex order" if case == "another scene" else "map.pickle.* cannot be read"
    with pytest.raises(RuntimeError, match=f"{why}.* Press Transfer"):
        project.make(preserve_output=True, pinned=case == "another scene")
    assert project.listing() == before
    # A build that starts a new output is the way out.
    project.make(preserve_output=False, pinned=case == "another scene")
    assert not (project.output / "vert_1.bin").exists()
