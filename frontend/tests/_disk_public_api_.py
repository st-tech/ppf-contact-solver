# File: frontend/tests/_disk_public_api_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Every location a caller hands the frontend's PUBLIC API goes through
# frontend/_disk_.py first: ``_disk_.output`` for one it writes, and
# ``_disk_.user_input`` for one it reads. That is the one policy point a
# packaged distribution's rule lives in (writes confined to its folder; reads
# of a location the user names allowed by ``_disk_.USER_READS_ANYWHERE``).
#
# The walk covers the names the package exports (``frontend.__all__``),
# classes' public methods and constructors included, so a new path-taking
# entry point fails here until it resolves its path the same way.

from __future__ import annotations

import ast
import inspect
import os
import re
import textwrap

import numpy as np
import pytest

import frontend

from frontend import _disk_

# A parameter whose name says it is a location.
PATH_PARAM = re.compile(
    r"(^|_)(path|paths|dir|dirpath|filepath|file|filename|fname|output|root|dest|folder)$",
    re.I,
)
# Names the pattern matches that are not locations.
NOT_A_PATH = {"preserve_output"}
RESOLVERS = {"output", "user_input"}


def _functions(name, obj, seen):
    if inspect.isclass(obj):
        for m, f in vars(obj).items():
            if isinstance(f, (staticmethod, classmethod)):
                f = f.__func__
            if isinstance(f, property):
                f = f.fget
            if inspect.isfunction(f) and (not m.startswith("_") or m == "__init__") and f not in seen:
                seen.add(f)
                yield f"{name}.{m}", f
    elif inspect.isfunction(obj):
        if obj not in seen:
            seen.add(obj)
            yield name, obj
    elif inspect.ismodule(obj):
        for n, o in vars(obj).items():
            if not n.startswith("_") and getattr(o, "__module__", None) == obj.__name__:
                yield from _functions(f"{name}.{n}", o, seen)


def entry_points():
    """(qualified name, function, [path parameters]) for every exported
    function that takes a location."""
    seen = set()
    out = []
    for name in frontend.__all__:
        for q, f in _functions(name, getattr(frontend, name), seen):
            params = [p for p in inspect.signature(f).parameters
                      if PATH_PARAM.search(p) and p not in NOT_A_PATH]
            if params:
                out.append((q, f, params))
    return out


def _resolved(f):
    """The parameters *f* passes as the first argument of ``_disk_.output``
    or ``_disk_.user_input``."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
    got = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in RESOLVERS
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "_disk_"
                and node.args and isinstance(node.args[0], ast.Name)):
            got.add(node.args[0].id)
    return got


def test_the_walk_sees_the_known_entry_points():
    names = {q for q, _, _ in entry_points()}
    for known in ("App.create", "TriMesh.export", "MeshManager.load_tri",
                  "SessionExport.animation", "FixedScene.export_fixed",
                  "ParamManager.export", "fetch_asset", "sdf.SDF.save"):
        assert known in names, (known, sorted(names))


@pytest.mark.parametrize("q,f,params", entry_points(), ids=lambda v: v if isinstance(v, str) else "")
def test_every_path_taking_entry_point_resolves_through_the_disk_module(q, f, params):
    missing = set(params) - _resolved(f)
    assert not missing, (
        f"{q} takes {sorted(missing)} but never resolves it through _disk_.output "
        f"(a location it writes) or _disk_.user_input (one it reads)"
    )


def test_the_build_worker_resolves_its_root():
    src = inspect.getsource(__import__("frontend.build_worker", fromlist=["main"]).main)
    assert "_disk_.output(argv[2])" in src


@pytest.fixture
def packaged(tmp_path, monkeypatch):
    """This interpreter's frontend, as if it ran from a packaged tree rooted at
    ``tmp_path/dist`` (no audit hook: it could not be removed again)."""
    root = tmp_path / "dist"
    (root / "cache").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.setattr(_disk_, "_policy", _disk_._Policy(str(root)))
    return root, outside


def _refused(fn, path):
    with pytest.raises(PermissionError) as e:
        fn()
    assert str(path) in str(e.value) and "outside the packaged folder" in str(e.value)


def test_a_packaged_tree_refuses_public_writes_outside_and_reads_the_users_files(packaged):
    root, outside = packaged
    mesh = frontend.MeshManager(str(root / "cache"))
    V, F = mesh.box(0.5, 0.5, 0.5)
    tri = frontend.TriMesh.create(V, F, str(root / "cache"))

    _refused(lambda: tri.export(str(outside / "a.ply")), outside / "a.ply")
    _refused(lambda: mesh.export(V, F, str(outside / "b.ply")), outside / "b.ply")
    _refused(lambda: tri.save_cache(str(outside / "c.npz")), outside / "c.npz")
    _refused(lambda: frontend.fetch_asset("http://127.0.0.1:9/x", str(outside / "d")), outside / "d")
    _refused(lambda: frontend.MeshManager(str(outside / "cache")), outside / "cache")
    assert list(outside.iterdir()) == [], "a public call wrote outside the tree"

    # Inside the tree: written.
    tri.export(str(root / "a.ply"))
    assert (root / "a.ply").is_file()

    # A file the user names, outside the tree: read, by the documented policy.
    user = outside / "user.obj"
    user.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    v, f = mesh.load_tri(str(user))
    assert len(v) == 3 and len(f) == 1


def test_the_read_policy_is_one_switch(packaged, monkeypatch):
    root, outside = packaged
    user = outside / "user.obj"
    user.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    monkeypatch.setattr(_disk_, "USER_READS_ANYWHERE", False)
    _refused(lambda: frontend.MeshManager(str(root / "cache")).load_tri(str(user)), user)


def test_a_checkout_resolves_every_path_unchanged(tmp_path):
    assert _disk_._policy is None or _disk_.is_packaged()
    if _disk_.is_packaged():
        pytest.skip("runs from a packaged tree")
    p = tmp_path / "x" / "y.ply"
    assert _disk_.output(p) == os.fspath(p)
    assert _disk_.user_input(p) == os.fspath(p)
    assert _disk_.output("") == "" and _disk_.output(None) is None
    a = np.arange(3, dtype=np.float32)
    _disk_.tofile(a, str(tmp_path / "a.bin"))
    assert np.fromfile(tmp_path / "a.bin", dtype=np.float32).tolist() == [0, 1, 2]
