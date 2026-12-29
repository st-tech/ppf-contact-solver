# File: frontend/tests/_param_scale_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# `Object.set_param_scale`: a factor per vertex on one parameter of a shell. It
# multiplies last, after the keyframes and the spatial map, and each triangle
# takes the mean of its own vertices. Other objects keep their values.

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from frontend import _rust  # noqa: F401
    from frontend._asset_ import AssetManager
    from frontend._plot_ import PlotManager
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_param_scale"


@pytest.fixture
def scene():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        asset = AssetManager()
        vert = np.array([[i * 0.1, j * 0.1, 0.0] for i in range(5) for j in range(2)])
        tri = [t for i in range(4) for a in (2 * i,) for t in ([a, a + 2, a + 1], [a + 1, a + 2, a + 3])]
        asset.add.tri("sheet", vert, np.array(tri, dtype=np.uint32))
        asset.add.rod("strand", vert[::2], np.array([[i, i + 1] for i in range(4)], dtype=np.uint32))
        yield Scene("param_scale", PlotManager(), asset)
    finally:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


def test_the_factor_multiplies_the_mapped_and_the_plain_value(scene):
    plain = scene.add("sheet", "plain")
    sheet = scene.add("sheet", "layered").at(0.0, 0.0, 1.0)
    for obj in (plain, sheet):
        obj.param.set("bend", 2.0).set("young-mod", 500.0)
    n = len(sheet.get("V"))
    weights, factors = np.linspace(0.0, 1.0, n), np.linspace(1.0, 4.0, n)
    # The map softens the cloth where the layers make it stiffer.
    sheet.set_param_spatial("bend", weights, 0.5)
    sheet.set_param_scale("bend", factors).set_param_scale("young-mod", factors)
    fixed = scene.build(quiet=True)
    tri = np.asarray(sheet.get("F"))
    many = factors[tri].mean(axis=1)
    want = {"bend": (2.0 - 1.5 * weights[tri].mean(axis=1)) * many, "young-mod": 500.0 * many}
    for key, value in (("bend", 2.0), ("young-mod", 500.0)):
        got = np.array(fixed._tri_param[key], dtype=np.float64).reshape(2, -1)
        rows = sorted(got.tolist())
        assert any(np.allclose(row, value, rtol=1e-6) for row in rows), key
        assert any(np.allclose(row, want[key], rtol=1e-6) for row in rows), key


def test_it_multiplies_every_keyframe(scene):
    sheet = scene.add("sheet")
    factors = np.linspace(1.0, 4.0, len(sheet.get("V")))
    sheet.param.set("bend", 1.0)
    sheet.set_param_anim("bend", [1.0, 3.0]).set_param_scale("bend", factors)
    for base in (1.0, 3.0):
        got = sheet.element_param_values("bend", base, 0.0)
        assert np.allclose(got, base * factors[np.asarray(sheet.get("F"))].mean(axis=1))


def test_what_is_refused(scene):
    sheet, rod = scene.add("sheet"), scene.add("strand")
    n = len(sheet.get("V"))
    with pytest.raises(KeyError):
        sheet.set_param_scale("no-such-key", np.ones(n))
    for bad in (np.ones(n - 1), np.zeros(n), np.full(n, np.nan)):
        with pytest.raises(ValueError):
            sheet.set_param_scale("bend", bad)
    with pytest.raises(ValueError):
        rod.set_param_scale("bend", np.ones(len(rod.get("V"))))
