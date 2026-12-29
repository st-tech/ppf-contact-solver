# File: _small_keyed_values_keep_their_bends_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A keyed value is thinned relative to its own size, so a curve of size 1e-6
# keeps the bends a curve of size 1 keeps: on the way to the solver, and in a
# dynamic parameter's schedule as a client and a scene profile read it.

import numpy as np
import pytest
from conftest import _stub_submodule, load_addon_module

P = load_addon_module("core.encoder.param_anim")
# The sampler behind it reads Blender; these tests read the curves themselves.
_stub_submodule("core.encoder.scene_anim", keyed_scene_settings=None)
S = load_addon_module("core.scene_schedule")

PEAKS = (6e-9, 6e-6, 6e-4, 1.0, 1e5)
TIMES = [f / 24 for f in range(192)]


def _held_then_let_down(peak):
    """Held to frame 30, down to 0 at frame 50, 0 to frame 192."""
    return [peak * min(1.0, max(0.0, (50 - f) / 20)) for f in range(1, 193)]


@pytest.mark.parametrize("peak", PEAKS)
@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_a_bend_is_kept_at_any_size(peak, sign):
    keep = P._drop_collinear(TIMES, {"damp": _held_then_let_down(sign * peak)})
    assert [k + 1 for k in keep] == [1, 30, 50, 192]


def test_a_series_of_zeros_asks_for_no_sample_and_hides_no_other():
    zeros = [0.0] * 192
    assert P._drop_collinear(TIMES, {"zero": zeros}) == [0, 191]
    keep = P._drop_collinear(TIMES, {"zero": zeros, "damp": _held_then_let_down(6e-6)})
    assert keep == [0, 29, 49, 191]


def test_a_large_value_does_not_hide_a_small_bend_of_the_same_series():
    values = [1e5] * 10 + [0.0] * 10 + [0.0, 1e-4, 0.0] + [0.0] * 9
    assert 21 in P._drop_collinear(list(range(len(values))), {"v": values})


@pytest.mark.parametrize("peak", PEAKS)
def test_a_schedule_of_small_values_keeps_its_bends_and_changes(monkeypatch, peak):
    curve = _held_then_let_down(peak)
    keys = [1, 30, 50, 192]
    monkeypatch.setattr(S, "key_frames", lambda scene, kind: keys)
    monkeypatch.setattr(S, "values_at", lambda scene, state, kind, f: {"value": curve[f - 1]})
    monkeypatch.setattr(S, "constant_from", lambda scene, kind, f: False)
    rows = S.profile_entry(None, None, "VERTEX_AIR_DAMP", 1)["keyframes"]
    assert [r["frame"] for r in rows] == keys
    assert [r.get("use_hold") for r in rows] == [None, True, False, True]
    assert not S.same_values({"value": peak}, {"value": 0.5 * peak})


def _past_the_bound(times, series, keep):
    """The largest error of the lines through *keep*, in units of the bound:
    1e-6 of a sample's own size and its two neighbors'."""
    worst = 0.0
    for values in series.values():
        v = np.array(values)
        line = np.interp(times, [times[k] for k in keep], v[keep])
        size = np.abs(v)
        size[1:] = np.maximum(size[1:], np.abs(v[:-1]))
        size[:-1] = np.maximum(size[:-1], np.abs(v[1:]))
        off = np.abs(line - v)
        worst = max(worst, float(np.where(off > 0.0, off / np.maximum(1e-6 * size, 1e-300), 0.0).max()))
    return worst


def _curves(n):
    s = np.linspace(0.0, 1.0, n)
    return {
        "ease": 1.0 + s * s * (3.0 - 2.0 * s),
        "shallow": 1.0 + 0.01 * np.sin(np.pi * s),
        "let_down": 6e-6 * (1.0 - s * s * (3.0 - 2.0 * s)),
        "swing": 1e5 * np.sin(6.0 * np.pi * s),
        "decay": np.exp(-20.0 * s),
    }


@pytest.mark.parametrize("n", (20, 60, 192, 250, 1000, 3000, 20000))
@pytest.mark.parametrize("name", sorted(_curves(2)))
def test_a_curve_of_any_length_keeps_its_shape_within_the_bound(n, name):
    times = [f / 24 for f in range(n)]
    series = {name: _curves(n)[name].tolist()}
    keep = P._drop_collinear(times, series)
    assert keep[0] == 0 and keep[-1] == n - 1 and keep == sorted(set(keep))
    assert _past_the_bound(times, series, keep) <= 1.001


def test_curves_thinned_together_each_keep_the_bound_and_forced_samples_stay():
    times = [f / 24 for f in range(3000)]
    series = {name: v.tolist() for name, v in _curves(3000).items()}
    keep = P._drop_collinear(times, series, always={7, 1500})
    assert {7, 1500} <= set(keep)
    assert _past_the_bound(times, series, keep) <= 1.001


def test_a_long_straight_ramp_needs_its_ends_only():
    # Through zero, in steps that do not add up exactly.
    ramp = [3e-6 - f * 1e-7 for f in range(61)]
    assert P._drop_collinear(list(range(61)), {"v": ramp}) == [0, 60]


def test_a_long_schedule_keeps_its_shape(monkeypatch):
    curve = _curves(3000)["shallow"].tolist()
    monkeypatch.setattr(S, "key_frames", lambda scene, kind: [1, 3000])
    monkeypatch.setattr(S, "values_at", lambda scene, state, kind, f: {"value": curve[f - 1]})
    monkeypatch.setattr(S, "constant_from", lambda scene, kind, f: False)
    rows = S.profile_entry(None, None, "AIR_DENSITY", 1)["keyframes"]
    keep = [r["frame"] - 1 for r in rows]
    assert _past_the_bound(list(range(3000)), {"v": curve}, keep) <= 1.001
