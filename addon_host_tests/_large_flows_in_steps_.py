# File: _large_flows_in_steps_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The start-pose check's broad phase and the envelope of a large pin map.

``candidate_pairs`` swept one axis alone, so a flat sheet paired each triangle
with a whole column of the others (500 million candidates on 160k triangles).
It must give the pairs of that sweep, in its order, from far fewer.

``dumps_envelope_steps`` wrote a configuration per pinned vertex in one
``cbor2.dumps`` call; a large map is now written some entries per step, to the
same bytes.
"""

import numpy as np
import pytest

from conftest import ADDON_ROOT, _ensure_package, _stub_submodule, load_addon_module


@pytest.fixture(scope="module")
def start_check():
    _ensure_package("blender_addon.core", ADDON_ROOT / "core")
    _ensure_package("blender_addon.i18n", ADDON_ROOT / "i18n")
    _stub_submodule("core.start_marks")
    return load_addon_module("core.start_check")


def _sweep(low, high):
    """Every overlapping pair, in the order of a sweep along the longest axis."""
    axis = int(np.argmax(high.max(axis=0) - low.min(axis=0)))
    order = np.argsort(low[:, axis], kind="stable")
    out = []
    for a in range(len(order)):
        i = order[a]
        rest = order[a + 1:]
        hit = np.all((low[i] <= high[rest]) & (low[rest] <= high[i]), axis=1)
        out.extend((min(i, j), max(i, j)) for j in rest[hit])
    return out


@pytest.mark.parametrize("crowded", [0, 10**9])
@pytest.mark.parametrize("seed", range(8))
def test_pairs_are_those_of_the_sweep_in_its_order(start_check, seed, crowded, monkeypatch):
    # From the least crowded axes, and from the longest.
    monkeypatch.setattr(start_check, "_CROWDED", crowded)
    rng = np.random.default_rng(seed)
    monkeypatch.setattr(start_check, "_CHUNK", 50)
    n = int(rng.integers(2, 400))
    low = rng.uniform(0, 1, (n, 3)) * rng.choice([0.0, 0.1, 1.0], 3)
    size = rng.uniform(0, 0.05, (n, 3))
    # A few boxes across the whole scene, as a ground of two triangles.
    size[rng.integers(0, n, 3)] = 2.0
    if seed % 2:
        low = np.round(low, 1)
    high = low + size
    got = [(a, b) for i, j in start_check.candidate_pairs(low, high) for a, b in zip(i, j)]
    assert got == _sweep(low, high)


def test_a_flat_sheet_meets_only_its_neighbors(start_check, monkeypatch):
    real = start_check._rows_per_chunk
    examined = []

    def counted(count):
        examined.append(int(count.sum()))
        return real(count)

    monkeypatch.setattr(start_check, "_rows_per_chunk", counted)
    side = 150
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)
    low = np.column_stack([grid, np.zeros(len(grid))]).astype(float)
    for _ in start_check.candidate_pairs(low, low + 1.0):
        pass
    # One sweep along x alone examines about side * side**2 candidates.
    assert examined[0] < 20 * len(low)


def test_flat_sheets_far_apart_meet_only_their_neighbors(start_check, monkeypatch):
    """A sheet high above a floor: on the longest axis each is at one place, and
    a sweep along it pairs every box of a strip with all the others."""
    real = start_check._rows_per_chunk
    examined = []

    def counted(count):
        examined.append(int(count.sum()))
        return real(count)

    monkeypatch.setattr(start_check, "_rows_per_chunk", counted)
    side = 60
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)
    low = np.concatenate([np.column_stack([grid, np.full(len(grid), z)])
                          for z in (0.0, 1000.0)]).astype(float)
    monkeypatch.setattr(start_check, "_CHUNK", 5000)
    chunks = [len(i) for i, _ in start_check.candidate_pairs(low, low + (1.0, 1.0, 0.0))]
    # Each meets its eight neighbors, and the chunks are filled with pairs: by
    # candidates of the longest axis there was one per box.
    assert sum(chunks) == 2 * 2 * (side - 1) * (2 * side - 1)
    assert max(examined) < 100 * len(low)
    assert len(chunks) < 100


def test_a_large_map_is_written_in_steps_to_the_same_bytes():
    cbor2 = pytest.importorskip("cbor2")
    _ensure_package("blender_addon.core", ADDON_ROOT / "core")
    _ensure_package("blender_addon.core.encoder", ADDON_ROOT / "core" / "encoder")
    _stub_submodule("core.module", get_cbor2=lambda: cbor2)
    enc = load_addon_module("core.encoder.cbor_encode")
    times = [k / 60 for k in range(5)]
    pins = {
        "uuid": {
            v: {"pin_group_id": "g", "pull": np.float32(0.5),
                "pin_anim": {v: {"time": times, "position": np.full((5, 3), v, np.float32)}}}
            for v in range(3500)
        },
        "other": {},
    }
    payload = {"group": [[{"a": 1}, "x"]], "pin_config": pins}
    steps = enc.dumps_envelope_steps("Param", payload)
    count = 0
    while True:
        try:
            next(steps)
        except StopIteration as done:
            encoded = done.value
            break
        count += 1
    whole = cbor2.dumps(
        {"version": enc.SCHEMA_VERSION, "kind": "Param", "payload": payload},
        default=enc._numpy_default)
    assert encoded == whole
    # One step per 1000 entries, and the closing one.
    assert count >= 4
