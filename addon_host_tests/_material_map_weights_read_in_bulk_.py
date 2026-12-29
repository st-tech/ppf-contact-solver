# File: addon_host_tests/_material_map_weights_read_in_bulk_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A material map's weights are read, clamped and searched for the vertex that
# bends most with numpy over whole arrays, and a vertex group is read in one
# walk over the vertices. Each gives what the per-vertex loops gave, bit for
# bit (a negative zero too, which the CBOR bytes tell from zero), and refuses
# the same weights in the same words.
#
# The vertex group is a stand-in with Blender's own surface: ``weight(i)``
# raises for a vertex the group does not hold, and a vertex lists its groups.
# The walk counts the vertices it visits and the calls it makes.
#
#   python -m pytest addon_host_tests/_material_map_weights_read_in_bulk_.py

import math
import random

import pytest

from conftest import load_addon_module

MM = load_addon_module("core.encoder.material_maps")


def reference_clamped(w, object_name, source_name):
    out = []
    for i, x in enumerate(w):
        if not math.isfinite(x):
            raise ValueError(
                "weight {weight} at vertex {vertex} of '{object_name}' comes "
                "from '{source_name}'".format(
                    weight=x, vertex=i, object_name=object_name,
                    source_name=source_name))
        out.append(min(1.0, max(0.0, x)))
    return out


def reference_witness(frames, per_object):
    tracks = []
    for k in range(1, len(frames)):
        best_dev, best_track = 0.0, None
        for weights in per_object.values():
            if not weights[k]:
                continue
            for vertex in range(len(weights[k])):
                here = float(weights[k][vertex])
                before = float(weights[k - 1][vertex])
                if k + 1 < len(frames):
                    after = float(weights[k + 1][vertex])
                    span = frames[k + 1] - frames[k - 1]
                    alpha = (frames[k] - frames[k - 1]) / span if span else 0.0
                    dev = abs(here - (before + (after - before) * alpha))
                else:
                    dev = abs(here - before)
                if dev > best_dev:
                    best_dev = dev
                    best_track = [float(w[vertex]) for w in weights]
        if best_track is not None and best_dev > 0.0:
            tracks.append(best_track)
    return tracks


def same(a, b):
    """Equal as the bytes of their floats are: -0.0 is not 0.0."""
    return [repr(x) for x in a] == [repr(x) for x in b]


def test_clamped_weights_are_the_loops_weights():
    rng = random.Random(3)
    for n in (0, 1, 2, 17, 300):
        w = [rng.choice([-0.0, 0.0, 1.0, 0.25, -3.0, 7.5, 1e-300, 0.999999999])
             for _ in range(n)]
        assert same(MM._clamped_weights(w, "o", "s"),
                    reference_clamped(w, "o", "s"))
        assert all(type(x) is float for x in MM._clamped_weights(w, "o", "s"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_weight_that_is_not_finite_is_refused_at_its_first_vertex(bad):
    w = [0.5, 0.25, bad, 0.1, float("nan")]
    with pytest.raises(ValueError) as new:
        MM._clamped_weights(w, "Sheet", "Map")
    message = str(new.value)
    assert "at vertex 2 of 'Sheet'" in message
    assert "from 'Map'" in message
    assert str(bad) in message


def test_the_witness_track_is_the_one_the_loops_chose():
    rng = random.Random(11)
    for trial in range(60):
        n_frames = rng.choice([2, 3, 4, 6])
        frames = sorted(rng.sample(range(1, 40), n_frames))
        per_object = {}
        for o in range(rng.choice([1, 2, 3])):
            n = rng.choice([0, 1, 2, 9, 40])
            rows = [[rng.choice([0.0, 0.5, 1.0, rng.random()]) for _ in range(n)]
                    for _ in range(n_frames)]
            if trial % 3 == 0 and n:
                # Vertices that move along a line need no interior sample;
                # ties between objects and vertices must pick the first.
                rows = [[min(1.0, k / n_frames) for _ in range(n)]
                        for k in range(n_frames)]
                rows[n_frames // 2][n // 2] = 0.9
            per_object[f"u{o}"] = rows
        got = MM._witness_tracks(frames, per_object)
        want = reference_witness(frames, per_object)
        assert len(got) == len(want)
        for a, b in zip(got, want):
            assert same(a, b)


class Group:
    def __init__(self, index, weights):
        self.index = index
        self.held = weights
        self.calls = 0

    def weight(self, i):
        self.calls += 1
        if i not in self.held:
            raise RuntimeError("Error: Vertex not in group")
        return self.held[i]


class Entry:
    def __init__(self, group, weight):
        self.group = group
        self.weight = weight


class Vertex:
    def __init__(self, groups):
        self._groups = groups
        self.reads = 0

    @property
    def groups(self):
        self.reads += 1
        return self._groups


class Mesh:
    def __init__(self, vertices):
        self.vertices = vertices


class Groups:
    def __init__(self, found):
        self.found = found

    def get(self, name):
        return self.found.get(name)


class Obj:
    name = "Sheet"

    def __init__(self, n, painted):
        """*painted*: {group index: {vertex: weight}}."""
        self.vertex_groups = Groups({
            f"g{i}": Group(i, held) for i, held in painted.items()})
        self.data = Mesh([
            Vertex([Entry(i, held[v]) for i, held in painted.items() if v in held])
            for v in range(n)])


def reference_group_weights(obj, name):
    vg = obj.vertex_groups.get(name)
    out = []
    for i in range(len(obj.data.vertices)):
        try:
            out.append(float(vg.weight(i)))
        except RuntimeError:
            out.append(0.0)
    return out


def test_a_vertex_group_is_read_as_the_loop_read_it():
    rng = random.Random(5)
    for n in (0, 1, 2, 50, 400):
        painted = {
            0: {v: rng.random() for v in range(n) if rng.random() < 0.3},
            1: {v: rng.choice([0.0, 1.0]) for v in range(n) if rng.random() < 0.6},
        }
        obj = Obj(n, painted)
        for name in ("g0", "g1"):
            got = MM._weights_from_vertex_group(obj, name)
            assert same(got, reference_group_weights(obj, name))
            assert all(type(x) is float for x in got)


def test_a_vertex_group_is_read_without_asking_it_for_each_vertex():
    obj = Obj(200, {0: {v: 0.5 for v in range(0, 200, 10)}})
    MM._weights_from_vertex_group(obj, "g0")
    assert obj.vertex_groups.get("g0").calls == 0
    assert [v.reads for v in obj.data.vertices] == [1] * 200


def test_a_missing_group_is_refused_by_name():
    obj = Obj(3, {0: {0: 1.0}})
    with pytest.raises(ValueError) as refused:
        MM._weights_from_vertex_group(obj, "nope")
    assert "no vertex group 'nope'" in str(refused.value)
