# File: frontend/tests/_weld_scene_build_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Welded stitches through `Scene.build()`: two shells welded along a seam
# assemble into the very mesh one uncut sheet does, a seam within one object
# too, and every seam that cannot become one mesh is refused by name.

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
    from frontend._mesh_ import MeshManager
    from frontend._plot_ import PlotManager
    from frontend._resume_locks_ import resume_vertex_refusal
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_weld_scene_build"
ROWS = 4


def sheet(xs, rows=ROWS, shift=0.0):
    """A flat grid with columns at `xs`; vertex (i, j) is i * rows + j."""
    z = np.linspace(0.0, 1.0, rows)
    vert = np.array([[x + shift, 0.0, v] for x in xs for v in z])
    face = []
    for i in range(len(xs) - 1):
        for j in range(rows - 1):
            a, b = i * rows + j, (i + 1) * rows + j
            face += [[a, b, b + 1], [a, b + 1, a + 1]]
    return vert, np.array(face, dtype=np.uint32)


LEFT, RIGHT, WHOLE = [0.0, 0.3, 0.6], [0.6, 0.9, 1.2], [0.0, 0.3, 0.6, 0.9, 1.2]
LEFT_SEAM = np.arange(2 * ROWS, 3 * ROWS)
RIGHT_SEAM = np.arange(ROWS)


def rows_of(source, target):
    ind = [[s, s, s, t, t, t] for s, t in zip(source, target)]
    return ind, [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * len(ind)


class Workspace:
    def __init__(self, root: Path):
        self.asset = AssetManager()
        self.plot = PlotManager()
        self.mesh = MeshManager(str(root / "cache"))
        self.asset.add.tri("left", *sheet(LEFT))
        self.asset.add.tri("right", *sheet(RIGHT))
        self.asset.add.tri("whole", *sheet(WHOLE))

    def scene(self, *names) -> Scene:
        scene = Scene("weld", self.plot, self.asset)
        for name in names:
            scene.add(name, name)
        return scene

    def welded(self) -> Scene:
        scene = self.scene("left", "right")
        scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
        return scene


@pytest.fixture
def ws():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        yield Workspace(SCRATCH_ROOT)
    finally:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


def triangles(fixed):
    """The built triangles as sets of corner positions, sorted."""
    vert = np.round(np.asarray(fixed.vertex(True), dtype=np.float64), 5) + 0.0
    return sorted(
        tuple(sorted(map(tuple, vert[f].tolist()))) for f in np.asarray(fixed._tri)
    )


def edge_uses(fixed):
    f = np.sort(np.asarray(fixed._tri, dtype=np.int64), axis=1)
    edge = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]])
    return np.sort(np.unique(edge, axis=0, return_counts=True)[1])


def test_two_welded_sheets_build_the_mesh_of_one(ws):
    whole = ws.scene("whole").build(quiet=True)
    welded = ws.welded().build(quiet=True)
    assert len(welded._vert[1]) == len(whole._vert[1])
    assert triangles(welded) == triangles(whole)
    # The seam edges are shared by two triangles, which is what gives the
    # solver a bending hinge there.
    assert np.array_equal(edge_uses(welded), edge_uses(whole))
    assert len(welded._stitch_ind) == 0
    left = np.asarray(welded._map_by_name["left"])
    right = np.asarray(welded._map_by_name["right"])
    assert np.array_equal(left[LEFT_SEAM], right[RIGHT_SEAM])


def test_a_welded_scene_built_again_keeps_its_vertex_order(ws):
    # Two pieces of a welded seam share a vertex, so the order of the saved
    # frames does not come back as the build's own input. The same scene must
    # number its vertices the same, or an update could not keep its frames.
    rows, scene = 40, ws.scene()
    for k, xs in enumerate((LEFT, RIGHT)):
        vert, face = sheet(xs, rows)
        name = np.arange(len(vert)) * 47 % len(vert)
        far = np.empty_like(vert)
        far[name] = vert
        ws.asset.add.tri(f"far{k}", far, name[face].astype(np.uint32))
        scene.add(f"far{k}", f"far{k}")
    name = np.arange(3 * rows) * 47 % (3 * rows)
    scene.cross_stitch(
        "far0", "far1", *rows_of(name[2 * rows:], name[:rows]), weld=True)
    first = scene.build(quiet=True)
    again = scene.build(quiet=True, vertex_order=first._map_by_name)
    assert again._has_vertex_order(first._map_by_name)


def test_objects_placed_apart_are_welded_where_they_stand(ws):
    ws.asset.add.tri("right0", *sheet(RIGHT, shift=-0.6))
    scene = ws.scene("left", "right0")
    scene.select("right0").at(0.6, 0.0, 0.0)
    scene.cross_stitch("left", "right0", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    whole = ws.scene("whole").build(quiet=True)
    assert triangles(scene.build(quiet=True)) == triangles(whole)


def test_a_small_gap_closes_to_the_middle(ws):
    ws.asset.add.tri("near", *sheet(RIGHT, shift=0.02))
    scene = ws.scene("left", "near")
    scene.cross_stitch("left", "near", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    fixed = scene.build(quiet=True)
    seam = np.asarray(fixed._map_by_name["left"])[LEFT_SEAM]
    assert np.allclose(fixed.vertex(True)[seam][:, 0], 0.61, atol=1e-6)


def cut_sheet(ws):
    """The whole sheet, cut along the seam within one object. Returns the
    vertices on the other side of the cut."""
    (lv, lf), (rv, rf) = sheet(LEFT), sheet(RIGHT)
    ws.asset.add.tri("cut", np.vstack([lv, rv]), np.vstack([lf, rf + len(lv)]))
    return RIGHT_SEAM + len(lv)


def test_a_seam_within_one_object_is_welded(ws):
    other = cut_sheet(ws)
    ws.asset.add.stitch("seam", (
        np.stack([LEFT_SEAM, other, other, other], axis=1),
        np.tile([1.0, 1.0, 0.0, 0.0], (ROWS, 1)),
    ))
    scene = ws.scene("cut")
    scene.select("cut").stitch("seam").param.set("stitch-weld", 1.0)
    fixed = scene.build(quiet=True)
    whole = ws.scene("whole").build(quiet=True)
    assert triangles(fixed) == triangles(whole)
    assert len(fixed._stitch_ind) == 0


def test_stitch_lines_on_both_sides_of_a_weld_share_its_edges(ws):
    scene = ws.scene("left", "right")
    for name, seam in (("left", LEFT_SEAM), ("right", RIGHT_SEAM)):
        scene.select(name).set_stitch_lines(np.column_stack([seam[:-1], seam[1:]]), 0, stretch=1.0)
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    fixed = scene.build(quiet=True)
    edge, line = np.sort(fixed._line_edge, axis=1), fixed._line_id
    half = ROWS - 1
    assert np.array_equal(edge[:half], edge[half:])
    assert len(set(line[:half].tolist())) == len(set(line[half:].tolist())) == 1 and line[0] != line[half]


def test_one_stitch_line_on_both_sides_of_a_weld_is_refused(ws):
    other = cut_sheet(ws)
    ws.asset.add.stitch("seam", (
        np.stack([LEFT_SEAM, other, other, other], axis=1),
        np.tile([1.0, 1.0, 0.0, 0.0], (ROWS, 1)),
    ))
    sides = [np.column_stack([s[:-1], s[1:]]) for s in (LEFT_SEAM, other)]
    for lines, refused in (([0] * 3 + [1] * 3, False), (0, True)):
        scene = ws.scene("cut")
        scene.select("cut").stitch("seam").param.set("stitch-weld", 1.0)
        scene.select("cut").set_stitch_lines(np.vstack(sides), lines, stretch=1.0)
        if refused:
            with pytest.raises(ValueError, match="both sides"):
                scene.build(quiet=True)
        else:
            scene.build(quiet=True)


def test_a_shell_beside_the_weld_keeps_its_place(ws):
    ws.asset.add.tri("other", *sheet([3.0, 3.3]))
    scene = ws.scene("left", "other", "right")
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    fixed = scene.build(quiet=True)
    placed = fixed.vertex(True)[np.asarray(fixed._map_by_name["other"])]
    assert np.allclose(placed, sheet([3.0, 3.3])[0], atol=1e-6)
    used = np.unique(np.concatenate([np.asarray(m) for m in fixed._map_by_name.values()]))
    assert np.array_equal(used, np.arange(len(fixed._vert[1])))


def test_a_seam_vertex_takes_the_mean_velocity(ws):
    scene = ws.welded()
    scene.select("left").velocity(1.0, 0.0, 0.0)
    scene.select("right").velocity(0.0, 0.0, 3.0)
    fixed = scene.build(quiet=True)
    left = np.asarray(fixed._map_by_name["left"])
    assert np.allclose(fixed._vel[left[LEFT_SEAM]], [0.5, 0.0, 1.5])
    assert np.allclose(fixed._vel[left[0]], [1.0, 0.0, 0.0])


def test_a_seam_vertex_is_drawn_with_either_object(ws):
    for hidden, shown in (("left", "right"), ("right", "left")):
        scene = ws.welded()
        scene.select(hidden).invisible()
        fixed = scene.build(quiet=True)
        assert not fixed._invisible_vert[np.asarray(fixed._map_by_name[shown])].any()
        assert fixed._invisible_vert.sum() == 2 * ROWS


def test_an_unwelded_stitch_stays_a_spring(ws):
    ws.asset.add.tri("near", *sheet(RIGHT, shift=0.02))
    scene = ws.scene("left", "near")
    scene.cross_stitch("left", "near", *rows_of(LEFT_SEAM, RIGHT_SEAM))
    fixed = scene.build(quiet=True)
    assert len(fixed._stitch_ind) == ROWS
    assert len(fixed._vert[1]) == 6 * ROWS


def test_a_weld_to_a_rod_is_refused_at_the_call(ws):
    ws.asset.add.rod("cord", np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
                     np.array([[0, 1]], dtype=np.uint32))
    scene = ws.scene("left", "cord")
    with pytest.raises(ValueError, match="'cord' is not a shell"):
        scene.cross_stitch("left", "cord", *rows_of([0], [0]), weld=True)


def test_an_open_seam_is_refused(ws):
    ws.asset.add.tri("far", *sheet(RIGHT, shift=0.2))
    scene = ws.scene("left", "far")
    scene.cross_stitch("left", "far", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    with pytest.raises(ValueError, match="do not start together"):
        scene.build(quiet=True)


def test_two_stitches_to_one_vertex_are_refused(ws):
    other = cut_sheet(ws)
    scene = ws.scene("cut", "right")
    scene.cross_stitch("cut", "right", *rows_of(
        [*LEFT_SEAM, *other], [*RIGHT_SEAM, *RIGHT_SEAM]), weld=True)
    with pytest.raises(ValueError, match="stitched to several vertices"):
        scene.build(quiet=True)


def test_a_finer_side_is_refused_as_a_crack(ws):
    fine = 2 * ROWS - 1
    ws.asset.add.tri("fine", *sheet(RIGHT, rows=fine))
    scene = ws.scene("left", "fine")
    scene.cross_stitch(
        "left", "fine", *rows_of(LEFT_SEAM, np.arange(0, fine, 2)), weld=True)
    with pytest.raises(ValueError, match="vertices between two welded ones"):
        scene.build(quiet=True)


def test_sheets_lying_on_each_other_are_refused(ws):
    ws.asset.add.tri("copy", *sheet(LEFT))
    scene = ws.scene("left", "copy")
    every = np.arange(3 * ROWS)
    scene.cross_stitch("left", "copy", *rows_of(every, every), weld=True)
    with pytest.raises(ValueError, match="lie on each other"):
        scene.build(quiet=True)


def test_a_third_sheet_on_the_seam_is_refused(ws):
    up = sheet(RIGHT)[0]
    up = np.stack([np.full(len(up), 0.6), up[:, 0] - 0.6, up[:, 2]], axis=1)
    ws.asset.add.tri("up", up, sheet(RIGHT)[1])
    scene = ws.welded()
    scene.add("up", "up")
    scene.cross_stitch("left", "up", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    with pytest.raises(ValueError, match="more than two triangles"):
        scene.build(quiet=True)


def test_saved_states_refuse_another_vertex_count(tmp_path):
    out, info = tmp_path / "output", tmp_path / "info.toml"
    out.mkdir()
    info.write_text("[count]\nvert = 24\nrod = 0\n", encoding="utf-8")
    assert resume_vertex_refusal(str(out), str(info), 20) is None
    (out / "state_3.bin.gz").write_bytes(b"")
    assert resume_vertex_refusal(str(out), str(info), 24) is None
    assert "welded or unwelded" in resume_vertex_refusal(str(out), str(info), 20)


def folds(fixed):
    """The rest angle in degrees of each folded edge, by its two vertices."""
    return {tuple(sorted(e)): round(float(np.degrees(a)), 3)
            for e, a in zip(fixed._fold_edge.tolist(), fixed._fold_angle)}


def test_a_welded_seam_rests_at_its_angles(ws):
    scene = ws.welded()
    assert len(scene.build(quiet=True)._fold_edge) == 0
    scene = ws.scene("left", "right")
    angle = np.linspace(0.0, 90.0, len(LEFT_SEAM))
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True, bend_angle=angle)
    fixed = scene.build(quiet=True)
    at = np.asarray(fixed._map_by_name["left"])[LEFT_SEAM].tolist()
    want = {tuple(sorted((a, b))): round(float((x + y) / 2), 3)
            for a, b, x, y in zip(at, at[1:], angle, angle[1:])}
    assert folds(fixed) == want


def test_a_seam_within_one_object_welds_and_folds_by_a_cross_stitch(ws):
    other = cut_sheet(ws)
    scene = ws.scene("cut")
    scene.cross_stitch("cut", "cut", *rows_of(LEFT_SEAM, other), weld=True, bend_angle=45.0)
    fixed = scene.build(quiet=True)
    assert set(folds(fixed).values()) == {45.0}
    assert len(folds(fixed)) == ROWS - 1
    assert triangles(fixed) == triangles(ws.scene("whole").build(quiet=True))


def test_a_fold_between_sides_wound_apart_is_refused(ws):
    vert, face = sheet(RIGHT)
    ws.asset.add.tri("flipped", vert, face[:, ::-1])
    scene = ws.scene("left", "flipped")
    scene.cross_stitch("left", "flipped", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True, bend_angle=45.0)
    with pytest.raises(ValueError, match="Flip one side"):
        scene.build(quiet=True)


def test_a_dart_folds_up_to_its_tip(ws):
    # The whole sheet cut from its border to the vertex at row 1, which both
    # sides keep: no stitch names it, and the last edge runs to it.
    vert, face = sheet(WHOLE)
    cut = LEFT_SEAM[2:]
    twin = len(vert) + np.arange(len(cut))
    right = vert[face].mean(axis=1)[:, 0] > 0.6
    for a, b in zip(cut, twin):
        face[right] = np.where(face[right] == a, b, face[right])
    ws.asset.add.tri("dart", np.vstack([vert, vert[cut]]), face)
    scene = ws.scene("dart")
    scene.cross_stitch("dart", "dart", *rows_of(cut, twin), weld=True, bend_angle=[20.0, 40.0])
    fixed = scene.build(quiet=True)
    at = np.asarray(fixed._map_by_name["dart"])[LEFT_SEAM].tolist()
    assert folds(fixed) == {tuple(sorted(at[1:3])): 20.0, tuple(sorted(at[2:4])): 30.0}


def test_each_welded_piece_hands_its_triangles_its_own_pattern(ws):
    # A shell and a rod beside them, so that no numbering is the piece's own.
    ws.asset.add.tri("first", *sheet([3.0, 3.3]))
    ws.asset.add.rod("cord", np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]),
                     np.array([[0, 1]], dtype=np.uint32))
    scene = ws.scene("cord", "first", "left", "right")
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    # The right one is cut smaller, turned a quarter and laid elsewhere.
    cut = 0.9 * sheet(RIGHT)[0][:, [2, 1, 0]] + (5.0, 0.0, 0.0)
    scene.select("right").set_rest_vert(cut)
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "export"
    fixed.export_fixed(str(out), delete_exist=True)
    assert "has_rest_vert = false" in (out / "info.toml").read_text(encoding="utf-8")
    face = np.fromfile(out / "bin" / "rest_corner_face.bin", dtype=np.uint32)
    corner = np.fromfile(out / "bin" / "rest_corner.bin").reshape(-1, 3, 3)
    local = sheet(RIGHT)[1]
    assert np.array_equal(
        np.asarray(fixed._tri)[face], np.asarray(fixed._map_by_name["right"])[local])
    np.testing.assert_allclose(corner, cut[local], atol=1e-12)


@pytest.mark.parametrize("half, seam", [("left", LEFT_SEAM), ("right", RIGHT_SEAM)])
def test_a_flap_on_a_welded_seam_names_the_piece_it_is_sewn_to(ws, half, seam):
    flat, face = sheet([0.0, 0.3])
    ws.asset.add.tri("flap", flat[:, [1, 0, 2]] + (0.6, 0.01, 0.0), face)
    ws.asset.add.tri("first", *sheet([3.0, 3.3]))
    scene = ws.scene("first", "left", "flap", "right")
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    scene.cross_stitch("flap", half, *rows_of(RIGHT_SEAM, seam), bend=True)
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "export"
    fixed.export_fixed(str(out), delete_exist=True)
    own = np.fromfile(out / "bin" / "unwelded_face.bin", dtype=np.uint32).reshape(-1, 3)
    rows = np.fromfile(out / "bin" / "unwelded_stitch.bin", dtype=np.uint32).reshape(-1, 6)
    built = np.asarray(fixed._tri)
    assert own.shape == built.shape and len(rows) == ROWS
    # Each number stands for one vertex of the built mesh.
    solved = dict(zip(own.ravel().tolist(), built.ravel().tolist()))
    assert [solved[v] for v in own.ravel().tolist()] == built.ravel().tolist()
    maps = {name: np.asarray(m) for name, m in fixed._map_by_name.items()}
    assert [solved[v] for v in rows[:, 0].tolist()] == maps["flap"][RIGHT_SEAM].tolist()
    assert [solved[v] for v in rows[:, 3].tolist()] == maps[half][seam].tolist()
    # The stitched edges end one piece, the one named.
    beside = [f for f in range(len(own)) if len(set(own[f]) & set(rows[:, 3])) == 2]
    assert len(beside) == ROWS - 1
    assert {tuple(sorted(built[f].tolist())) for f in beside} <= {
        tuple(sorted(maps[half][f].tolist())) for f in sheet(LEFT)[1]}


def test_a_stitch_that_joins_keeps_its_seam_where_a_weld_drops_another(ws):
    flat, face = sheet([0.0, 0.3])
    ws.asset.add.tri("flap", flat[:, [1, 0, 2]] + (0.6, 0.01, 0.0), face)
    scene = ws.scene("left", "right", "flap")
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    # The weld makes both ends of this one the same vertex.
    scene.cross_stitch("left", "right", *rows_of(LEFT_SEAM[:1], RIGHT_SEAM[:1]))
    scene.cross_stitch("flap", "left", *rows_of(RIGHT_SEAM, LEFT_SEAM), join=True, bend_angle=30.0)
    fixed = scene.build(quiet=True)
    assert fixed._stitch_join.tolist() == [[3, row] for row in range(ROWS)]
    np.testing.assert_allclose(np.degrees(fixed._stitch_bend_angle), 30.0, rtol=1e-6)


def test_an_angle_on_a_joining_seam_wound_apart_is_refused(ws):
    vert, face = sheet(RIGHT)
    ws.asset.add.tri("flipped", vert, face[:, ::-1])
    for angle in (0.0, 45.0):
        scene = ws.scene("left", "flipped")
        scene.select("flipped").at(0.1, 0.0, 0.0)
        scene.cross_stitch("left", "flipped", *rows_of(LEFT_SEAM, RIGHT_SEAM), join=True, bend_angle=angle)
        if angle:
            with pytest.raises(ValueError, match="Flip one side"):
                scene.build(quiet=True)
        else:
            scene.build(quiet=True)


def test_a_welded_scene_without_a_bending_stitch_writes_no_unwelded_faces(ws):
    out = SCRATCH_ROOT / "export"
    ws.welded().build(quiet=True).export_fixed(str(out), delete_exist=True)
    assert not (out / "bin" / "unwelded_face.bin").exists()


def test_a_welded_piece_that_cannot_rest_as_asked_is_refused(ws):
    scene = ws.welded()
    world = scene.select("right").vertex(True)
    scene.select("right").set_rest_vert_anim([0.0, 1.0], [world, 0.9 * world])
    with pytest.raises(ValueError, match="not on a moving one"):
        scene.build(quiet=True)

    # Within the limit as drawn, past it once the seam is closed.
    ws.asset.add.tri("near", *sheet(RIGHT, shift=0.04))
    scene = ws.scene("left", "near")
    scene.cross_stitch("left", "near", *rows_of(LEFT_SEAM, RIGHT_SEAM), weld=True)
    near = scene.select("near")
    near.param.set("strain-limit", 0.05)
    near.set_rest_vert(near.vertex(True))
    with pytest.raises(ValueError, match="past the strain limit"):
        scene.build(quiet=True)
