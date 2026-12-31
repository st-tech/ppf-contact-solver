# File: overlay.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import contextlib

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ..state import iterate_active_object_groups
from ...core import stitch_cache
from ...core.client import forget_report_scene, reports_describe
from ...core import edit_sync
from ...core.uuid_registry import get_object_uuid, object_index
from ...models.groups import get_addon_data

from .overlay_geometry import (
    DirectionPreviewManager,
    _build_collider_batches,
    _build_hold_batches,
    _build_operation_batches,
    _build_pdrd_hinge_batches,
    _build_pin_data,
    _build_rod_batches,
    _build_rotation_lock_batches,
    _build_snap_batches,
    _build_translation_lock_batches,
    _build_violation_batches,
    _build_velocity_arrow_batches,
    _resolve_scene_dyn_params,
)
from .overlay_geometry.pins import (
    begin_members_draw,
    forget_memberships,
    members_epoch,
    note_geometry_update,
    note_object_update,
    stop_members_read,
)
from ...core import edit_record, start_marks
from .overlay_labels import draw_overlay_labels

# Global overlay handler
overlay_handler = None

# Module-level cache for overlay draw data
_overlay_cache = {
    "version": -1,
    "frame": -1,
    # Per-builder cache keys for the three scene-topology builders (rod, pin,
    # snap). Each promotes its OWN key, so one builder cannot force the other
    # two to rebuild every redraw. See ``_rebuild_cached`` for why a FAILING
    # builder promotes its key too.
    "rod_key": None,
    "pin_key": None,
    "snap_key": None,
    # builder name -> repr of the last reported exception, so a persistent
    # failure is reported once rather than once per frame.
    "failures": {},
    # Keys used by view-distance-dependent builders. Stored separately so a
    # zoom-only change only rebuilds the view-scaled batches, not the
    # scene-topology batches.
    "view_distance": 0.0,
    "view_version": -1,
    "view_frame": -1,
    "rod_batches": [],
    "snap_batches": [],
    "snap_points": [],
    "pin_data": [],
    "hold_batches": [],
    "direction_labels": [],
    "direction_batches": [],
    "op_batches": [],
    # ``members_epoch`` the pin operations were built at.
    "members_epoch": -1,
    "op_labels": [],
    "collider_batches": [],
    "velocity_batches": [],
    "velocity_labels": [],
    # The force field's Visualize arrows and the key they were built for
    # (`overlay_geometry.force_field.force_field_key` plus the view scale).
    "force_field_key": None,
    "force_field_batches": [],
    # The Flow View's drawing (`overlay_geometry.flow_view.FlowDrawing`) and
    # the key it was built for (`flow_view_key`).
    "flow_view_key": None,
    "flow_view": None,
    # What its slice cuts of the objects (`FlowObjects`), likewise.
    "flow_objects_key": None,
    "flow_objects": None,
    # The same of Show Grid.
    "fluid_grid_key": None,
    "fluid_grid": None,
    "translation_lock_batches": [],
    "rotation_lock_batches": [],
    "violation_batches": [],
    "violation_labels": [],
    "violation_source": None,
    "exemption_batches": [],
    "exemption_labels": [],
    "exemption_source": None,
    "start_batches": [],
    "start_labels": [],
    "start_source": None,
}

def exemptions_to_draw(scene, exemptions):
    """The Allow Existing Intersections records to draw on this frame.

    All of them on the frame the simulation starts from, and none on any
    other: the records are START-POSE geometry, so on a later frame the cloth
    has moved and the highlight would float where it used to be. The one rule
    the draw handler applies, kept apart from it so it can be checked without a
    GPU context.
    """
    from ...core.encoder import resolve_start_frame_or_default
    if not exemptions:
        return []
    if scene.frame_current != resolve_start_frame_or_default(scene):
        return []
    return exemptions


# Zoom delta that triggers rebuild of view-scaled batches.
_VIEW_DISTANCE_TOL = 0.05

# On-screen point sizes for the POINTS overlays drawn at the uniform draw site.
# These tuples intentionally carry no per-point size, so the size is applied
# here via the shader uniform.
_OP_POINT_SIZE = 8.0
_VIOLATION_POINT_SIZE = 16.0

_direction_manager = DirectionPreviewManager()


def _rebuild_cached(name, key, build, *, on_fail=None):
    """Run one scene-topology overlay builder at most once per *key*.

    Returns True when *build* ran and succeeded on this call.

    A builder that RAISES still promotes its key, which is the load-bearing
    part. Re-running a builder over unchanged scene state cannot change the
    outcome, but it does re-pay the full build cost, and these builders are
    expensive: ``_build_pin_data`` resolves pin vertex groups through
    ``get_vertices_in_group``, an O(verts x groups) walk that costs a few
    hundred milliseconds on a rigged character (70 vertex groups over 6.4k
    vertices). Retrying it on every viewport draw is therefore a permanent
    frame cost for as long as the failing condition holds, and since that
    condition typically lives in the saved scene, reopening the file does not
    clear it. A builder is retried only when the scene state changes, the one
    circumstance under which the outcome can differ.

    The condition to expect is an edit that changes a mesh's vertex count.
    Blender maintains its own vertex groups across such an edit, so the pin
    groups stay valid, but the addon's derived per-vertex caches do not: a PC2
    display cache and a captured STATIC deformation are both sized for the old
    vertex count, and the pin builder reads them.

    Each failure is reported ONCE per distinct (builder, exception) rather than
    once per frame, so a persistent fault is visible without flooding the
    console.

    *on_fail* empties what the builder fills: the key is promoted, so what the
    last build left would be drawn, for another scene or for objects since
    edited, until the scene state changes.
    """
    key_name = name + "_key"
    if _overlay_cache[key_name] == key:
        return False
    try:
        build()
    except Exception as exc:
        signature = repr(exc)
        if _overlay_cache["failures"].get(name) != signature:
            _overlay_cache["failures"][name] = signature
            print(
                f"[ppf] overlay builder '{name}' failed: {signature}. "
                f"Skipping it until the scene changes, so it cannot rebuild "
                f"every redraw. If this followed an edit that changed a "
                f"vertex count, that object's display cache and captured "
                f"deformation are sized for the old count: clear them and "
                f"re-run Transfer."
            )
        if on_fail is not None:
            on_fail()
        _overlay_cache[key_name] = key
        return False
    _overlay_cache["failures"].pop(name, None)
    _overlay_cache[key_name] = key
    return True


# Per point overlay ("snap", "pin"): the point set its batches were built
# from, which of its points were in front of the camera, and the batches. The
# batches hold positions only, so a redraw or a view change that leaves every
# point on its side of the camera (a panel or timer redraw, an orbit, a second
# 3D view) reuses them instead of uploading the points again. The point sets
# are replaced, never edited in place, whenever a builder runs, so the set's
# identity names its contents.
_point_batch_cache: dict[str, tuple] = {}


def _draw_point_overlay(name, points, clip_matrix):
    """Draw one point overlay's ``PointSet`` as dots.

    POINT_UNIFORM_COLOR (not UNIFORM_COLOR + point_size_set): Metal has no
    fixed-function point size, so on Blender 5.x macOS the state setter is a
    no-op and points render at 1 px. The point shader writes gl_PointSize from
    its `size` uniform on both backends.

    Only points behind the camera (clip.w <= 0 in OpenGL convention) are
    dropped; without this they render as oversized degenerate dots under
    program_point_size. The GPU handles frustum clipping for points that are
    in front but outside the XY viewport, so we intentionally do NOT reject on
    |ndc.xy| > 1 or on ndc.z: Blender's window_matrix is OpenGL-style with
    ndc.z in [-1, 1], and a [0, 1] range would silently drop any point in the
    front half of the frustum.
    """
    shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    gpu.state.program_point_size_set(True)

    groups = points.groups()
    w = np.array(clip_matrix[3], dtype=np.float32)
    front = [
        positions @ w[:3] + w[3] > 0 for positions in groups.values()
    ]
    cached = _point_batch_cache.get(name)
    if (
        cached is not None
        and cached[0] is points
        and all(map(np.array_equal, cached[1], front))
    ):
        batches = cached[2]
    else:
        batches = [
            (batch_for_shader(shader, "POINTS", {"pos": positions[mask]}),
             size, color)
            for ((size, color), positions), mask
            in zip(groups.items(), front, strict=True)
            if mask.any()
        ]
        _point_batch_cache[name] = (points, front, batches)

    for batch, size, color in batches:
        shader.bind()
        shader.uniform_float("color", color)
        shader.uniform_float("size", size)
        batch.draw(shader)

    gpu.state.program_point_size_set(False)
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set("NONE")


def _draw_depth_tested_batches(batches):
    """Draw ``(batch, color)`` pairs blended and depth-tested against the
    scene, writing depth."""
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    for batch, color in batches:
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)
    gpu.state.blend_set("NONE")


def _draw_batches_without_depth_write(batches, depth_test):
    """Draw ``(batch, color)`` pairs blended under *depth_test* without
    writing depth, then restore depth testing and writing."""
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set(depth_test)
    gpu.state.depth_mask_set(False)
    for batch, color in batches:
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set("NONE")


def _draw_mixed_batches(batches, point_size):
    """Draw ``(batch, primitive, color)`` triples on top of the scene: TRIS
    with UNIFORM_COLOR, POINTS with POINT_UNIFORM_COLOR at *point_size*
    (Metal point size, see ``_draw_point_overlay``)."""
    tri_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    point_shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    gpu.state.depth_mask_set(False)
    gpu.state.program_point_size_set(True)

    for batch, prim_type, color in batches:
        if prim_type == "POINTS":
            point_shader.bind()
            point_shader.uniform_float("color", color)
            point_shader.uniform_float("size", point_size)
            batch.draw(point_shader)
        else:
            tri_shader.bind()
            tri_shader.uniform_float("color", color)
            batch.draw(tri_shader)

    gpu.state.program_point_size_set(False)
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(True)
    gpu.state.blend_set("NONE")


# A draw writes no object, so every lookup by UUID in it shares one walk.
@edit_sync.drawing()
@object_index()
def draw_overlay_callback():
    """Draw overlay for ROD objects and pin vertices"""
    context = bpy.context
    scene = context.scene
    if context.screen is None:
        return
    view_3d = None

    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            view_3d = area
            break

    if not view_3d:
        return

    try:
        vis_state = get_addon_data(scene).state
    except Exception:
        vis_state = None
    hide_pins = bool(getattr(vis_state, "hide_pins", False))
    hide_arrows = bool(getattr(vis_state, "hide_arrows", False))
    hide_snaps = bool(getattr(vis_state, "hide_snaps", False))
    hide_pin_operations = bool(getattr(vis_state, "hide_pin_operations", False))

    # NOTE: previous versions of this draw callback forced
    # ``space.shading.color_type = "OBJECT"`` whenever any group had
    # ``show_overlay_color`` on, so users picking Material / Random /
    # Vertex / Texture / Single in Solid shading would have their
    # choice snapped back on the next redraw. The per-object overlay
    # tint (``obj.color = group.color`` in ``apply_object_overlays``)
    # is still applied, but the viewport shading mode is now the
    # user's decision: if they want to see the overlay tints they
    # pick Solid + Object themselves.

    # Get matrices
    region = view_3d.spaces.active.region_3d

    # Get view and projection matrices
    view_matrix = region.view_matrix
    projection_matrix = region.window_matrix

    # --- Cache invalidation ---
    # The scene is part of the key: every scene keeps its own
    # overlay_version, so two scenes can hold the same version on the same
    # frame, and switching the window between them must not draw the other
    # scene's batches.
    try:
        version = (
            scene.session_uid,
            get_addon_data(scene).state.overlay_version,
            _object_update_epoch[0],
            _history_epoch[0],
        )
    except Exception:
        version = (scene.session_uid, 0, _object_update_epoch[0],
                   _history_epoch[0])
    frame = scene.frame_current
    view_distance = region.view_distance
    cached_view_distance = _overlay_cache["view_distance"]
    # An object in Edit Mode owns its vertex positions via BMesh, and the
    # builders read them there. Blender reports every step of a vertex drag
    # and every edit of the mesh as an update of the object, which
    # ``_object_update_epoch`` counts, so the dots follow the drag; a redraw
    # with no edit behind it (the mouse over a button) builds nothing. Which
    # pinned meshes are edited is part of the key, as the source of their
    # positions changes with it.
    # Iterate the objects actually in Edit Mode (``objects_in_mode`` is
    # usually empty, occasionally one, never the whole scene) and test
    # membership against the assigned set, rather than walking every
    # assigned object and resolving it per redraw. A quiet redraw on a
    # large scene then pays O(objects-in-edit) instead of O(assigned),
    # which is the difference between a free check and ~46ms on a
    # 1.6k-object net.
    edited_pinned: tuple = ()
    edited = [
        ob for ob in getattr(context, "objects_in_mode", ())
        if ob.type == "MESH" and ob.mode == "EDIT"
    ]
    if edited:
        pinned_uuids = {
            obj_ref.uuid
            for grp in iterate_active_object_groups(scene)
            if grp.object_type != "STATIC"
            for obj_ref in grp.assigned_objects
            if obj_ref.included and obj_ref.uuid
        }
        edited_pinned = tuple(sorted(
            ob.session_uid for ob in edited
            if get_object_uuid(ob) in pinned_uuids
        ))
    # One key shared by the three scene-topology builders, compared per
    # builder so a failure in one does not drag the others into a per-redraw
    # rebuild (see ``_rebuild_cached``).
    scene_key = (version, frame, edited_pinned)
    # The pin dots and the pin operations also change when a sliced read of
    # vertex group members has finished.
    read_epoch = members_epoch()
    pin_key = (scene_key, read_epoch)
    members_changed = _overlay_cache["members_epoch"] != read_epoch
    begin_members_draw(reread=not members_changed)
    rod_needs_rebuild = (
        _overlay_cache["rod_key"] != scene_key
        or _overlay_cache["pin_key"] != pin_key
        or _overlay_cache["snap_key"] != scene_key
    )
    # View-scaled batches also need to refresh on zoom.
    view_needs_rebuild = (
        rod_needs_rebuild
        or version != _overlay_cache["view_version"]
        or frame != _overlay_cache["view_frame"]
        or cached_view_distance <= 0.0
        or abs(view_distance - cached_view_distance)
           > _VIEW_DISTANCE_TOL * cached_view_distance
    )
    # Fetched lazily by the first rebuild block that needs it and reused by
    # the later ones, so a quiet redraw (no rebuild fires) makes zero calls
    # while a rebuild frame fetches the (identical) depsgraph exactly once.
    depsgraph = None
    if rod_needs_rebuild:
        if depsgraph is None:
            depsgraph = context.evaluated_depsgraph_get()

        # [feature] overlay:rods
        def _rebuild_rod():
            _overlay_cache["rod_batches"] = _build_rod_batches(scene, depsgraph)

        # [feature] overlay:pins
        def _rebuild_pin():
            _overlay_cache["pin_data"] = _build_pin_data(
                scene, depsgraph, defer=True)
            _overlay_cache["hold_batches"] = _build_hold_batches(scene, depsgraph, version)

        # [feature] overlay:snaps
        def _rebuild_snap():
            # Snap batches: prefer the PC2 cache, else sample the evaluated
            # mesh (via depsgraph) so stitch endpoints track modifier
            # deformation instead of drawing at the rest/bind pose.
            (
                _overlay_cache["snap_batches"],
                _overlay_cache["snap_points"],
            ) = _build_snap_batches(scene, depsgraph)

        # Each builder promotes its own key, so a failure in one does not force
        # the other two to rebuild on every redraw.
        def _no_rod():
            _overlay_cache["rod_batches"] = []

        def _no_pin():
            _overlay_cache["pin_data"] = []
            _overlay_cache["hold_batches"] = []

        def _no_snap():
            _overlay_cache["snap_batches"] = []
            _overlay_cache["snap_points"] = []

        _rebuild_cached("rod", scene_key, _rebuild_rod, on_fail=_no_rod)
        _rebuild_cached("pin", pin_key, _rebuild_pin, on_fail=_no_pin)
        _rebuild_cached("snap", scene_key, _rebuild_snap, on_fail=_no_snap)

        # Kept in step for any reader that inspects the legacy shared key.
        _overlay_cache["version"] = version
        _overlay_cache["frame"] = frame

    rod_batches = _overlay_cache["rod_batches"]
    snap_batches = _overlay_cache["snap_batches"]
    snap_points = _overlay_cache["snap_points"]

    if rod_batches:
        _draw_depth_tested_batches(rod_batches)

    if snap_batches and not hide_snaps:
        _draw_depth_tested_batches(snap_batches)

    # The two point overlays share one projection, so it is formed once per
    # draw rather than once per point.
    clip_matrix = projection_matrix @ view_matrix

    if snap_points and not hide_snaps:
        _draw_point_overlay("snap", snap_points, clip_matrix)

    pin_data = _overlay_cache["pin_data"]

    if _overlay_cache["hold_batches"] and not hide_pins:
        _draw_depth_tested_batches(_overlay_cache["hold_batches"])

    if pin_data and not hide_pins:
        _draw_point_overlay("pin", pin_data, clip_matrix)

    # [feature] overlay:direction_previews
    # --- Direction previews (gravity, wind, etc.) ---
    try:
        if view_needs_rebuild:
            state = get_addon_data(scene).state
            _direction_manager.clear()
            current_frame = scene.frame_current

            gravity, wind_dir, wind_strength = _resolve_scene_dyn_params(
                state, current_frame,
            )

            if state.preview_gravity_direction and not hide_arrows:
                vec = Vector(gravity)
                if vec.length > 1e-6:
                    _direction_manager.add(
                        "Gravity", vec.normalized(), (0.3, 0.5, 1.0),
                        label="Gravity", strength=vec.length, unit="m/s\u00b2",
                        raw_direction=vec.normalized(),
                    )
            if state.preview_wind_direction and not hide_arrows:
                vec = Vector(wind_dir)
                if vec.length > 1e-6 and wind_strength > 1e-6:
                    _direction_manager.add(
                        "Wind", vec.normalized(), (0.3, 1.0, 0.5),
                        label="Wind", strength=wind_strength, unit="m/s",
                        raw_direction=vec.normalized(),
                    )
            # Scale sphere to a fixed fraction of the view distance
            view_radius = view_distance * 0.08
            _overlay_cache["direction_batches"] = (
                _direction_manager.build_batches(radius=view_radius) or []
            )
        preview_batches = _overlay_cache["direction_batches"]
        if preview_batches:
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            gpu.state.blend_set("ALPHA")
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)

            for data in preview_batches:
                # Filled sphere background (semi-transparent)
                shader.bind()
                shader.uniform_float("color", data["fill_color"])
                data["fill_batch"].draw(shader)

                # Sphere wireframe (triangle-based thickness)
                shader.bind()
                shader.uniform_float("color", data["sphere_color"])
                data["sphere_batch"].draw(shader)

                # Arrow shaft (triangle-based thickness)
                shader.bind()
                shader.uniform_float("color", data["arrow_color"])
                data["shaft_batch"].draw(shader)

                # Arrow cone head
                shader.bind()
                shader.uniform_float("color", data["arrow_color"])
                data["cone_batch"].draw(shader)

            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set("NONE")

        # Store label data for 2D text handler
        _overlay_cache["direction_labels"] = preview_batches or []

    except Exception:
        _overlay_cache["direction_labels"] = []
        _overlay_cache["direction_batches"] = []

    # [feature] overlay:operation_overlays
    # --- Operation overlays (spin circle, move_by/scale trajectories) ---
    if view_needs_rebuild or members_changed:
        _overlay_cache["members_epoch"] = read_epoch
        try:
            if hide_pin_operations:
                op_batches, op_labels = [], []
            else:
                if depsgraph is None:
                    depsgraph = context.evaluated_depsgraph_get()
                op_batches, op_labels = _build_operation_batches(
                    scene, depsgraph, view_distance, defer=True,
                )
            # PDRD hinge axle gizmos. Drawn at the same TRIS site as pin
            # operations but independent of `hide_pin_operations`: a hinge is
            # a structural joint, not a pin op.
            try:
                if depsgraph is None:
                    depsgraph = context.evaluated_depsgraph_get()
                h_batches, h_labels = _build_pdrd_hinge_batches(
                    scene, depsgraph, view_distance,
                )
                op_batches = op_batches + h_batches
                op_labels = op_labels + h_labels
            except Exception:
                pass
            _overlay_cache["op_batches"] = op_batches
            _overlay_cache["op_labels"] = op_labels
        except Exception:
            _overlay_cache["op_batches"] = []
            _overlay_cache["op_labels"] = []

    op_batches = _overlay_cache["op_batches"]
    if op_batches:
        _draw_mixed_batches(op_batches, _OP_POINT_SIZE)

    # [feature] overlay:invisible_collider_previews
    # --- Invisible collider previews ---
    if view_needs_rebuild:
        try:
            _overlay_cache["collider_batches"] = _build_collider_batches(view_distance)
        except Exception:
            _overlay_cache["collider_batches"] = []

    collider_batches = _overlay_cache["collider_batches"]
    if collider_batches:
        _draw_batches_without_depth_write(collider_batches, "LESS_EQUAL")

    # [feature] overlay:violation_highlights
    # --- Violation highlights ---
    #
    # Keyed on the state's own violations list, held here so its identity
    # cannot pass to another list, and on its contents, so a poll repeating
    # the same violations rebuilds nothing. The batches are a function of the
    # records alone. ``communicator.info`` copies the list on every call, so
    # an id of the copy names nothing: it changes on every redraw, which
    # rebuilds every frame, and one reused by a later copy would keep batches
    # built for violations that had since changed.
    try:
        from ...core.facade import engine as _engine
        v_list = _engine.state.violations
        if v_list and not reports_describe(scene):
            v_list = []
        source = _overlay_cache["violation_source"]
        if v_list is not source:
            _overlay_cache["violation_source"] = v_list
            if v_list != source:
                if v_list:
                    if depsgraph is None:
                        depsgraph = context.evaluated_depsgraph_get()
                    vb, vl = _build_violation_batches(scene, depsgraph, v_list)
                    _overlay_cache["violation_batches"] = vb
                    _overlay_cache["violation_labels"] = vl
                else:
                    _overlay_cache["violation_batches"] = []
                    _overlay_cache["violation_labels"] = []
    except Exception:
        # The list is marked drawn, so it is not built again until it
        # changes: what the last one left would be drawn as if it were this.
        _overlay_cache["violation_batches"] = []
        _overlay_cache["violation_labels"] = []

    # [feature] overlay:allow_existing_intersections
    # --- Allow Existing Intersections: what the build exempted ---
    #
    # The pairs are START-POSE geometry, so they are drawn only while the
    # timeline sits on the frame the simulation starts from; on any other
    # frame the cloth has moved and the highlight would float where it used
    # to be. Keyed, like the violations above, on the list drawn, held here
    # so its records cannot be freed and their ids reused, and on its
    # contents, so a poll returning the same exemptions rebuilds nothing. An
    # id of the first record, held by nothing, let records of a later build
    # land at a freed record's address and keep the old highlight.
    try:
        from ...core.facade import engine as _engine
        e_list = exemptions_to_draw(scene, _engine.state.exemptions)
        if e_list and not reports_describe(scene):
            e_list = []
        e_source = _overlay_cache["exemption_source"]
        if e_list is not e_source:
            _overlay_cache["exemption_source"] = e_list
            if e_list != e_source:
                if e_list:
                    if depsgraph is None:
                        depsgraph = context.evaluated_depsgraph_get()
                    eb, el = _build_violation_batches(scene, depsgraph, e_list)
                    _overlay_cache["exemption_batches"] = eb
                    _overlay_cache["exemption_labels"] = el
                else:
                    _overlay_cache["exemption_batches"] = []
                    _overlay_cache["exemption_labels"] = []
    except Exception:
        _overlay_cache["exemption_batches"] = []
        _overlay_cache["exemption_labels"] = []

    # [feature] overlay:what_check_start_pose_found
    # --- What Check Start Pose found ---
    s_list = start_marks.marked(scene, _object_update_epoch[0])
    if s_list is not _overlay_cache["start_source"]:
        _overlay_cache["start_source"] = s_list
        sb, sl = [], []
        if s_list:
            if depsgraph is None:
                depsgraph = context.evaluated_depsgraph_get()
            sb, sl = _build_violation_batches(scene, depsgraph, s_list)
        _overlay_cache["start_batches"] = sb
        _overlay_cache["start_labels"] = sl

    # Credit: Highlighting self-intersections was requested by VerMaxArts
    # (GitHub issue #46).
    violation_batches = (_overlay_cache["violation_batches"]
                         + _overlay_cache["exemption_batches"]
                         + _overlay_cache["start_batches"])
    if violation_batches:
        _draw_mixed_batches(violation_batches, _VIOLATION_POINT_SIZE)

    # [feature] overlay:per_object_initial_velocity_arrows
    # --- Per-object initial velocity arrows ---
    if view_needs_rebuild:
        try:
            if hide_arrows:
                vel_batches, vel_labels, lock_batches, rot_lock_batches = [], [], [], []
            else:
                vel_batches, vel_labels = _build_velocity_arrow_batches(
                    scene, view_distance,
                )
                lock_batches = _build_translation_lock_batches(
                    scene, view_distance,
                )
                rot_lock_batches = _build_rotation_lock_batches(
                    scene, view_distance,
                )
            _overlay_cache["velocity_batches"] = vel_batches
            _overlay_cache["velocity_labels"] = vel_labels
            _overlay_cache["translation_lock_batches"] = lock_batches
            _overlay_cache["rotation_lock_batches"] = rot_lock_batches
        except Exception:
            _overlay_cache["velocity_batches"] = []
            _overlay_cache["velocity_labels"] = []
            _overlay_cache["translation_lock_batches"] = []
            _overlay_cache["rotation_lock_batches"] = []
        # Promote the view-cache key last, so a failed builder retries next
        # frame rather than freezing stale/empty cached batches.
        _overlay_cache["view_distance"] = view_distance
        _overlay_cache["view_version"] = version
        _overlay_cache["view_frame"] = frame
    # [feature] overlay:force_field_arrows
    # --- Force field arrows (Visualize) ---
    # Keyed on everything the arrows depend on rather than on the overlay
    # version, because moving a field object in the viewport changes the field
    # without touching any addon state.
    try:
        from .overlay_geometry.force_field import (
            build_force_field_batches,
            force_field_key,
        )

        ff_state = get_addon_data(scene).state
        ff_key = force_field_key(scene, ff_state)
        if ff_key is not None:
            ff_key = ff_key + (round(view_distance, 1),)
        if ff_key != _overlay_cache["force_field_key"]:
            # The key is promoted after the build: a failed one retries.
            _overlay_cache["force_field_batches"] = (
                build_force_field_batches(scene, ff_state, view_distance)
                if ff_key is not None else []
            )
            _overlay_cache["force_field_key"] = ff_key
        ff_batches = _overlay_cache["force_field_batches"]
        if ff_batches and not hide_arrows:
            _draw_depth_tested_batches(ff_batches)
    except Exception as exc:
        signature = repr(exc)
        if _overlay_cache["failures"].get("force_field") != signature:
            _overlay_cache["failures"]["force_field"] = signature
            print(f"[ppf] overlay builder 'force_field' failed: {signature}")
        _overlay_cache["force_field_batches"] = []

    # [feature] overlay:flow_view
    # --- Flow View: the Fluid Simulator's air ---
    draw_flow(scene, vis_state, bpy.context.preferences.system.ui_scale)
    # [feature] overlay:fluid_grid
    # --- Fluid Grid: the cells a simulator would start with ---
    _draw_fluid_grid(vis_state)

    try:
        vel_batches = _overlay_cache["velocity_batches"]
        if vel_batches:
            _draw_batches_without_depth_write(vel_batches, "NONE")
    except Exception:
        _overlay_cache["velocity_labels"] = []
    try:
        lock_batches = _overlay_cache["translation_lock_batches"]
        if lock_batches:
            _draw_batches_without_depth_write(lock_batches, "NONE")
    except Exception:
        _overlay_cache["translation_lock_batches"] = []
    try:
        rot_lock_batches = _overlay_cache["rotation_lock_batches"]
        if rot_lock_batches:
            _draw_batches_without_depth_write(rot_lock_batches, "NONE")
    except Exception:
        _overlay_cache["rotation_lock_batches"] = []


def draw_flow(scene, state, scale):
    """Build the Flow View when what it shows has changed, and draw it. A
    failed build is reported once and not tried again until then. *scale* is of
    its lines."""
    from .overlay_geometry.flow_view import (
        build_flow_objects,
        build_flow_view,
        draw_flow_view,
        flow_objects_key,
        flow_view_key,
    )

    if state is None:
        return
    drawn = flow_view_key(scene, state)

    def rebuild(name, key, make):
        def build():
            _overlay_cache[name] = make() if key is not None else None

        def nothing():
            _overlay_cache[name] = None

        _rebuild_cached(name, key, build, on_fail=nothing)
        return _overlay_cache[name]

    objects = rebuild("flow_objects", flow_objects_key(scene, state),
                      lambda: build_flow_objects(scene, state))
    drawing = rebuild("flow_view", drawn, lambda: build_flow_view(scene, state, objects))
    if drawing is not None:
        draw_flow_view(drawing, objects, scale)


def _draw_fluid_grid(state):
    """The same for Show Grid."""
    from .fluid_grid_preview import shown
    from .overlay_geometry.flow_view import build_fluid_grid, draw_flow_view

    if state is None:
        return
    found = shown(bpy.context) if state.fluid_grid_show else None
    key = None
    if found is not None and found.grid is not None:
        # The answer is a new object whenever the grid is another one.
        key = (id(found), state.flow_view_axis, state.flow_view_position)

    def build():
        _overlay_cache["fluid_grid"] = None if key is None else build_fluid_grid(found, state)

    def nothing():
        _overlay_cache["fluid_grid"] = None

    _rebuild_cached("fluid_grid", key, build, on_fail=nothing)
    if _overlay_cache["fluid_grid"] is not None:
        draw_flow_view(_overlay_cache["fluid_grid"], None,
                       bpy.context.preferences.system.ui_scale)


def fluid_grid_drawing():
    """What Show Grid drew last, or None."""
    return _overlay_cache["fluid_grid"]


def flow_view_drawing():
    """What the Flow View drew last, or None."""
    return _overlay_cache["flow_view"]


def flow_view_objects():
    """What its slice cut of the objects, or None."""
    return _overlay_cache["flow_objects"]


# [feature] overlay:labels
def _draw_overlay_labels():
    """Draw text labels for direction previews, operations, and velocity (POST_PIXEL handler)."""
    draw_overlay_labels(_overlay_cache)
    drawing = _overlay_cache["flow_view"]
    if drawing is not None:
        from .overlay_geometry.flow_view import draw_flow_legend

        scene = bpy.context.scene
        draw_flow_legend(drawing, scene, get_addon_data(scene).state)
    grid = _overlay_cache["fluid_grid"]
    if grid is not None:
        from .overlay_geometry.flow_view import draw_grid_legend

        draw_grid_legend(grid, beside=drawing is not None and drawing.drawn)


# Second handler for 2D text labels
_text_handler = None


def register_overlay():
    """Register the overlay drawing handlers"""
    global overlay_handler, _text_handler
    if overlay_handler is None:
        overlay_handler = bpy.types.SpaceView3D.draw_handler_add(
            draw_overlay_callback, (), "WINDOW", "POST_VIEW"
        )
    if _text_handler is None:
        _text_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_overlay_labels, (), "WINDOW", "POST_PIXEL"
        )


def unregister_overlay():
    """Unregister the overlay drawing handlers"""
    global overlay_handler, _text_handler
    if overlay_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(overlay_handler, "WINDOW")
        overlay_handler = None
    if _text_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_text_handler, "WINDOW")
        _text_handler = None


# ``[depth, asked]`` of the ``batched_overlays`` blocks open.
_batch = [0, False]


@contextlib.contextmanager
def batched_overlays():
    """Make the one ``apply_object_overlays`` a body asks for, when it ends.

    Resetting a group writes dozens of properties, and each one's update
    callback applied the overlays: a walk of every object of the file, nine
    of them in a reset (14 ms each with 6000 objects). Nothing between the
    writes reads what they apply.
    """
    _batch[0] += 1
    try:
        yield
    finally:
        _batch[0] -= 1
        if not _batch[0] and _batch[1]:
            _batch[1] = False
            apply_object_overlays()


# Credit: AngryDraconequus reported viewport colors being reverted to white
# (GitHub issue #115).
def apply_object_overlays():
    """Update object colors for addon-managed objects only.

    Previously this walked **every** mesh and curve in the scene and
    unconditionally wrote ``obj.color = (1, 1, 1, 1)`` before applying
    group tints. Triggered on every undo/redo and group operation, the
    reset clobbered colors the user had set on meshes that had nothing
    to do with the add-on (reference assets, third-party tool color
    hints). The fix narrows the write set: only objects whose UUID is
    registered in an active group get their color touched, computed
    from that group's ``show_overlay_color`` + the assignment's
    ``included`` flag + the global ``hide_overlay_colors`` toggle.

    Clearing the color of an object that has LEFT a group is done at the
    point membership ends, by whichever path ends it: the Remove /
    Delete Group / Delete All Groups operators, the MCP group handlers,
    and the ``solver.clear()`` scripting entry point all call
    ``reset_object_display`` on the object while it is still a member.
    That is the last moment the object is the add-on's to write. Nothing
    scans the scene afterwards looking for a stray color, because a
    non-member that the add-on tinted and one the user colored are
    indistinguishable once the assignment is gone.
    """
    from ...models.groups import invalidate_overlays
    from ...core.uuid_registry import get_object_uuid

    if _batch[0]:
        _batch[1] = True
        return
    scene = bpy.context.scene
    try:
        hide_overlay_colors = bool(get_addon_data(scene).state.hide_overlay_colors)
    except Exception:
        hide_overlay_colors = False

    # The finished view shows the garment, so the tints step back.
    from ...mesh_ops.finished_ops import finished_view
    hide_overlay_colors = hide_overlay_colors or finished_view(scene) is not None

    # Build UUID -> target_color from active groups. An object that
    # appears in multiple groups gets the last group's color (matches
    # the prior unconditional-overwrite ordering).
    white = (1.0, 1.0, 1.0, 1.0)
    target_color: dict[str, tuple[float, float, float, float]] = {}
    for group in iterate_active_object_groups(scene):
        if (not hide_overlay_colors) and group.show_overlay_color:
            tint = (
                float(group.color[0]),
                float(group.color[1]),
                float(group.color[2]),
                float(group.color[3]),
            )
        else:
            tint = white
        for obj_ref in group.assigned_objects:
            uid = obj_ref.uuid
            if not uid:
                continue
            # included=False means the object isn't participating
            # in the sim; clear any addon-applied tint on it.
            target_color[uid] = tint if tint is white or obj_ref.included else white

    # Walk meshes and curves once and write only when the object's
    # UUID is in the target map. Objects the user hasn't added to any
    # group (no UUID, or a UUID not in any active group) are not
    # touched. The colors are read in one go: every group, pin and merge
    # pair edit and every undo comes here.
    if target_color:
        objects = bpy.data.objects.values()
        held = np.empty(4 * len(objects), dtype=np.float32)
        bpy.data.objects.foreach_get("color", held)
        for obj, cur in zip(objects, held.reshape(-1, 4).tolist()):
            uid = get_object_uuid(obj)
            new = target_color.get(uid) if uid else None
            if (new is not None and tuple(cur) != new
                    and obj.type in ("MESH", "CURVE", "CURVES")):
                obj.color = new

    # The viewport shading mode is owned by the user. ``obj.color`` is
    # written above for any object in a group with overlay enabled, but
    # whether Blender renders that tint depends on the user's Solid
    # shading ``color_type`` choice. Do not override it here: a prior
    # version snapped non-OBJECT picks (Material / Random / Vertex)
    # back to OBJECT on every undo/redo and group operation.

    invalidate_overlays()


# Counts the undos, redos and file loads of this session. Part of the overlay's
# cache key, as each of them can bring back an overlay_version a cached build
# was made at.
_history_epoch = [0]


@bpy.app.handlers.persistent
def _on_undo_redo(scene):
    _history_epoch[0] += 1
    edit_sync.note_edit()
    forget_memberships()
    edit_record.forget()
    start_marks.compare_all()
    apply_object_overlays()


@bpy.app.handlers.persistent
def _on_file_loaded(*_):
    _history_epoch[0] += 1
    edit_sync.note_edit()
    edit_sync.forget()
    forget_memberships()
    edit_record.forget()
    forget_report_scene()
    start_marks.clear()
    # The other file's stitches, which a large seam makes tens of megabytes.
    stitch_cache.clear()


# Counts depsgraph updates that moved or reshaped an object. It is part of the
# overlay's cache key: moving a pinned, stitched or rod object changes where
# its dots and lines belong without touching any add-on state.
# ``_on_undo_redo`` and ``_on_object_update`` are persistent: opening a file
# drops every handler that is not, and the add-on registers them only once.
_object_update_epoch = [0]


def object_update_epoch() -> int:
    """How many updates have moved or reshaped an object."""
    return _object_update_epoch[0]


@bpy.app.handlers.persistent
def _on_object_update(scene, depsgraph):
    moved = False
    for update in depsgraph.updates:
        is_object = isinstance(update.id, bpy.types.Object)
        if isinstance(update.id, bpy.types.Mesh):
            edit_sync.note_touch()
        if update.is_updated_geometry and (
            is_object or isinstance(update.id, bpy.types.Mesh)
        ):
            note_geometry_update(update.id.original)
        if is_object and (
            update.is_updated_transform or update.is_updated_geometry
        ):
            note_object_update(update.id.original)
            moved = True
    # The update of a draw's own sync changes nothing that was drawn.
    if moved and not edit_sync.own_update():
        _object_update_epoch[0] += 1
        edit_sync.note_edit()


# A frame change evaluates a pending edit without a depsgraph update handler
# call, and reports it here. An edit of the geometry is one of a mesh only: an
# animated or cache-driven object is reported on every frame, its mesh only
# when its own data changed.
@bpy.app.handlers.persistent
def _on_frame_geometry(scene, depsgraph):
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Mesh):
            edit_sync.note_touch()
            if update.is_updated_geometry:
                note_geometry_update(update.id.original)
        elif isinstance(update.id, bpy.types.Object) and (
            update.is_updated_transform or update.is_updated_geometry
        ):
            note_object_update(update.id.original)


def register():
    register_overlay()
    # Drop any stale copies left by a previous reload (function identity
    # changes across reloads so a plain `in` check wouldn't find them).
    for lst in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        for h in list(lst):
            if getattr(h, "__name__", "") == "_on_undo_redo":
                lst.remove(h)
    bpy.app.handlers.undo_post.append(_on_undo_redo)
    bpy.app.handlers.redo_post.append(_on_undo_redo)
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == "_on_file_loaded":
            bpy.app.handlers.load_post.remove(h)
    bpy.app.handlers.load_post.append(_on_file_loaded)
    for h in list(bpy.app.handlers.depsgraph_update_post):
        if getattr(h, "__name__", "") == "_on_object_update":
            bpy.app.handlers.depsgraph_update_post.remove(h)
    bpy.app.handlers.depsgraph_update_post.append(_on_object_update)
    for h in list(bpy.app.handlers.frame_change_post):
        if getattr(h, "__name__", "") == "_on_frame_geometry":
            bpy.app.handlers.frame_change_post.remove(h)
    bpy.app.handlers.frame_change_post.append(_on_frame_geometry)


def unregister():
    stop_members_read()
    for h in list(bpy.app.handlers.frame_change_post):
        if getattr(h, "__name__", "") == "_on_frame_geometry":
            bpy.app.handlers.frame_change_post.remove(h)
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == "_on_file_loaded":
            bpy.app.handlers.load_post.remove(h)
    for h in list(bpy.app.handlers.depsgraph_update_post):
        if getattr(h, "__name__", "") == "_on_object_update":
            bpy.app.handlers.depsgraph_update_post.remove(h)
    for h in list(bpy.app.handlers.redo_post):
        if getattr(h, "__name__", "") == "_on_undo_redo":
            bpy.app.handlers.redo_post.remove(h)
    for h in list(bpy.app.handlers.undo_post):
        if getattr(h, "__name__", "") == "_on_undo_redo":
            bpy.app.handlers.undo_post.remove(h)
    unregister_overlay()
