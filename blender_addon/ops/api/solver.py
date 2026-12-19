# License: GPL-3.0-or-later
"""``_Solver``: top-level entry point for ZOZO's Contact Solver
scripting API.

See :mod:`blender_addon.ops.api` for the package overview.
"""

import re

import bpy  # pyright: ignore

from ...models.groups import get_addon_data
from .._api_markers import blender_api
from .collider import _InvisibleSphereBuilder, _InvisibleWallBuilder
from .curve import _CurveBuilder
from .dynamics import _SceneProxy
from .group import _Group


def _handler_result(handler, **kwargs) -> dict:
    """Run an MCP handler's body and return the result dict it produces.

    The handlers own the validation, the selection save and restore, and the
    reporting for the mesh, export and deformation-cache operations, so the
    methods below call them instead of restating any of it.

    What is called is ``_original_func``, the body ``@mcp_handler`` wrapped.
    The wrapper answers an MCP client with ``{"status": "error", ...}``
    instead of raising, and a Python caller reading that as a return value
    would see a successful call that did nothing. The body raises ``MCPError``
    instead, and every condition it raises for is one the caller states in the
    call, so it arrives here as the package's ``ValueError``.

    A ``RuntimeError`` from ``bpy.ops`` (an operator poll refusing the
    context, or an operator reporting an error the handler does not restate
    as an ``MCPError``) is not one of those stated conditions, so it passes
    through as itself.  That is loud, never silent.
    """
    from ...core.uuid_registry import settle_shared_uuids
    from ...mcp.decorators import MCPError, api_arguments

    # What the tool's wrapper does before the body, less the property ranges a
    # script keeps Blender's clamp for: a copy of the scene is told apart from
    # its original, and every argument is read as the tool reads it, so a NaN,
    # a number past single precision, a spelling in another case or a fraction
    # for a frame is met as the tool meets it instead of reaching a property.
    settle_shared_uuids()
    try:
        return handler._original_func(
            **api_arguments(handler._original_func, kwargs))
    except MCPError as e:
        raise ValueError(str(e))


# ---------------------------------------------------------------------------
# Solver (top-level entry point)
# ---------------------------------------------------------------------------

def _remove_pin_vertex_keys(groups, mine) -> None:
    """Remove the vertex keyframes the keyframed pins of *groups* wrote.

    Only the ``vertices[i].co`` curves of a pin's own vertices go, on a mesh
    no group outside *mine* holds. Any other animation of the mesh stays.
    """
    from ...core.encoder.pin import _get_pin_indices
    from ...core.pc2 import held_outside, uuids_held_outside
    from ...core.utils import remove_id_fcurves
    from ...core.uuid_registry import get_object_by_uuid
    from ...models.groups import decode_vertex_group_identifier

    doomed: dict = {}
    held = uuids_held_outside(mine)
    for group in groups:
        for pin_item in group.pin_vertex_groups:
            if pin_item.has_captured_anim or not pin_item.object_uuid or not any(
                op.op_type == "EMBEDDED_MOVE" for op in pin_item.operations
            ):
                continue
            obj = get_object_by_uuid(pin_item.object_uuid)
            if (obj is None or obj.type != "MESH" or obj.data.library is not None
                    or held_outside(pin_item.object_uuid, mine, held)):
                continue
            _, vg_name = decode_vertex_group_identifier(pin_item.name)
            if not vg_name:
                continue
            entry = doomed.setdefault(obj.data.name, (obj.data, set()))
            entry[1].update(_get_pin_indices(obj, vg_name))
    pattern = re.compile(r"vertices\[(\d+)\]\.co$")
    for mesh, indices in doomed.values():
        remove_id_fcurves(
            mesh,
            lambda fc: (m := pattern.match(fc.data_path)) is not None
            and int(m.group(1)) in indices,
        )


# [feature] api:_Solver
@blender_api
class _Solver:
    """Top-level entry point for ZOZO's Contact Solver.

    Import it as ``solver``::

        from bl_ext.user_default.ppf_contact_solver.ops.api import solver

    Scene parameters are on :attr:`param` (a :class:`SceneParam` proxy).
    Groups, pins and invisible colliders are created by the methods below.

    Other names fall through to ``bpy.ops.zozo_contact_solver.<name>()``, else raise ``AttributeError``.
    So every operator there, including every MCP handler, is a method.
    Only the keyword arguments given are passed; an empty string is passed as is.
    So ``solver.set_force_field_settings(collection="")`` clears the collection.
    Such a call returns ``{'FINISHED'}`` or raises, never the handler's result.
    Read data with methods such as :meth:`get_force_fields`.

    Example::

        solver.param.gravity = (0, 0, -9.8)
        group = solver.create_group("Sphere", type="SOLID")
        group.add("Sphere")
        group.param.solid_density = 100
    """

    #: Scene parameter proxy; see :class:`SceneParam`.
    param = _SceneProxy()

    # -- Group lifecycle -----------------------------------------------------

    # [feature] api:_Solver.create_group
    @blender_api
    def create_group(self, name: str = "", type: str = "SOLID") -> _Group:
        """Create a new dynamics group.

        Args:
            name: Display name.  Empty leaves it blank; the panel shows ``Group N``.
            type: One of ``"SOLID"``, ``"SHELL"``, ``"ROD"``, ``"STATIC"``,
                ``"PDRD"``, ``"SAND"``.

        Returns:
            A :class:`Group` proxy.

        Raises:
            ValueError: If ``type`` is invalid or every group slot is taken.
                Nothing is created.

        Example::

            group = solver.create_group("Shirt", type="SHELL")
            group.add("Shirt")
        """
        # One call to the tool's own body, with the name and the type, so a
        # type it refuses is refused BEFORE a group exists, and a full slot
        # table is refused instead of renaming the group made last.
        from ...mcp.handlers import group as group_tools

        uuid = _handler_result(
            group_tools.create_group, name=name, type=type
        )["group_uuid"]
        return _Group(uuid)

    # [feature] api:_Solver.get_group
    @blender_api
    def get_group(self, group_uuid: str) -> _Group:
        """Look up a group by UUID.

        Args:
            group_uuid: UUID string of the group.

        Returns:
            A :class:`Group` proxy.

        Raises:
            KeyError: If the group does not exist.

        Example::

            uuid = solver.get_groups()[0].uuid
            group = solver.get_group(uuid)
        """
        from ...models.groups import get_group_by_uuid

        group = get_group_by_uuid(bpy.context.scene, group_uuid)
        if group is None:
            raise KeyError(f"Group '{group_uuid}' not found")
        return _Group(group_uuid)

    # [feature] api:_Solver.get_groups
    @blender_api
    def get_groups(self) -> list[_Group]:
        """Return :class:`Group` proxies for every active group.

        Example::

            for group in solver.get_groups():
                print(group.uuid)
        """
        from ...models.groups import iterate_active_object_groups

        result = []
        for group in iterate_active_object_groups(bpy.context.scene):
            result.append(_Group(group.uuid))
        return result

    # [feature] api:_Solver.delete_all_groups
    @blender_api
    def delete_all_groups(self) -> "_Solver":
        """Delete every active group and the pins they own.

        Returns:
            ``self`` for chaining.

        Example::

            solver.delete_all_groups()
        """
        bpy.ops.zozo_contact_solver.delete_all_groups()
        return self

    # [feature] api:_Solver.clear
    @blender_api
    def clear(self) -> "_Solver":
        """Reset the solver state to defaults.

        It deletes or resets:

        - Every active group and its pins.
        - Scene parameters, vector ones included.
        - The force field Collection, Script and target lists.
        - Merge pairs, invisible colliders, dynamic parameters and Save Checkpoints frames.
        - Fetched frames, scene-setting and material keyframes, and saved pin keyframes.
        - Solve playback on every object in the file, with its PC2 cache file.
          Undo does not restore the files.
        - The vertex keyframes of keyframed pins.  Other mesh-data animation,
          such as the keys of ungrouped meshes, stays.

        The last two skip objects held by another scene's group.

        It keeps the connection, project name, and Backend Communicator, MCP and JupyterLab fields.
        It keeps the session and last-transfer records, so Run still warns until Transfer.
        Call it at the top of a script for a clean slate.

        Raises:
            RuntimeError: While a bake, capture, encode, Render Animation,
                Resolve Intersections, fetch or simulation runs.  Nothing changes.

        Returns:
            ``self`` for chaining.

        Example::

            solver.clear()
            solver.param.gravity = (0, 0, -9.8)
        """
        from ...ui.solver import solver_cache_delete_refusal

        refusal = solver_cache_delete_refusal()
        if refusal:
            raise RuntimeError(f"Cannot clear the solver: {refusal}")
        from ...models.groups import iterate_active_object_groups
        from ...core.uuid_registry import resolve_assigned
        from ...ui.dynamics.utils import reset_object_display

        root = get_addon_data(bpy.context.scene)
        state = root.state

        # Delete all groups and reset their properties. Each member's
        # display state is taken back while it is still a member; once
        # the group is reset the object is the user's again and the
        # add-on may not write to it.
        from ...core.pc2 import group_pointers, held_outside, uuids_held_outside
        from ...models.groups import iterate_object_groups
        mine = group_pointers(iterate_object_groups(bpy.context.scene))
        held = uuids_held_outside(mine)
        _remove_pin_vertex_keys(
            iterate_active_object_groups(bpy.context.scene), mine)
        for group in iterate_active_object_groups(bpy.context.scene):
            for assigned in group.assigned_objects:
                member = resolve_assigned(assigned)
                # An object a group of another scene holds keeps its tint.
                if member is not None and not held_outside(assigned.uuid, mine, held):
                    reset_object_display(member)
            group.reset_to_defaults()

        # A keyframe on a scene setting would drive it away from the default
        # at the next frame.
        from ...core.utils import remove_id_curves
        remove_id_curves(bpy.context.scene, state.path_from_id() + ".")

        # Reset scene parameters to defaults. The backend's fields stay:
        # they say how the add-on reaches its servers, not how the scene
        # simulates. The project name is one of them, and writing it
        # switches an open connection to another project. So do the
        # scene's records of the backend's state (session, last transfer),
        # which this call does not change.
        from ...ui.state import BACKEND_RECORD_PROPS, BACKEND_STATE_PROPS

        bl_props = state.bl_rna.properties
        skip = ({"bl_rna", "rna_type", "name", "fetched_frame"}
                | BACKEND_STATE_PROPS | BACKEND_RECORD_PROPS)
        for prop in bl_props:
            pid = prop.identifier
            if pid in skip or not hasattr(state, pid) or prop.is_readonly:
                continue
            # An array property's `default` is its element's default, a
            # scalar, so the array takes `default_array`.
            if getattr(prop, "is_array", False):
                value = tuple(prop.default_array)
            elif hasattr(prop, "default"):
                value = prop.default
            else:
                continue
            try:
                setattr(state, pid, value)
            except TypeError:
                # An enum whose items are made when it is read (the profile
                # and snap-object pickers) offers no "" default: its reset
                # value is "NONE". Any other refusal propagates.
                if prop.type != "ENUM":
                    raise
                setattr(state, pid, "NONE")

        # Blender treats CollectionProperty.clear() as a write to the
        # owning ID and blocks it in restricted contexts (load_post,
        # render handlers, scripts launched from an embedded Text
        # data-block during file load). Wrap each .clear() so a
        # restricted context skips silently instead of crashing the
        # script halfway through.
        def _safe_clear(call):
            try:
                call()
            except AttributeError as e:
                if "Writing to ID classes" not in str(e):
                    raise

        _safe_clear(state.clear_fetched_frames)

        # Datablock pointers carry no `default`, so the loop above leaves them:
        # clear the force field's collection and script explicitly.
        for pointer in ("force_field_collection", "force_field_script"):
            setattr(state, pointer, None)
        _safe_clear(state.force_field_targets.clear)
        _safe_clear(state.force_field_script_groups.clear)

        # Collection properties don't respond to setattr(prop.default), so
        # clear them explicitly, otherwise solver.clear() silently leaves
        # merge pairs and scene colliders behind.
        _safe_clear(state.merge_pairs.clear)
        state.merge_pairs_index = 0
        if hasattr(state, "invisible_colliders"):
            _safe_clear(state.invisible_colliders.clear)
            state.invisible_colliders_index = 0
        if hasattr(state, "dyn_params"):
            _safe_clear(state.dyn_params.clear)
            state.dyn_params_index = 0
        _safe_clear(state.save_checkpoint_frames.clear)
        state.save_checkpoint_frames_index = -1

        # Remove MESH_CACHE modifiers, PC2 files, and residual animation data
        from ...core.pc2 import cleanup_mesh_cache

        from ...core.pc2 import has_mesh_cache

        from ...core.pc2 import CACHE_FOLDER_KEY, MODIFIER_NAME
        from ...core.uuid_registry import get_object_uuid
        # A cache file that cannot be deleted raises out of the loop, after the
        # groups and settings are reset: the overlays are invalidated all the same.
        try:
            for obj in bpy.data.objects:
                # Another scene's group still plays this object's cache.
                if held_outside(get_object_uuid(obj), mine, held):
                    continue
                if obj.library is not None:
                    continue
                if obj.type == "MESH":
                    # A mesh that never took part has no UUID, no modifier and no
                    # cache folder: cleaning it would only stamp a UUID on it.
                    if (get_object_uuid(obj) or obj.modifiers.get(MODIFIER_NAME)
                            or CACHE_FOLDER_KEY in obj):
                        cleanup_mesh_cache(obj)
                elif obj.type in ("CURVE", "CURVES") and (
                        has_mesh_cache(obj) or CACHE_FOLDER_KEY in obj):
                    # A Curve or Hair Curves object carrying a solve: take back
                    # its playback, file and cache. One that never ran is left
                    # untouched, UUID included.
                    cleanup_mesh_cache(obj)
        finally:
            # Collection .clear()/.remove() calls above (assigned_objects and
            # pin_vertex_groups via reset_to_defaults, plus merge_pairs,
            # invisible_colliders, dyn_params here) do not trigger update
            # callbacks, so invalidate the overlay cache once now.
            from ...models.groups import invalidate_overlays
            invalidate_overlays()

        return self

    # -- Curve construction --------------------------------------------------

    # [feature] api:_Solver.set_force_field_targets
    @blender_api
    def set_force_field_targets(self, source: str, groups=None) -> "_Solver":
        """Point a force field source at every group, or at chosen groups.

        Args:
            source: A force field object's name, or ``"SCRIPT"`` for the
                script.
            groups: None (default, every group), or :class:`Group` objects or
                uuids to push.  Static groups are refused.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: For an unknown source or group, a Static group or an
                empty list.  Also for narrowing the script with none chosen, a
                field outside the chosen collection, or one Transfer cannot send.

        Example::

            cloth = solver.create_group("Cloth", "SHELL")
            solver.set_force_field_targets("Turbulence", [cloth])
            solver.set_force_field_targets("SCRIPT", None)
        """
        from ...mcp.handlers import force_field

        uuids = None
        if groups is not None:
            uuids = [getattr(g, "uuid", g) for g in groups]
        _handler_result(
            force_field.set_force_field_targets,
            source=source, group_uuids=uuids,
        )
        return self

    # [feature] api:_Solver.get_force_field_targets
    @blender_api
    def get_force_field_targets(self, source: str):
        """The group uuids a force field source is narrowed to, or None for every group.

        Args:
            source: A force field object's name, or ``"SCRIPT"`` for the
                script.

        Raises:
            ValueError: For a name that is neither.
        """
        from ...models import force_field_targets as targets

        state = get_addon_data(bpy.context.scene).state
        return targets.target_group_uuids(state, targets.resolve_source(state, source))

    # [feature] api:_Solver.get_force_fields
    @blender_api
    def get_force_fields(self) -> list[dict]:
        """Every force field object Transfer considers, and whether it would be sent.

        It covers ``solver.param.force_field_collection``, or the whole scene.
        It matches ``fields`` of MCP's ``get_force_field_settings``.
        Nothing is changed.

        Returns:
            One dict per object, by name, with these keys.

            * ``object``: the object's name.
            * ``type``: Blender's ``field.type``. Sent: ``"FORCE"``, ``"WIND"``,
              ``"VORTEX"``, ``"TURBULENCE"``, ``"MAGNET"``, ``"DRAG"``,
              ``"HARMONIC"``, ``"TEXTURE"``, ``"FLUID_FLOW"``. Refused:
              ``"CHARGE"``, ``"BOID"``, ``"LENNARDJ"``, ``"GUIDE"``.
            * ``type_name``: the Physics tab name (``"Magnetic"``, ``"Fluid Flow"``).
            * ``refused``: why Transfer refuses it, or None. It covers settings,
              scene and Fluid Flow source metadata at the current frame. Findings
              on unread frames go to ``fluid["note"]``. Transfer may still refuse
              for other frames or voxel data.
            * ``groups``: the group uuids it is narrowed to, or None for all.
            * ``pushes``: names of simulated objects reached; none means refused.
            * ``tracked``: whether it is sampled at every solve frame.
            * ``fluid`` (Fluid Flow only): source metadata at the current frame:
              ``source``, ``kind`` (``"domain"``, ``"volume"`` or None).  Then
              ``frame``, ``solve_start``, ``solve_frames``, ``resolution`` (or
              None).  ``bytes_per_frame_max`` and ``bytes_max`` are payload upper
              bounds.  Also ``last_read`` (last encode's read, with ``occupancy`` and
              ``bytes``, or None), ``problem``, ``note`` (or None). A domain adds
              ``domain_type``, ``cache_type``, ``baked``, ``cache_frames``. A
              Volume adds ``file``, ``sequence``, ``velocity_grids``,
              ``density_grid``.

        Example::

            for field in solver.get_force_fields():
                if field["refused"]:
                    print(field["object"], "is refused:", field["refused"])
        """
        from ...ui.dynamics import force_field_status as status

        scene = bpy.context.scene
        return status.field_rows(scene, get_addon_data(scene).state)

    # [feature] api:_Solver.get_force_field_builtins
    @blender_api
    def get_force_field_builtins(self) -> list:
        """Every function and constant a force field script may use.

        Each is a ``{"section", "name", "signature", "description"}`` dict, as under **Built-in Functions**.
        """
        from ...core import force_field as ff

        return ff.builtins_reference()

    # [feature] api:_Solver.check_force_field_script
    @blender_api
    def check_force_field_script(self, timeout: float = 60.0) -> dict:
        """Compile the force field script on the server and wait for the answer.

        The script is the Text in ``solver.param.force_field_script``.
        It defines ``eval(x, y, z, t)``, returning ``(ax, ay, az)`` in m/s^2, in Blender's axes.
        Nothing is transferred or built.

        Args:
            timeout: Seconds to wait for the server's answer.

        Returns:
            ``{"ok": True, "summary": ...}``, or
            ``{"ok": False, "error": ..., "line": n}``.

        Raises:
            RuntimeError: When no script is chosen, no server is connected, a
                check is already running, or no answer arrives in ``timeout``.

        Example::

            text = bpy.data.texts.new("swirl.py")
            text.from_string("def eval(x, y, z, t):\\n    return (-y, x, 0.0)\\n")
            solver.param.force_field_script = text
            print(solver.check_force_field_script())
        """
        import time

        from ...core import force_field as ff
        from ...core.facade import communicator as com
        from ...ui.dynamics.force_field_ops import check_unavailable_reason

        reason = check_unavailable_reason(bpy.context)
        if reason:
            raise RuntimeError(reason)
        if ff.check_state()["running"]:
            # A second request is dropped, and the answer that arrives
            # belongs to the text the first one sent.
            raise RuntimeError("A check is already running")
        text = get_addon_data(bpy.context.scene).state.force_field_script
        ff.request_check(com.channel_opener(), text.as_string(), text.name)
        deadline = time.time() + timeout
        while ff.check_state()["running"]:
            if time.time() > deadline:
                ff.abandon_check(f"the server gave no answer in {timeout:g} s")
                raise RuntimeError(f"the server gave no answer in {timeout:g} s")
            time.sleep(0.05)
        return dict(ff.check_state()["result"] or {})

    # [feature] api:_Solver.create_curve
    @blender_api
    def create_curve(self, name: str, *, bevel_depth: float = 0.0,
                     bevel_resolution: int = 2, resolution_u: int = 4,
                     dimensions: str = "3D",
                     clear_existing: bool = True) -> _CurveBuilder:
        """Start building a multi-spline Bezier curve object.

        Add splines with :meth:`Curve.add_spline`, optionally color them with :meth:`Curve.set_material`.
        Then :meth:`Curve.finalize` links the object into the scene.

        Args:
            name: Object name.
            bevel_depth: Tube radius for display; ``0`` leaves a wireframe.
            bevel_resolution: Tube cross-section subdivisions.
            resolution_u: Spline interpolation resolution.
            dimensions: ``"3D"`` (default) or ``"2D"``.
            clear_existing: Remove an existing curve of this name first
                (default ``True``).  Another object type, or a curve in a
                simulation group, raises ``ValueError`` and is kept.

        Returns:
            A :class:`Curve` builder.

        Raises:
            ValueError: If ``name`` is empty, unreadable or too long,
                ``bevel_depth`` is not finite, or ``dimensions`` is invalid.
                Nothing is removed or created.

        Example::

            curve = solver.create_curve("Strands", bevel_depth=3e-3)
            for points, closed in strands:
                curve.add_spline(points, closed=closed)
            obj = curve.finalize()
        """
        return _CurveBuilder(
            name,
            bevel_depth=bevel_depth,
            bevel_resolution=bevel_resolution,
            resolution_u=resolution_u,
            dimensions=dimensions,
            clear_existing=clear_existing,
        )

    # -- Snap ----------------------------------------------------------------

    # [feature] api:_Solver.snap
    @blender_api
    def snap(self, object_a: str, object_b: str) -> "_Solver":
        """Move *object_a* next to *object_b* and stitch them, as Snap does.

        A small contact gap is left at the closest points.  If *object_a* is
        STATIC, *object_b* moves instead.

        Args:
            object_a: Name of the object to snap.
            object_b: Name of the object it is snapped to.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If either object is missing or both are the same.
            RuntimeError: If Snap refuses the pair, for example an ungrouped
                object.

        Example::

            solver.snap("Shirt", "Mannequin")
        """
        from ...core import mutation
        try:
            mutation.snap_to_vertices(object_a, object_b)
        except mutation.MutationError as e:
            raise ValueError(str(e))
        return self

    # -- Mesh cleaning -------------------------------------------------------
    #
    # Each tool names its targets rather than reading the viewport selection,
    # and the selection is saved and restored around the call.
    #
    # Three of the repairs change the vertex count. The panel confirms that
    # through a dialog and the MCP tools through an "acknowledge" flag; here
    # the call itself is the confirmation, the same way clear() needs none, so
    # there is no such parameter. "clear_stale_caches" is a parameter, because
    # it decides what becomes of the caches the count change invalidates.

    # [feature] api:_Solver.scan_meshes
    @blender_api
    def scan_meshes(self, *object_names: str, merge_threshold: float = 1e-4,
                    area_eps: float = 0.0) -> dict[str, dict]:
        """Report the geometry the solver rejects, modifying nothing.

        Args:
            *object_names: One or more mesh object names.
            merge_threshold: Vertices closer than this (local units) count as
                near-coincident.  Matches Blender's Merge by Distance default.
            area_eps: Faces at or below this area (local units squared) count as
                degenerate.  ``0.0`` reports only exactly zero-area faces.

        Returns:
            ``{object_name: report}``.  Each report has ``object``, ``n_errors``,
            ``n_notes``, ``total`` (all defect counts), ``n_verts``, ``n_polys``,
            ``merge_threshold``, ``area_eps``, ``dependents`` (what a
            vertex-count change affects) and ``defects``.  ``total`` includes notes.

            Every ``defects`` entry has ``count``.  Read other keys only when it
            is non-zero, or with ``dict.get``:

            * ``near_duplicates``: ``min_dist``, ``min_dist_world``, ``preview``
              (up to eight ``(i, j)`` vertex pairs), ``verts`` (all involved);
              only when ``count`` is non-zero.
            * ``isolated_verts``, ``hanging_verts``: ``preview`` (up to eight
              indices) and ``verts``, always present.
            * ``degenerate_faces``: ``preview`` (up to eight face indices), only
              when non-zero.
            * ``duplicate_faces``: ``count`` only.
            * ``degenerate_tessellation`` (faces with too-thin triangles):
              ``polygons``, ``repairable_polygons``, ``triangle_polygons``,
              ``all_repairable_by_triangulation``.
            * ``surface``: ``boundary``, ``non_manifold``, ``bad_winding``, always
              present; ``count`` is their sum.
            * ``resplittable``: ``max_fold_deg``, ``past_flip``, only when
              non-zero.
            * ``linked_duplicate``: ``siblings``, objects sharing the mesh, always
              present.

            ``verts`` lists are whole here; the MCP tool strips them.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).  Also if an
                object answered with no report.

        Example::

            report = solver.scan_meshes("Shirt")["Shirt"]
            if report["defects"]["near_duplicates"]["count"]:
                solver.merge_by_distance("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning
        from ...mesh_ops.cleaning_ops import clear_scan_report, get_scan_report

        names = list(object_names)
        # Drop the previous reports first, so every report read back below
        # belongs to this call. get_scan_report is keyed by object name and
        # validates only against the vertex and polygon counts, so an object
        # this scan did not reach would otherwise answer with an older report
        # taken at different thresholds.
        for name in names:
            clear_scan_report(name)
        _handler_result(
            mesh_cleaning.scan_meshes,
            object_names=names,
            merge_threshold=merge_threshold,
            area_eps=area_eps,
        )

        reports = {}
        for name in names:
            report = get_scan_report(name)
            if report is None:
                raise ValueError(
                    f"'{name}' produced no scan report. The scan reaches only "
                    "objects the active view layer can select."
                )
            reports[name] = report
        return reports

    # [feature] api:_Solver.merge_by_distance
    @blender_api
    def merge_by_distance(self, *object_names: str,
                          merge_threshold: float = 1e-4,
                          clear_stale_caches: bool = True) -> "_Solver":
        """Weld near-coincident vertices.  Changes the vertex count.

        A tiny gap between vertices makes the fp32 Newton matrix lose rank, stopping the run.

        The change invalidates the PC2 display cache and captured deformations, and can shift pin groups.
        :meth:`scan_meshes` lists these under ``dependents``.
        Run Transfer again afterward.

        Args:
            *object_names: One or more mesh object names.
            merge_threshold: Weld vertices closer together than this, in local
                units.
            clear_stale_caches: Delete the invalidated display and capture
                caches.  If ``False``, the viewport overlay reads old-sized data
                until the next Transfer.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.merge_by_distance("Shirt", merge_threshold=1e-4)
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.merge_by_distance,
            object_names=list(object_names),
            merge_threshold=merge_threshold,
            acknowledge=True,
            clear_stale_caches=clear_stale_caches,
        )
        return self

    # [feature] api:_Solver.remove_loose_vertices
    @blender_api
    def remove_loose_vertices(self, *object_names: str,
                              clear_stale_caches: bool = True) -> "_Solver":
        """Delete vertices that belong to no face.  Changes the vertex count.

        The solver aborts on faceless vertices; their loose edges go too.
        Pinned vertices are exempt except in a SOLID group.
        SAND particle meshes are skipped.
        On a Rod edge mesh only vertices on no edge go.

        The change invalidates the PC2 display cache and captured deformations, and can shift pin groups.
        Run Transfer again afterward.

        Args:
            *object_names: One or more mesh object names.
            clear_stale_caches: Delete the invalidated display and capture
                caches.  If ``False``, the viewport overlay reads old-sized data
                until the next Transfer.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.remove_loose_vertices("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.remove_loose_vertices,
            object_names=list(object_names),
            acknowledge=True,
            clear_stale_caches=clear_stale_caches,
        )
        return self

    # [feature] api:_Solver.dissolve_degenerate_faces
    @blender_api
    def dissolve_degenerate_faces(self, *object_names: str,
                                  merge_threshold: float = 1e-4,
                                  clear_stale_caches: bool = True) -> "_Solver":
        """Collapse zero-area faces and zero-length edges.

        Changes the vertex count.
        Zero-area faces have no normal for contact or bending.
        The change invalidates the PC2 display cache and captured deformations, and can shift pin groups.
        Run Transfer again afterward.

        Args:
            *object_names: One or more mesh object names.
            merge_threshold: Edges shorter than this, in local units, are
                collapsed.
            clear_stale_caches: Delete the invalidated display and capture
                caches.  If ``False``, the viewport overlay reads old-sized data
                until the next Transfer.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.dissolve_degenerate_faces("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.dissolve_degenerate_faces,
            object_names=list(object_names),
            merge_threshold=merge_threshold,
            acknowledge=True,
            clear_stale_caches=clear_stale_caches,
        )
        return self

    # [feature] api:_Solver.delete_duplicate_faces
    @blender_api
    def delete_duplicate_faces(self, *object_names: str) -> "_Solver":
        """Delete faces that repeat an existing face's vertex set.

        Duplicates count contact and elasticity twice.
        No cache is invalidated.
        Run Transfer again afterward.

        Args:
            *object_names: One or more mesh object names.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.delete_duplicate_faces("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.delete_duplicate_faces,
            object_names=list(object_names),
        )
        return self

    # [feature] api:_Solver.triangulate_for_solver
    @blender_api
    def triangulate_for_solver(self, *object_names: str) -> "_Solver":
        """Triangulate every face with more than three corners.

        Transfer triangulates on its own.
        Use this to fix the diagonals, so the viewport matches the simulated surface.
        No cache is invalidated.
        Where symmetry matters under bending, use :meth:`symmetric_triangulate`.

        Args:
            *object_names: One or more mesh object names.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.triangulate_for_solver("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.triangulate_for_solver,
            object_names=list(object_names),
        )
        return self

    # [feature] api:_Solver.recalculate_normals_outside
    @blender_api
    def recalculate_normals_outside(self, *object_names: str) -> "_Solver":
        """Make face winding consistent and outward.

        The contact and inflate terms read face normals.
        No cache is invalidated, but run Transfer again to pick up the winding.

        Args:
            *object_names: One or more mesh object names.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.recalculate_normals_outside("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.recalculate_normals_outside,
            object_names=list(object_names),
        )
        return self

    # [feature] api:_Solver.symmetric_triangulate
    @blender_api
    def symmetric_triangulate(self, *object_names: str) -> "_Solver":
        """Triangulate by poking each face, keeping the mesh symmetric.

        It adds one center vertex per face, avoiding the lopsided drape of single diagonals.
        That invalidates the PC2 display cache and captured deformations, but deletes nothing.
        Run Transfer to rewrite the display cache.
        Re-take captures with Capture Deformation or :meth:`recapture_all_deformations`.

        Args:
            *object_names: One or more mesh object names.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a name is missing, not a mesh, or not selectable in
                the active view layer (hidden, or Disable Selection).

        Example::

            solver.symmetric_triangulate("Shirt")
        """
        from ...mcp.handlers import mesh_cleaning

        _handler_result(
            mesh_cleaning.symmetric_triangulate,
            object_names=list(object_names),
        )
        return self

    # [feature] api:_Solver.resolve_intersections
    @blender_api
    def resolve_intersections(
        self,
        *object_names: str,
        max_iterations: int = 50,
        clearance: float = 1.0,
    ) -> dict:
        """Push apart SOLID and PDRD objects that start out overlapping.

        Transfer refuses surfaces that start through each other.
        Objects move as rigid bodies, by the smallest motions separating every pair.
        Only transforms are written, so meshes, pins and caches stay valid.

        Only included mesh objects of active SOLID and PDRD groups take part.
        Pinned, animated, driven, constrained or linked objects stay put.
        Open, non-manifold or inconsistently wound surfaces are left out and named.

        Args:
            *object_names: The objects allowed to move; none means every free
                object.
            max_iterations: Passes to spend; each moves the objects once.
            clearance: Gap to leave between overlapping surfaces beyond their
                contact offsets, in multiples of each contact gap (0.1 to 10).
                A larger value counts as 10.  Surfaces closer than half of it
                count as overlapping.

        Returns:
            A dict with ``moved`` (object name and largest vertex displacement),
            ``remaining_pairs``, ``held`` (name to reason), ``skipped``,
            ``iterations`` and the counts.

        Raises:
            ValueError: If a name is missing or not a mesh, an argument is out of
                range.  Also if there are not two closed SOLID or PDRD objects,
                one free to move.

        Example::

            result = solver.resolve_intersections()
            assert not result["remaining_pairs"]
        """
        from ...mcp.handlers import mesh_cleaning

        return _handler_result(
            mesh_cleaning.resolve_intersections,
            object_names=list(object_names) if object_names else None,
            max_iterations=max_iterations,
            clearance=clearance,
        )

    # [feature] api:_Solver.resolve_all_intersections
    @blender_api
    def resolve_all_intersections(
        self,
        *object_names: str,
        max_iterations: int = 50,
        clearance: float = 1.0,
    ) -> dict:
        """Open every overlap in the scene, SHELL cloth included.

        It runs :meth:`resolve_intersections`, then deforms SHELL meshes apart.
        It aims to leave no triangle within another's contact offsets, its own mesh included.
        SOLID, PDRD and STATIC objects are held meanwhile.
        Run Transfer again afterwards.

        It edits moved SHELL vertex coordinates; one undo reverts all.
        Pinned vertices stay put.
        So do objects that are linked, share a mesh, have shape keys, or are modifier-deformed at the start.
        It holds Blender until done: seconds for a few thousand vertices, minutes for ten thousand.

        Args:
            *object_names: The objects allowed to move; none means every free
                object.
            max_iterations: Passes the rigid step may spend.
            clearance: Gap to leave between overlapping surfaces beyond their
                contact offsets, in multiples of each contact gap (0.1 to 10).
                A larger value counts as 10.  Surfaces closer than half of it
                count as overlapping.

        Returns:
            A dict with ``rigid`` (as :meth:`resolve_intersections` returns), and
            ``shell``.  ``shell`` has ``resolved``, ``moved``, ``held`` (name to reason),
            ``pinned_vertices``, ``skipped``, pair counts and ``detail``, which
            says why the cloth was not resolved.

        Raises:
            ValueError: If a name is missing or not a mesh, an argument is out of
                range, or there is nothing to resolve.  That is, no deformable
                SHELL and not two closed SOLID or PDRD objects, one free.

        Example::

            result = solver.resolve_all_intersections()
            assert result["shell"]["resolved"]
        """
        from ...mcp.handlers import mesh_cleaning

        return _handler_result(
            mesh_cleaning.resolve_all_intersections,
            object_names=list(object_names) if object_names else None,
            max_iterations=max_iterations,
            clearance=clearance,
        )

    # -- Particle mesh -------------------------------------------------------

    # [feature] api:_Solver.convert_to_particle_mesh
    @blender_api
    def convert_to_particle_mesh(self, object_name: str, grain_radius: float,
                                 extra_spacing: float = 0.0,
                                 rng_seed: int = 0) -> int:
        """Replace a solid mesh with the grain cloud a SAND group simulates.

        Destructive: faces are discarded, leaving loose vertices with a render-only Particle Mesh modifier.
        The grain count is whatever fills the volume, and is returned.
        ``grain_radius`` is stored on the object and overrides the group's ``sand_grain_radius``.
        It sets the seed spacing and contact skin, and is read-only after conversion.

        Args:
            object_name: A mesh object with faces that is not already a particle
                mesh.
            grain_radius: Physical grain radius, also the contact skin.
            extra_spacing: Gap between grains beyond touching; ``0.0`` is densest.
            rng_seed: Seed for Poisson-disk seeding.

        Returns:
            The number of grains seeded.

        Raises:
            ValueError: If the object is missing, not a mesh, has no faces or is
                already a particle mesh.  Also if ``grain_radius`` is not positive, or no
                grain fits.

        Example::

            n_grains = solver.convert_to_particle_mesh("Pile", grain_radius=0.01)
            sand = solver.create_group("Sand", type="SAND")
            sand.add("Pile")
            sand.param.sand_particle_mass = 10.0  # grams per grain
        """
        from ...mcp.handlers import object_ops

        result = _handler_result(
            object_ops.convert_to_particle_mesh,
            object_name=object_name,
            grain_radius=grain_radius,
            extra_spacing=extra_spacing,
            rng_seed=rng_seed,
        )
        return result["grain_count"]

    # -- Merge pairs ---------------------------------------------------------

    # [feature] api:_Solver.add_merge_pair
    @blender_api
    def add_merge_pair(self, object_a: str, object_b: str) -> "_Solver":
        """Register a merge pair, without moving or stitching the objects.

        Transfer refuses a pair with no stitch; :meth:`snap` records one.

        Args:
            object_a: Name of the first mesh or ROD curve.
            object_b: Name of the second mesh or ROD curve.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If either object is missing, not a mesh or ROD curve,
                or the pair is invalid.

        Example::

            solver.add_merge_pair("SleeveLeft", "BodyLeft")
        """
        from ...core import mutation
        try:
            mutation.add_merge_pair(object_a, object_b)
        except mutation.MutationError as e:
            raise ValueError(str(e))
        return self

    # [feature] api:_Solver.remove_merge_pair
    @blender_api
    def remove_merge_pair(self, object_a: str, object_b: str) -> "_Solver":
        """Remove a previously added merge pair.

        The ordering of *object_a* and *object_b* does not matter; the
        pair is matched by UUID in either direction.

        Args:
            object_a: Name of the first mesh.
            object_b: Name of the second mesh.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If there is no such pair.

        Example::

            solver.remove_merge_pair("SleeveLeft", "BodyLeft")
        """
        from ...core import mutation
        try:
            mutation.remove_merge_pair(object_a, object_b)
        except mutation.MutationError as e:
            raise ValueError(str(e))
        return self

    # [feature] api:_Solver.get_merge_pairs
    @blender_api
    def get_merge_pairs(self) -> list[tuple[str, str]]:
        """Return every merge pair as a list of ``(object_a, object_b)`` tuples.

        Example::

            for a, b in solver.get_merge_pairs():
                print(f"{a} <-> {b}")
        """
        from ...core.mutation import _raw_get_merge_pairs
        return _raw_get_merge_pairs()

    # [feature] api:_Solver.clear_merge_pairs
    @blender_api
    def clear_merge_pairs(self) -> "_Solver":
        """Remove every merge pair.

        Returns:
            ``self`` for chaining.

        Example::

            solver.clear_merge_pairs()
        """
        from ...core import mutation
        mutation.clear_merge_pairs()
        return self

    # -- Invisible colliders -------------------------------------------------

    # [feature] api:_Solver.add_wall
    @blender_api
    def add_wall(self, position, normal) -> _InvisibleWallBuilder:
        """Add an invisible infinite-plane wall collider.

        Args:
            position: ``(x, y, z)`` world-space point on the plane: a list, a
                tuple or a ``mathutils.Vector``.
            normal: ``(nx, ny, nz)`` outward-facing plane normal, in any of
                those forms.  Need not be unit-length.

        Returns:
            A chainable :class:`Wall` builder bound to the newly added
            collider.

        Raises:
            ValueError: If the position or normal is not three finite numbers.

        Example::

            solver.add_wall(position=(0, 0, 0), normal=(0, 0, 1))
        """
        from ...core import mutation
        try:
            mutation.add_invisible_wall(position, normal)
        except mutation.MutationError as e:
            raise ValueError(str(e))
        return _InvisibleWallBuilder.attach_to_last()

    # [feature] api:_Solver.add_sphere
    @blender_api
    def add_sphere(self, position, radius) -> _InvisibleSphereBuilder:
        """Add an invisible sphere collider.

        Args:
            position: ``(x, y, z)`` world-space center: a list, a tuple or a
                ``mathutils.Vector``.
            radius: Sphere radius, positive and finite.

        Returns:
            A chainable :class:`Sphere` builder bound to the newly added
            collider.

        Raises:
            ValueError: If the position is not three finite numbers, or the
                radius is not a positive finite number.

        Example::

            solver.add_sphere(position=(0, 0, 1.0), radius=0.25)
        """
        from ...core import mutation
        try:
            mutation.add_invisible_sphere(position, radius)
        except mutation.MutationError as e:
            raise ValueError(str(e))
        return _InvisibleSphereBuilder.attach_to_last()

    # [feature] api:_Solver.get_invisible_colliders
    @blender_api
    def get_invisible_colliders(self) -> list:
        """Return every invisible collider as a list of ``(type, name)`` tuples.

        *type* is one of ``"WALL"`` or ``"SPHERE"``.

        Example::

            for kind, name in solver.get_invisible_colliders():
                print(kind, name)
        """
        state = get_addon_data(bpy.context.scene).state
        return [(c.collider_type, c.name) for c in state.invisible_colliders]

    # [feature] api:_Solver.clear_invisible_colliders
    @blender_api
    def clear_invisible_colliders(self) -> "_Solver":
        """Remove every invisible collider.

        Returns:
            ``self`` for chaining.

        Example::

            solver.clear_invisible_colliders()
        """
        from ...core import mutation
        mutation.clear_invisible_colliders()
        return self

    # -- Deformation caches --------------------------------------------------

    # [feature] api:_Solver.recapture_all_deformations
    @blender_api
    def recapture_all_deformations(self) -> "_Solver":
        """Re-capture every deforming STATIC collider and every animated pin.

        Statics are captured first, then pins.

        Note:
            This returns once the first capture starts; the rest run on Blender's
            event loop.  Schedule dependent work and gate it on
            :meth:`is_capture_running`.  ``--background`` Blender captures
            nothing.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If there is nothing to re-capture, or during a capture,
                bake, encode, Render Animation, Resolve Intersections, fetch or
                simulation.

        Example::

            import bpy

            def transfer_when_captured():
                if solver.is_capture_running():
                    return 0.1  # come back in 100 ms
                solver.transfer_data()
                return None

            solver.recapture_all_deformations()
            bpy.app.timers.register(transfer_when_captured)
        """
        from ...mcp.handlers import object_ops

        _handler_result(object_ops.recapture_all_deformations)
        return self

    # [feature] api:_Solver.clear_all_deformations
    @blender_api
    def clear_all_deformations(self) -> "_Solver":
        """Delete every captured deformation cache in the scene.

        It covers STATIC and animated-pin captures, plus orphaned caches.
        Deformers stay, so :meth:`recapture_all_deformations` rebuilds them.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If there is no cache, or during a capture, bake, encode,
                Render Animation or Resolve Intersections.

        Example::

            solver.clear_all_deformations()
        """
        from ...mcp.handlers import object_ops

        _handler_result(object_ops.clear_all_deformations)
        return self

    # [feature] api:_Solver.is_capture_running
    @blender_api
    def is_capture_running(self) -> bool:
        """True while a STATIC or pin deformation capture is in flight.

        Poll it from a timer or handler, since captures advance on Blender's event loop.

        Example::

            import bpy

            def report_when_done():
                if solver.is_capture_running():
                    return 0.1  # come back in 100 ms
                print("captures finished")
                return None

            bpy.app.timers.register(report_when_done)
        """
        from ...ui.dynamics import pin_capture_ops, static_deform_ops

        return bool(
            static_deform_ops.is_capture_running()
            or pin_capture_ops.is_pin_capture_running()
        )

    # -- Cache export --------------------------------------------------------

    # [feature] api:_Solver.export_usd
    @blender_api
    def export_usd(self, filepath: str) -> "_Solver":
        """Export the simulated mesh sequence as a USD cache.

        The scene is untouched.
        All frames must be fetched first.
        Rod and curve objects are omitted; see :meth:`get_unexportable_curves`.

        Args:
            filepath: Destination; ``//`` means blend-relative.  The suffix picks
                the flavor: ``.usdc``, ``.usda``, ``.usd`` or ``.usdz``.  The
                parent directory must exist.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If frames are unfetched, a run, bake or capture is in
                flight, or the scene is in Edit or Sculpt mode.  Also if there is
                no mesh sequence, the directory is missing, or the export fails.

        Example::

            solver.export_usd("/tmp/drape.usdc")
        """
        from ...mcp.handlers import simulation

        _handler_result(simulation.export_usd, filepath=filepath)
        return self

    # [feature] api:_Solver.export_alembic
    @blender_api
    def export_alembic(self, filepath: str) -> "_Solver":
        """Export the simulated mesh sequence as an Alembic (ABC) cache.

        The scene is untouched.
        All frames must be fetched first.
        Rod and curve objects are omitted; see :meth:`get_unexportable_curves`.

        Args:
            filepath: Destination ``.abc``; ``//`` means blend-relative.  The
                parent directory must exist.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If frames are unfetched, a run, bake or capture is in
                flight, or the scene is in Edit or Sculpt mode.  Also if there is
                no mesh sequence, the directory is missing, or the export fails.

        Example::

            solver.export_alembic("/tmp/drape.abc")
        """
        from ...mcp.handlers import simulation

        _handler_result(simulation.export_alembic, filepath=filepath)
        return self

    # [feature] api:_Solver.get_unexportable_curves
    @blender_api
    def get_unexportable_curves(self) -> list[str]:
        """Names of simulated curves that USD and Alembic export omit.

        Bake Animation carries them.

        Example::

            missing = solver.get_unexportable_curves()
            if missing:
                print("not exported:", ", ".join(missing))
            solver.export_usd("/tmp/drape.usdc")
        """
        from ...ui.dynamics.export_ops import _excluded_sim_curves

        return _excluded_sim_curves(bpy.context)

    # -- Fallback ------------------------------------------------------------

    def __getattr__(self, name):
        # Only a name the add-on registered as an operator. bpy.ops answers
        # ANY name with a function that fails when called, so every probe a
        # library makes (hasattr(solver, "_repr_html_") by IPython, a
        # misspelled tool) would find a method that is not there.
        operators = bpy.ops.zozo_contact_solver
        if name.startswith("_") or name not in dir(operators):
            raise AttributeError(
                f"solver has no method or tool '{name}'; the tools are the "
                "operators of bpy.ops.zozo_contact_solver")
        return getattr(operators, name)

solver = _Solver()
