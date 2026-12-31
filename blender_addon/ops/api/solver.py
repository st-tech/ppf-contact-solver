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
from ...core.utils import SIMULATED_TRIM_KEY, TRIM_FIRST_KEY
from ...core.availability import require_editable_scene


def _is_vertex(at) -> bool:
    """Whether *at* is the number of a vertex, and not a place. An array of
    two values has ``__index__`` too, but also a length."""
    return hasattr(at, "__index__") and not hasattr(at, "__len__")


def _vertex_runs(along) -> list:
    """*along*, one run of vertices or a list of runs, as a list of runs."""
    along = list(along)
    return [[int(v) for v in run] for run in ([along] if along and _is_vertex(along[0]) else along)]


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
    from ...mcp.deferred import run_inline
    from ...mcp.undo_steps import scene_not_editable

    # What the tool's wrapper does before the body, less the property ranges a
    # script keeps Blender's clamp for: a copy of the scene is told apart from
    # its original, and every argument is read as the tool reads it, so a NaN,
    # a number past single precision, a spelling in another case or a fraction
    # for a frame is met as the tool meets it instead of reaching a property.
    locked = scene_not_editable(handler.__name__, kwargs)
    if locked is not None:
        raise ValueError(locked)
    settle_shared_uuids()
    try:
        # A tool that presses a sliced operator is a generator: a script
        # gets the finished result.
        return run_inline(handler._original_func(
            **api_arguments(handler._original_func, kwargs)))
    except MCPError as e:
        raise ValueError(str(e))


# ---------------------------------------------------------------------------
# Solver (top-level entry point)
# ---------------------------------------------------------------------------

def _pin_vertex_keys(groups, mine) -> list:
    """``(mesh, doomed)`` for the vertex keyframes the keyframed pins of
    *groups* wrote: ``doomed(fcurve)`` is true of one.

    Only the ``vertices[i].co`` curves of a pin's own vertices go, on a mesh
    no group outside *mine* holds. Any other animation of the mesh stays.
    """
    from ...core.encoder.pin import _get_pin_indices
    from ...core.pc2 import held_outside, uuids_held_outside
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
    return [
        (mesh, lambda fc, indices=indices: (
            (m := pattern.match(fc.data_path)) is not None
            and int(m.group(1)) in indices))
        for mesh, indices in doomed.values()
    ]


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
                Resolve Intersections, fetch or simulation runs.  Also when a
                key it removes is in an action linked from another .blend.
                Nothing changes.

        Returns:
            ``self`` for chaining.

        Example::

            solver.clear()
            solver.param.gravity = (0, 0, -9.8)
        """
        require_editable_scene()
        from ...ui.solver import solver_cache_delete_refusal

        refusal = solver_cache_delete_refusal()
        if refusal:
            raise RuntimeError(f"Cannot clear the solver: {refusal}")
        from ...models.groups import iterate_active_object_groups
        from ...core.uuid_registry import object_index, resolve_assigned
        from ...core.linked_data import linked_key_removal_refusal
        from ...ui.dynamics.utils import reset_object_display, scene_key_removal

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
        pin_keys = _pin_vertex_keys(
            iterate_active_object_groups(bpy.context.scene), mine)
        # Every key this call removes is asked about before anything goes.
        refusal = linked_key_removal_refusal(
            [(mesh.name, mesh, doomed) for mesh, doomed in pin_keys]
            + [scene_key_removal(
                bpy.context.scene,
                iterate_active_object_groups(bpy.context.scene), state=True)])
        if refusal:
            raise RuntimeError(f"Cannot clear the solver: {refusal}")
        from ...core.utils import remove_id_fcurves
        for mesh, doomed in pin_keys:
            remove_id_fcurves(mesh, doomed)
        for group in iterate_active_object_groups(bpy.context.scene):
            with object_index():
                for assigned in group.assigned_objects:
                    member = resolve_assigned(assigned)
                    # An object a group of another scene holds keeps its tint.
                    if member is not None and not held_outside(assigned.uuid, mine, held):
                        reset_object_display(member)
            group.reset_to_defaults()

        # A keyframe on a scene setting would drive it away from the default
        # at the next frame.
        from ...core.utils import remove_id_curves
        from ...models.groups import state_data_path
        remove_id_curves(bpy.context.scene, state_data_path() + ".")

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
        # The object pickers list every object each time one is set or read.
        with object_index():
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
        # The statistics and the air of the frames the record held go with it.
        from ...core.fluid_cache import clear_fluid_cache
        from ...core.statistics_cache import clear_statistics_cache

        clear_statistics_cache()
        clear_fluid_cache()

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
        _safe_clear(state.tacks.clear)
        state.tacks_index = -1
        _safe_clear(state.fluid_sims.clear)
        state.fluid_sims_index = -1
        for obj in [o for o in bpy.context.scene.objects if SIMULATED_TRIM_KEY in o]:
            del obj[SIMULATED_TRIM_KEY]
            obj.pop(TRIM_FIRST_KEY, None)
        if hasattr(state, "invisible_colliders"):
            _safe_clear(state.invisible_colliders.clear)
            state.invisible_colliders_index = 0
        if hasattr(state, "dyn_params"):
            _safe_clear(state.dyn_params.clear)
            state.dyn_params_index = -1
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

    # [feature] api:_Solver.set_merge_pair_properties
    @blender_api
    def set_merge_pair_properties(self, object_a: str, object_b: str, *,
                                  stitch_stiffness=None, weld=None,
                                  show_stitch=None) -> "_Solver":
        """Set one merge pair's stitch stiffness, weld and stitch drawing.

        Omitted arguments stay. The rules are those of the
        ``set_merge_pair_properties`` tool.

        Args:
            object_a: Name of one object of the pair.
            object_b: Name of the other, in either order.
            stitch_stiffness: Stiffness of this pair's stitch, 0 or greater.
            weld: Make the seam bend like the cloth around it (two SHELL
                objects). A snapped pair needs a new snap afterwards.
            show_stitch: Draw this pair's stitch in the viewport.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If there is no such pair or a value is refused.

        Example::

            solver.sew_seam("Front", [0, 1, 2], "Back", [0, 1, 2])
            solver.set_merge_pair_properties(
                "Front", "Back", weld=True, stitch_stiffness=5.0)
        """
        from ...mcp.handlers import scene as scene_tools
        _handler_result(
            scene_tools.set_merge_pair_properties, object_a=object_a,
            object_b=object_b, stitch_stiffness=stitch_stiffness,
            show_stitch=show_stitch, weld=weld)
        return self

    # [feature] api:_Solver.check_start_pose
    @blender_api
    def check_start_pose(self) -> dict:
        """Check the start pose for what a Transfer would refuse.

        Runs in Blender, without a connection, and changes nothing. The result
        holds ``clean``, ``crossing`` and ``too_close`` (per pair of objects),
        ``off_pattern`` and ``over_strain`` (per shell), ``squeezed`` (per
        patch), ``refused`` and ``not_checked``.
        ``clean`` is true only when everything was tested and nothing was
        found; rigid (PDRD) bodies are tested as shells are, and rods by
        their segments.
        ``slides`` names the top edge of each garment that would slide down the
        body; :meth:`hold_edge` holds it.  Transfer takes such a garment.
        ``moves_early`` names each body that starts to move, and its frame,
        before the frames of Sew First are over.

        Example::

            report = solver.check_start_pose()
            assert report["clean"], report
        """
        from ...mcp.handlers import simulation

        return _handler_result(simulation.check_start_pose)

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

    # -- Tailoring seams -----------------------------------------------------
    #
    # A seam sews a run of edges of one SHELL piece to a run of another, by arc
    # length. Each side is a list of vertex numbers in order: no edit mode.

    # [feature] api:_Solver.get_edge_run
    @blender_api
    def get_edge_run(self, object_name: str, edges="selected") -> list[dict]:
        """Find the runs of connected edges among some edges, as vertex chains.

        Args:
            object_name: Name of a mesh object.
            edges: Edge numbers, or ``"selected"`` for the Edit Mode selection.

        Returns:
            One dict per run: ``vertices`` (in order), ``closed``, ``length``.

        Raises:
            ValueError: If the object is not a mesh or no edge is given.

        Example::

            run = solver.get_edge_run("Sleeve", "0-9")[0]["vertices"]
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.get_edge_run, object_name=object_name, edges=edges)["runs"]

    # [feature] api:_Solver.sew_seam
    @blender_api
    def sew_seam(self, object_a: str, vertices_a, object_b: str, vertices_b, *,
                 name: str = "", reverse=None, notches=None,
                 stride: int = 1, ease: str = "uniform",
                 ease_power: float = 2.0, auto_notches: bool = False,
                 fold_angle=None, fold_side: str = "",
                 weld=None, stitch_stiffness=None, pleated: bool = False,
                 allowance=None, allowance_width=None, allowance_on: str = "", welded=None,
                 weld_when_closed=None) -> dict:
        """Sew a run of edges of A to a run of edges of B.

        Both objects must be SHELL.  Each vertex of A is tied to the point of
        B at the same fraction of the way along the seam.  A longer side is
        eased in.  Each step of a run follows an edge of the mesh, so a list
        that skips vertices, such as ``[0, 2, 4]``, is refused.  The merge pair is made when the objects have none.

        Args:
            object_a: Name of the piece whose vertices are tied.
            vertices_a: Vertex numbers of A's run, in order.
            object_b: Name of the piece sewn to.
            vertices_b: Vertex numbers of B's run, in order.
            name: A label for the seam.
            reverse: ``True`` when B runs against A.  ``None`` picks the
                better direction.
            notches: Pairs ``(i, j)`` of chain positions: position ``i`` of A
                meets position ``j`` of B.
            stride: Tie every n-th vertex of A.
            ease: Where the extra length is gathered: ``"uniform"``,
                ``"middle"``, ``"start"`` or ``"end"``.
            ease_power: How sharply it gathers (1 or more).
            auto_notches: Notch each pair of corresponding corners.
            fold_angle: The angle in degrees the seam rests at while the
                pair's weld is on, from -180 to 180.  0 is flat, 180 lays the
                pieces on each other.  Positive folds toward the front, where
                the face normals point.  ``None`` leaves a seam sewn again as
                it was, and a new one flat.
            fold_side: The piece whose front ``fold_angle`` is given for.
                Needed only where the fronts of the two pieces look to
                opposite sides.
            weld: ``True`` makes the pair's seams bend like the cloth around
                them. ``None`` leaves the pair's own.
            stitch_stiffness: Stiffness of the pair's stitch, 0 or greater.
                ``None`` leaves the pair's own.
            pleated: ``True`` for pleats, where A runs back and forth along B.
                Where A lies at B, each vertex ties to the point of B beside
                it.  Laid anywhere else, A ties as it is pressed, from one end
                of B to the other.  B is then the run the whole pressed edge
                covers.  Takes no notches, ``reverse`` or ease.
            allowance: How the cloth beyond the seam lies: ``"none"``,
                ``"open"``, ``"to_one_side"`` or ``"felled"``.  The solve makes
                the strip along the seam as stiff as its layers.  ``None``
                leaves a seam sewn again as it was, and a new one without.
            allowance_width: How far the layers reach from the seam, in
                meters.  0.01 for a new one.
            allowance_on: The piece the allowances lie on with ``"to_one_side"``
                and ``"felled"``.  A for a new one.
            welded: ``True`` joins the two edges vertex to vertex in the
                simulation, so they cannot slide.  Both must be divided alike
                and start together.  It may fold where the fronts of its two
                sides agree.  ``None`` leaves a seam as it was, and a
                new one stitched.
            weld_when_closed: ``True`` sews the seam first and joins its two
                edges once it has closed, from the end of Sew First on.  Both
                must be divided alike but may start apart.  It may fold where
                the fronts of its two sides agree.  ``None`` leaves a seam as it was.

        Returns:
            ``pair``, ``seam`` (its index), ``ties``, ``ease_percent``,
            ``ease_level``, ``ease_taken_up`` and ``gap_status``.

        Raises:
            ValueError: If the objects, runs or pair are refused.

        Example::

            solver.sew_seam("Sleeve", [0, 1, 2, 3], "Body", [10, 11, 12],
                            weld=True)
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.sew_seam, object_a=object_a, vertices_a=vertices_a,
            object_b=object_b, vertices_b=vertices_b, name=name,
            reverse=reverse, notches=notches, stride=stride, ease=ease,
            ease_power=ease_power, auto_notches=auto_notches,
            fold_angle=fold_angle, fold_side=fold_side,
            weld=weld, stitch_stiffness=stitch_stiffness, pleated=pleated,
            allowance=allowance, allowance_width=allowance_width, allowance_on=allowance_on, welded=welded,
            weld_when_closed=weld_when_closed)

    # [feature] api:_Solver.flatten_to_pattern
    @blender_api
    def flatten_to_pattern(self, object_name: str, uv_map: str = "UVMap") -> float:
        """Lay a curved piece flat with as little stretch as possible.

        Writes it in meters to *uv_map*, which is overwritten, for
        ``set_rest_shape_source(source="UV_PATTERN")`` at scale 1.

        Args:
            object_name: Name of the mesh: one part with one outline.
            uv_map: UV map to write; made when missing.

        Returns:
            The worst stretch in percent.

        Raises:
            ValueError: If the piece cannot be laid flat.

        Example::

            worst = solver.flatten_to_pattern("Front", uv_map="UVMap")
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.flatten_to_pattern, object_name=object_name,
            uv_map=uv_map)["worst_stretch_percent"]

    # [feature] api:_Solver.get_seams
    @blender_api
    def get_seams(self, object_a: str = "", object_b: str = "") -> list[dict]:
        """List the seams of every merge pair, or of one pair.

        Args:
            object_a: One piece of the pair. Empty lists every pair.
            object_b: The other piece.

        Example::

            for pair in solver.get_seams():
                print(pair["object_a"], pair["seams"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.list_seams, object_a=object_a, object_b=object_b)["pairs"]

    # [feature] api:_Solver.add_stitch_line
    @blender_api
    def add_stitch_line(self, object_name: str, points=None, *, curve_name: str = "",
                        edges=None, closed: bool = False, name: str = "",
                        preset: str = "TOPSTITCH", stretch=None, bend=None,
                        shorten=None, color=None) -> dict:
        """Add a line of thread to a mesh: edges with a stiffness of their own.

        Give exactly one of ``points``, ``curve_name`` or ``edges``. With
        points or a curve the mesh is cut so that edges follow the line. A sewn
        object refuses that, so draw lines before sewing.

        Args:
            object_name: Name of the mesh.
            points: World points on the surface, in order.
            curve_name: Name of a curve object lying on the surface.
            edges: Runs of vertex numbers along existing edges.
            closed: ``True`` joins the last point to the first.
            name: Name of the line. A line of that name is replaced.
            preset: ``"TOPSTITCH"``, ``"GATHER"``, ``"ELASTIC"`` or ``"BONING"``.
            stretch: Thread stiffness, replacing the preset's.
            bend: Bend stiffness, replacing the preset's.
            shorten: Part of its length the thread pulls in (0 to 0.5).
            color: ``[r, g, b]`` of the line in the viewport, each in 0 to 1.

        Returns:
            ``line`` (its name), ``edge_count`` and ``vertex_count``.

        Raises:
            ValueError: If the line cannot be made.

        Example::

            solver.add_stitch_line("Shirt", [(-0.2, 0, 0), (0.2, 0, 0)],
                                   preset="GATHER")
        """
        from ...mcp.handlers import stitch_lines as line_tools
        return _handler_result(
            line_tools.add_stitch_line, object_name=object_name, points=points,
            curve_name=curve_name, edges=edges, closed=closed, name=name,
            preset=preset, stretch=stretch, bend=bend, shorten=shorten, color=color)

    # [feature] api:_Solver.set_stitch_line
    @blender_api
    def set_stitch_line(self, object_name: str, line: str, *, preset: str = "",
                        stretch=None, bend=None, shorten=None,
                        new_name: str = "") -> "_Solver":
        """Change the thread of a stitch line.

        Args:
            object_name: Name of the mesh.
            line: Name of the line, as :meth:`get_stitch_lines` reports it.
            preset: Kind of thread (``TOPSTITCH``, ``GATHER``, ``ELASTIC``, ``BONING``), setting all three values.
            stretch: Thread stiffness.
            bend: Bend stiffness.
            shorten: Part of its length the thread pulls in (0 to 0.5).
            new_name: A new name for the line.

        Raises:
            ValueError: If there is no such line.

        Example::

            solver.set_stitch_line("Shirt", "Line 1", shorten=0.1)
        """
        from ...mcp.handlers import stitch_lines as line_tools
        _handler_result(
            line_tools.set_stitch_line, object_name=object_name, line=line,
            preset=preset, stretch=stretch, bend=bend, shorten=shorten,
            new_name=new_name)
        return self

    # [feature] api:_Solver.remove_stitch_line
    @blender_api
    def remove_stitch_line(self, object_name: str, line: str) -> "_Solver":
        """Make the edges of a stitch line plain cloth.

        Args:
            object_name: Name of the mesh.
            line: Name of the line.

        Raises:
            ValueError: If there is no such line.

        Example::

            solver.remove_stitch_line("Shirt", "Line 1")
        """
        from ...mcp.handlers import stitch_lines as line_tools
        _handler_result(line_tools.remove_stitch_line, object_name=object_name, line=line)
        return self

    # [feature] api:_Solver.get_stitch_lines
    @blender_api
    def get_stitch_lines(self, object_name: str) -> list[dict]:
        """List the stitch lines of a mesh.

        Args:
            object_name: Name of the mesh.

        Example::

            for line in solver.get_stitch_lines("Shirt"):
                print(line["name"], line["length"])
        """
        from ...mcp.handlers import stitch_lines as line_tools
        return _handler_result(line_tools.list_stitch_lines, object_name=object_name)["lines"]

    # [feature] api:_Solver.add_fluid_sim
    @blender_api
    def add_fluid_sim(self, name: str = "", **settings) -> "_Solver":
        """Add a fluid simulator: air that pushes the objects and is pushed by them.

        A group takes part when its ``param.fluid_sim`` names the simulator.

        Args:
            name: Its name, which no other simulator may have. Empty picks a free one.
            **settings: The settings of :meth:`set_fluid_sim`.

        Raises:
            ValueError: If the name is taken or a setting is refused.

        Example::

            solver.add_fluid_sim("Air", cell_size=0.03, wind=(0.0, 1.0, 0.0))
            solver.set_fluid_emitter("Air", "Vent", velocity=(0.0, 0.0, 2.0))
            cloth.param.fluid_sim = "Air"
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        added = _handler_result(fluid_tools.add_fluid_sim, name=name)["name"]
        if settings:
            try:
                self.set_fluid_sim(added, **settings)
            except (TypeError, ValueError):
                self.remove_fluid_sim(added)
                raise
        return self

    # [feature] api:_Solver.set_fluid_sim
    @blender_api
    def set_fluid_sim(self, name: str, *, new_name: str | None = None, cell_from: str | None = None,
                      cell_size: float | None = None, cells_per_edge: float | None = None,
                      smallest_cell: float | None = None, object_share: float | None = None,
                      max_cells: int | None = None, air_density: float | None = None, wind=None,
                      vorticity: float | None = None,
                      detail: float | None = None, surface_cells: int | None = None,
                      levels: int | None = None, rebuild_every: int | None = None,
                      max_iterations: int | None = None, residual: float | None = None,
                      residual_speed: float | None = None, sweeps: int | None = None,
                      stop_unsolved: bool | None = None,
                      two_way: bool | None = None) -> "_Solver":
        """Change the settings of a fluid simulator. One left out keeps its value.

        Args:
            name: Name of the simulator.
            new_name: A new name. The groups that picked it keep it.
            cell_from: "VALUE" for cell_size, "TRIANGLE" for the smallest triangles of the objects.
            cell_size: Size of the smallest cells of air, in scene units.
            cells_per_edge: With "TRIANGLE", cells along the edge of the smallest triangles.
            smallest_cell: With "TRIANGLE", the cells never get smaller than this.
            object_share: With "TRIANGLE", most of max_cells the grid around the objects may take at the start.
            max_cells: Most cells it may use.
            air_density: Weight of the air, in kg/m^3.
            wind: Velocity of the air at the start and far away, in m/s along Blender's world axes.
            vorticity: Strengthens small swirls, from 0 to 1.
            detail: How readily the moving air gets smaller cells, from 0.1 to 10.
            surface_cells: Cells of the smallest size kept on each side of an object's surface.
            levels: Most cell sizes the grid may use, each twice the one before.
            rebuild_every: Steps between two rebuilds of the grid.
            max_iterations: Most iterations of each step's pressure solve, from 1 to 10000.
            residual: The pressure solve ends when its error is this part of what it started from, from 0.000001 to 0.1.
            residual_speed: The pressure solve also ends when the flow still left into a cell is below this in the mean, in m/s. 0 turns it off.
            sweeps: Smoothing sweeps on each level of the pressure solver's cycle, from 1 to 16.
            stop_unsolved: True ends the simulation when a pressure solve reaches max_iterations before its residual. False goes on.
            two_way: False lets the objects move the air without feeling it.

        Raises:
            ValueError: If there is no such simulator or a value is refused.

        Example::

            solver.set_fluid_sim("Air", vorticity=0.3)
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(
            fluid_tools.set_fluid_sim, name=name, new_name=new_name, cell_from=cell_from,
            cell_size=cell_size, cells_per_edge=cells_per_edge, smallest_cell=smallest_cell,
            object_share=object_share,
            max_cells=max_cells, air_density=air_density, wind=None if wind is None else list(wind),
            vorticity=vorticity, detail=detail, surface_cells=surface_cells, levels=levels, rebuild_every=rebuild_every,
            max_iterations=max_iterations, residual=residual, residual_speed=residual_speed,
            sweeps=sweeps, stop_unsolved=stop_unsolved, two_way=two_way)
        return self

    # [feature] api:_Solver.remove_fluid_sim
    @blender_api
    def remove_fluid_sim(self, name: str) -> "_Solver":
        """Remove a fluid simulator and its emitters. The emitters' objects stay in the scene.

        Args:
            name: Name of the simulator.

        Raises:
            ValueError: If there is no such simulator.

        Example::

            solver.remove_fluid_sim("Air")
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(fluid_tools.remove_fluid_sim, name=name)
        return self

    # [feature] api:_Solver.get_fluid_sims
    @blender_api
    def get_fluid_sims(self) -> list[dict]:
        """List the fluid simulators with their settings, the groups they influence and their emitters.

        Example::

            for sim in solver.get_fluid_sims():
                print(sim["name"], sim["cell_size"], len(sim["emitters"]))
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        return _handler_result(fluid_tools.list_fluid_sims)["fluid_sims"]

    # [feature] api:_Solver.set_fluid_emitter
    @blender_api
    def set_fluid_emitter(self, fluid_sim: str, object_name: str, *, velocity=None,
                          use_frame_range: bool | None = None, frame_start: int | None = None,
                          frame_end: int | None = None, aim: str | None = None,
                          speed: float | None = None) -> "_Solver":
        """Make a closed mesh blow air into a fluid simulator, or change how it does.

        The air inside it moves at its velocity, plus the object's own motion.

        Args:
            fluid_sim: Name of the simulator.
            object_name: Name of the mesh object, which is in no dynamics group.
            velocity: Speed at which the air is blown out, in m/s along Blender's world axes.
            use_frame_range: Blow only from ``frame_start`` to ``frame_end``.
            frame_start: Frame at which it starts to blow.
            frame_end: Frame at which it stops.
            aim: ``"WORLD"`` blows at ``velocity``; ``"OBJECT"`` at ``speed`` along the object's own Z axis.
            speed: Speed in m/s along the object's own Z axis.

        Raises:
            ValueError: If the simulator or object is not there, or the mesh is not closed.

        Example::

            solver.set_fluid_emitter("Air", "Vent", velocity=(0.0, 0.0, 2.0),
                                     use_frame_range=True, frame_start=1, frame_end=40)
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(
            fluid_tools.set_fluid_emitter, fluid_sim=fluid_sim, object_name=object_name,
            velocity=None if velocity is None else list(velocity),
            use_frame_range=use_frame_range, frame_start=frame_start, frame_end=frame_end,
            aim=aim, speed=speed)
        return self

    # [feature] api:_Solver.aim_air_nozzle
    @blender_api
    def aim_air_nozzle(self, fluid_sim: str, object_name: str, point) -> "_Solver":
        """Turn an emitter so that its own Z axis points at a place.

        Args:
            fluid_sim: Name of the simulator.
            object_name: Name of the emitter's object.
            point: Where to aim, in the world.

        Raises:
            ValueError: If the object is not an emitter of the simulator.

        Example::

            solver.aim_air_nozzle("Air", "Air Nozzle", (0.0, 0.0, 1.0))
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(fluid_tools.aim_air_nozzle, fluid_sim=fluid_sim,
                        object_name=object_name, point=list(point))
        return self

    # [feature] api:_Solver.resize_air_nozzle
    @blender_api
    def resize_air_nozzle(self, fluid_sim: str, object_name: str, radius: float, *,
                          axis: str = "X") -> "_Solver":
        """Set the size of the opening of a nozzle.

        Args:
            fluid_sim: Name of the simulator.
            object_name: Name of the emitter's object.
            radius: Half the width of the opening along the axis.
            axis: ``"X"`` or ``"Y"``, an axis of the opening.

        Raises:
            ValueError: If the object is not a nozzle of the simulator or the radius is not above 0.

        Example::

            solver.resize_air_nozzle("Air", "Air Nozzle", 0.08)
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(fluid_tools.resize_air_nozzle, fluid_sim=fluid_sim,
                        object_name=object_name, radius=radius, axis=axis)
        return self

    # [feature] api:_Solver.add_air_nozzle
    @blender_api
    def add_air_nozzle(self, fluid_sim: str, *, shape: str = "ROUND", radius: float | None = None,
                       width: float | None = None, height: float | None = None,
                       length: float | None = None,
                       speed: float = 5.0, location=None, direction=None,
                       name: str = "Air Nozzle") -> str:
        """Make a nozzle that blows air into a fluid simulator, and select it.

        Args:
            fluid_sim: Name of the simulator.
            shape: ``"ROUND"`` or ``"SLOT"``.
            radius: Radius of a round opening; 0.05 when left out. Not for a slot.
            width: Width of a slot; 0.1 when left out. Not for a round opening.
            height: Height of a slot; 0.02 when left out. Not for a round opening.
            length: Length of the body; 6 times the simulator's cell_size when left out.
            speed: Speed in m/s at which it blows.
            location: Middle of the opening; the 3D cursor when left out.
            direction: Where it blows, in world axes; +X when left out.
            name: Name of the new object.

        Returns:
            The name of the new object.

        Raises:
            ValueError: If the simulator is not there or a size is not above 0.

        Example::

            name = solver.add_air_nozzle("Air", location=(0, 0, 1), direction=(1, 0, 0), speed=8.0)
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        return _handler_result(
            fluid_tools.add_air_nozzle, fluid_sim=fluid_sim, shape=shape, radius=radius,
            width=width, height=height, length=length, speed=speed,
            location=None if location is None else list(location),
            direction=None if direction is None else list(direction), name=name)["object"]

    # [feature] api:_Solver.remove_fluid_emitter
    @blender_api
    def remove_fluid_emitter(self, fluid_sim: str, object_name: str) -> "_Solver":
        """Stop an object from blowing air. The object stays in the scene.

        Args:
            fluid_sim: Name of the simulator.
            object_name: Name of the emitter's object.

        Raises:
            ValueError: If the object is not an emitter of the simulator.

        Example::

            solver.remove_fluid_emitter("Air", "Vent")
        """
        from ...mcp.handlers import fluid_sim as fluid_tools
        _handler_result(fluid_tools.remove_fluid_emitter, fluid_sim=fluid_sim, object_name=object_name)
        return self

    # [feature] api:_Solver.add_rest_angle_map
    @blender_api
    def add_rest_angle_map(self, object_name: str, source_type: str = "RANDOM", *,
                           source_name: str = "", name: str = "", strength: float = 1.0,
                           height=None, size=None, seed: int = 0,
                           elongation: float = 1.0, direction: float = 0.0,
                           mask: str = "", keep_folds: bool = True, enabled: bool = True,
                           strength_keys=None) -> str:
        """Let a shell rest weakly wrinkled instead of flat.

        A map adds an angle to the rest angle of each edge. Several maps of one
        object add up.

        Args:
            object_name: Name of the mesh.
            source_type: ``"RANDOM"`` for smooth random wrinkles,
                ``"VERTEX_GROUP"`` for a painted height, or
                ``"EDGE_ATTRIBUTE"`` for degrees held on the edges.
            source_name: The vertex group or the edge attribute.
            name: Name of the map. A map of that name is replaced.
            strength: How much of the map is used.
            height: Height of the wrinkles, or of weight 1, in world units.
                Left out, ``"RANDOM"`` takes a twentieth of ``size``.
            size: Distance from one wrinkle to the next, at least four edges of
                the mesh. ``"RANDOM"`` only. Left out, a size the mesh can
                show; ``get_rest_angle_maps`` tells it.
            seed: Another seed gives other wrinkles. ``"RANDOM"`` only.
            elongation: How many times longer the wrinkles are than wide.
                ``"RANDOM"`` only. Above 1 the mesh needs a UV map.
            direction: Which way long wrinkles run, in degrees in the UV map:
                0 along U, 90 along V.
            mask: Vertex group that limits the map.
            keep_folds: ``True`` leaves edges with a fold line at their angle.
            enabled: ``False`` keeps the map without using it.
            strength_keys: Strength over time as ``[(frame, strength), ...]``,
                straight between keys. Replaces ``strength``.

        Returns:
            The name of the map.

        Raises:
            ValueError: If the map cannot be made.

        Example::

            solver.add_rest_angle_map("Shirt", height=0.005, size=0.1, seed=3,
                                      strength_keys=[(1, 0.0), (24, 1.0)])
        """
        from ...mcp.handlers import angle_maps as map_tools
        return _handler_result(
            map_tools.add_rest_angle_map, object_name=object_name,
            source_type=source_type, source_name=source_name, name=name,
            strength=strength, height=height, size=size, seed=seed,
            elongation=elongation, direction=direction, mask=mask,
            keep_folds=keep_folds, enabled=enabled,
            strength_keys=strength_keys)["map"]

    # [feature] api:_Solver.set_rest_angle_map
    @blender_api
    def set_rest_angle_map(self, object_name: str, map_name: str, *, source_type=None,
                           source_name=None, strength=None, height=None, size=None,
                           seed=None, elongation=None, direction=None, mask=None, keep_folds=None, enabled=None,
                           strength_keys=None, new_name: str = "") -> "_Solver":
        """Change a rest angle map. What is left out stays.

        ``strength`` or ``strength_keys`` replaces the keys the map has.

        Args:
            object_name: Name of the mesh.
            map_name: Name of the map.
            source_type: Where the angles come from.
            source_name: The vertex group or the edge attribute.
            strength: How much of the map is used, at every frame. Removes its keys.
            height: Height of the wrinkles, or of weight 1.
            size: Distance from one wrinkle to the next.
            seed: Another seed gives other wrinkles.
            elongation: How many times longer the wrinkles are than wide.
            direction: Which way long wrinkles run, in degrees in the UV map.
            mask: Vertex group that limits the map. Empty is everywhere.
            keep_folds: True leaves edges with a fold line at their own angle.
            enabled: False keeps the map without using it.
            strength_keys: Strength over time as ``[[frame, strength], ...]``. Replaces the keys; ``[]`` removes them and leaves the highest as the strength.
            new_name: A new name for the map.

        Raises:
            ValueError: If there is no such map or a value is refused.

        Example::

            solver.set_rest_angle_map("Shirt", "Map 1", seed=8)
        """
        from ...mcp.handlers import angle_maps as map_tools
        _handler_result(
            map_tools.set_rest_angle_map, object_name=object_name, map_name=map_name,
            source_type=source_type, source_name=source_name, strength=strength,
            height=height, size=size, seed=seed,
            elongation=elongation, direction=direction, mask=mask, keep_folds=keep_folds,
            enabled=enabled, strength_keys=strength_keys, new_name=new_name)
        return self

    # [feature] api:_Solver.key_rest_angle_map
    @blender_api
    def key_rest_angle_map(self, object_name: str, map_name: str, frame: int,
                           strength: float) -> "_Solver":
        """Key the strength of a rest angle map at a frame.

        Args:
            object_name: Name of the mesh.
            map_name: Name of the map.
            frame: Blender frame.
            strength: How much of the map is used there.

        Raises:
            ValueError: If there is no such map or a value is refused.

        Example::

            # From one map to another over a second.
            for name, a, b in (("Soft", 1, 0), ("Crumpled", 0, 1)):
                solver.key_rest_angle_map("Shirt", name, 40, a)
                solver.key_rest_angle_map("Shirt", name, 64, b)
        """
        from ...mcp.handlers import angle_maps as map_tools
        _handler_result(map_tools.key_rest_angle_map, object_name=object_name,
                        map_name=map_name, frame=frame, strength=strength)
        return self

    # [feature] api:_Solver.remove_rest_angle_map
    @blender_api
    def remove_rest_angle_map(self, object_name: str, map_name: str) -> "_Solver":
        """Remove a rest angle map and its keys.

        Args:
            object_name: Name of the mesh.
            map_name: Name of the map.

        Raises:
            ValueError: If there is no such map.

        Example::

            solver.remove_rest_angle_map("Shirt", "Map 1")
        """
        from ...mcp.handlers import angle_maps as map_tools
        _handler_result(map_tools.remove_rest_angle_map, object_name=object_name, map_name=map_name)
        return self

    # [feature] api:_Solver.get_rest_angle_maps
    @blender_api
    def get_rest_angle_maps(self, object_name: str) -> list[dict]:
        """List the rest angle maps of a mesh with their settings.

        Args:
            object_name: Name of the mesh.

        Example::

            for row in solver.get_rest_angle_maps("Shirt"):
                print(row["name"], row["strength"], row["strength_keys"])
        """
        from ...mcp.handlers import angle_maps as map_tools
        return _handler_result(map_tools.list_rest_angle_maps, object_name=object_name)["maps"]

    # [feature] api:_Solver.refine_shells
    @blender_api
    def refine_shells(self, object_names=None, *, max_increase: float = 3.0) -> dict:
        """Add triangles to shells where their fetched animation shows they need them.

        The original vertices keep their numbers, and pins, UV maps, attributes,
        shape keys, seams and stitches are carried. The fetched animation no
        longer fits and is cleared.

        Args:
            object_names: Meshes of Shell groups. ``None`` takes every one
                with **Refine in Passes** on.
            max_increase: How many times the triangles of their original
                meshes these objects may have together.

        Returns:
            dict: ``triangles_before``, ``triangles``, ``unresolved`` (the part
                of the elastic energy the mesh before could not resolve) and
                ``objects``.

        Raises:
            ValueError: If an object has no fetched animation, or holds what
                cannot be carried. Nothing is changed then.

        Example::

            solver.refine_shells(["Shirt"], max_increase=2.0)
        """
        from ...mcp.handlers import refine as refine_tools
        return _handler_result(refine_tools.refine_shells, object_names=object_names,
                               max_increase=max_increase)

    # [feature] api:_Solver.restore_original_meshes
    @blender_api
    def restore_original_meshes(self, object_names=None) -> "_Solver":
        """Put back the original mesh of refined objects.

        A refined mesh is temporary until a bake makes it final. Edits made to
        it are lost.

        Args:
            object_names: Refined meshes. ``None`` takes every one.

        Raises:
            ValueError: If no object is refined, or a pin or a seam was made on
                what the original mesh does not have. Nothing is changed then.

        Example::

            solver.restore_original_meshes()
        """
        from ...mcp.handlers import refine as refine_tools
        _handler_result(refine_tools.restore_original_meshes, object_names=object_names)
        return self

    # [feature] api:_Solver.remove_seam
    @blender_api
    def remove_seam(self, object_a: str, object_b: str, index: int) -> "_Solver":
        """Remove one seam of a pair.

        Args:
            object_a: One piece of the pair.
            object_b: The other piece.
            index: The seam's number in the pair.

        Raises:
            ValueError: If there is no such pair or seam.

        Example::

            solver.remove_seam("Sleeve", "Body", 0)
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(
            seam_tools.remove_seam, object_a=object_a, object_b=object_b, index=index)
        return self

    # [feature] api:_Solver.update_seam
    @blender_api
    def update_seam(self, object_a: str, object_b: str, index: int, *,
                    name=None, reverse=None, notches=None, stride=None,
                    ease=None, ease_power=None, auto_notch=False,
                    fold_angle=None, fold_side: str = "",
                    fold_from_start: bool = False, pleated=None,
                    allowance=None, allowance_width=None, allowance_on: str = "",
                    welded=None, weld_when_closed=None) -> "_Solver":
        """Change a seam: its label, direction, notches, stride, ease, fold, pleating,
        weld or allowance.

        Omitted arguments stay.  ``notches=[]`` clears them.  ``fold_angle``
        and ``fold_side`` are those of ``sew_seam``.  ``fold_from_start=True``
        takes the angle the pieces have along the seam in the start pose.
        ``allowance``, ``allowance_width`` and ``allowance_on`` are those of
        ``sew_seam`` too, as are ``welded`` and ``weld_when_closed``;
        ``False`` stitches the edges.

        Args:
            object_a: One piece of the pair.
            object_b: The other piece.
            index: The seam's number in the pair.
            name: A new label.
            reverse: Whether B runs against A.
            notches: Pairs ``(i, j)`` of chain positions; ``[]`` clears them.
            stride: Tie every n-th vertex of A.
            ease: ``"uniform"``, ``"middle"``, ``"start"`` or ``"end"``.
            ease_power: How sharply the ease gathers (1 or more).
            auto_notch: Notch each pair of corresponding corners.

        Example::

            solver.update_seam("Sleeve", "Body", 0, notches=[(0, 0), (4, 5)])
            solver.update_seam("Collar", "Stand", 0, fold_angle=180)
            solver.update_seam("Front", "Back", 0, allowance="felled", allowance_width=0.012)
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(
            seam_tools.update_seam, object_a=object_a, object_b=object_b,
            index=index, name=name, reverse=reverse, notches=notches, stride=stride,
            ease=ease, ease_power=ease_power, auto_notch=auto_notch,
            fold_angle=fold_angle, fold_side=fold_side,
            fold_from_start=fold_from_start, pleated=pleated,
            allowance=allowance, allowance_width=allowance_width, allowance_on=allowance_on, welded=welded,
            weld_when_closed=weld_when_closed)
        return self

    # [feature] api:_Solver.set_fold_lines
    @blender_api
    def set_fold_lines(self, group_uuid: str, object_name: str, runs, *,
                       angle: float = 170.0, side: str = "front",
                       replace: bool = False) -> dict:
        """Let edges inside a cloth piece rest folded: a pleat, a crease, a lapel.

        The edges keep this angle whatever the group's Rest Angle is.  The
        lines are held on the mesh and follow its edges when it is edited.

        Args:
            group_uuid: UUID of the Shell group.
            object_name: Name of the piece.
            runs: The lines, each a list of vertex numbers in order, or text
                such as ``"0-5; 10, 22, 34"``.
            angle: From -180 to 180 degrees.  170 lays the cloth nearly on
                itself, 0 takes the lines off.
            side: ``"front"``, where the face normals point, or ``"back"``.
            replace: Take every other fold line of the piece off first.

        Returns:
            ``edges`` (how many the runs name) and ``line_count``.

        Raises:
            ValueError: If a run is no edge of the mesh, or an edge does not
                have cloth on both sides.

        Example::

            solver.set_fold_lines(group.uuid, "Skirt", [[4, 14, 24]], angle=168)
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.set_fold_lines, group_uuid=group_uuid,
            object_name=object_name, runs=runs, angle=angle, side=side,
            replace=replace)

    # [feature] api:_Solver.get_fold_lines
    @blender_api
    def get_fold_lines(self, group_uuid: str, object_name: str) -> list[dict]:
        """List the fold lines of a piece: ``vertices`` and ``angle`` of each.

        Args:
            group_uuid: UUID of the group.
            object_name: Name of the assigned mesh object.

        Example::

            for line in solver.get_fold_lines(group.uuid, "Skirt"):
                print(line["angle"], line["vertices"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.list_fold_lines, group_uuid=group_uuid,
            object_name=object_name)["lines"]

    # [feature] api:_Solver.suggest_seams
    @blender_api
    def suggest_seams(self, objects=(), *, min_score: float = 0.6,
                      max_ease_percent: float = 10.0, accept="") -> list[dict]:
        """Find seams: matching boundary runs between cloth pieces, best first.

        Args:
            objects: Names of the Shell pieces; empty takes every one.
            min_score: Lowest score, 0 to 1.
            max_ease_percent: Longest difference between the two runs.
            accept: Suggestion numbers to sew, or ``"all"`` but the openings.

        Returns:
            One dict per suggestion: ``object_a``, ``vertices_a``,
            ``object_b``, ``vertices_b``, ``score``, ``ease_percent`` and
            ``through_body``. The last is true for an opening, such as a
            waist or a hem, whose ties run through a body.

        Example::

            for s in solver.suggest_seams(["Front", "Back"]):
                solver.sew_seam(s["object_a"], s["vertices_a"],
                                s["object_b"], s["vertices_b"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.suggest_seams, objects=list(objects), min_score=min_score,
            max_ease_percent=max_ease_percent, accept=accept)["suggestions"]

    # [feature] api:_Solver.bring_pieces_together
    @blender_api
    def bring_pieces_together(self, object_a: str, object_b: str,
                              index: int = -1) -> dict:
        """Move piece A so a seam starts at the solver's safe gap from B.

        Where a Static object lies in the way, A and all that is sewn to it go
        round it, as ``arrange_on`` does.

        Args:
            object_a: One piece of the pair.
            object_b: The other piece.
            index: The seam's number in the pair.

        Returns:
            ``moved`` (object name), ``translation``, ``keep_gap``, and
            ``arranged``, the names of the pieces that went round a figure.
            ``translation`` is ``None`` then.

        Example::

            solver.bring_pieces_together("Sleeve", "Body", 0)
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.bring_pieces_together, object_a=object_a,
            object_b=object_b, index=index)

    # [feature] api:_Solver.arrange_on
    @blender_api
    def arrange_on(self, pieces=(), *, collider=(), clearance: float = 0.0035,
                   layers=()) -> dict:
        """Bring sewn, flat cut pieces round the figure to a clean start.

        The pieces are moved and bent from rough places near the body.  At the
        end nothing crosses, the seams are nearly shut, and the cloth has its
        cut size.  ``check_start_pose`` is run on the result.  The same scene gives
        the same result.

        Args:
            pieces: Names of the Shell pieces to move; empty moves every one.
                The other pieces stay and are kept clear of.
            collider: Names of the Static objects to go round; empty takes
                every one.  With none, the pieces are arranged where they lie.
            clearance: How far the cloth starts off the figure.
            layers: Names of pieces that lie on each other, the inner one
                first, such as ``["Front", "Pocket"]``.  The others keep the
                order they start in.

        Returns:
            ``moved`` (the largest distance per piece), ``rounds``, and
            ``stretched``, the triangles still over their Strain Limit.
            ``too_small`` counts those over 10 % longer than cut where no Strain
            Limit or no flat pattern holds the piece.
            ``longest_percent`` is the most any piece is stretched, and
            ``worst`` names the piece to look at first.
            ``too_small_percent`` is the stretch there, over a small patch, and
            ``worst_height`` the height of the place.  ``small_spot`` is true when
            only a few triangles are too long.  ``crumpled`` counts, by
            piece, the triangles too far out of shape for Transfer, and
            ``crumpled_height`` is the height of the worst of each.
            ``starts_long`` gives, by piece, how many percent longer than cut a
            small patch of it starts where Ease In will draw it in.
            ``patterns`` names the flat pieces whose shape was kept as their flat
            pattern, in a new UV map ``Cut``.

        Raises:
            ValueError: If no clean start is found.  It names what still
                crosses, and every piece is where it was.

        Example::

            solver.arrange_on(["Front", "Back"], collider="Figure")
            solver.arrange_on(layers=["Front", "Pocket"])
        """
        from ...mcp.handlers import seam as seam_tools

        def names(given):
            return given if isinstance(given, str) else list(given)
        return _handler_result(
            seam_tools.arrange_on, objects=names(pieces), collider=names(collider),
            clearance=clearance, layers=names(layers))

    # [feature] api:_Solver.add_finished_view
    @blender_api
    def add_finished_view(self, objects=(), *, smoothness=None, thickness=None, firm=None, seam_lines=None,
                          lining=None, facing=None, edge=None, plies=None, handmade=None,
                          stitch_dents=None, wear=None, fuzz=None, view_name=None) -> dict:
        """Show the sewn pieces as one finished garment that follows them.

        The seams are joined, the cloth is smooth and has a thickness.  The
        pieces are left out of the render.  Call it again after sewing more,
        after changing a mesh, or for another look.

        Each garment can have a view of its own, with its own look: naming
        pieces that no view shows adds one.  A piece is in one view.

        Args:
            objects: Names of cloth pieces; the view shows them, sewn or not,
                and all that is sewn to them.  A view that shows one of them
                is made again with all its pieces.  Empty makes every view
                again.  Without a view it takes every sewn piece and
                the cloth in the groups with them, such as a belt.
            smoothness: How often each face is divided, 0 to 3.  ``None``
                keeps the present setting.
            thickness: How thick the cloth is shown; 0 for a single surface.
                ``None`` keeps the present setting.
            firm: Names of pieces whose seams close on their own edge instead
                of halfway, such as a waistband; ``[]`` for none.  ``None``
                keeps the present ones.  A run gathered into a shorter one
                gives way without this.
            seam_lines: Press the closed seams into a shallow groove.
                ``None`` keeps the present setting.
            handmade: How much the stitches and round buttons look sewn by
                hand, 0 to 1.  0.25 suits most garments; 1 looks clumsy.
                ``None`` keeps the present setting.
            stitch_dents: How deep rows of stitches draw the cloth in, 0 to 1.
                It shows on materials that have the node group "Stitch Dents"
                before their Normal.  ``None`` keeps the present setting.
            wear: How worn the cloth looks, 0 to 1, for materials that read
                the point attribute "ppf_wear": 1 on a ridge, -1 in a valley.
                It is measured on the fetched frames, and again after each
                fetch.  ``None`` keeps the present setting.
            fuzz: How much loose fiber stands off the cloth, 0 to 1.  It shows
                in the render only.  Keep it 0 in films, for the number of
                fibers follows the camera.  Call this again after moving the camera
                nearer.  ``None`` keeps the present setting.
            lining: Name of the material the inside of the cloth shows; ``""``
                for the same cloth on both sides.  ``None`` keeps the present
                setting.  It needs a thickness.
            facing: Name of a vertex group of the pieces where the inside keeps
                the outer cloth, such as a hem.  ``""`` for none.
                ``None`` keeps the present setting.
            edge: Name of the material of the cut edges, as painted leather
                has.  It laps a little onto both faces; turned edges keep the
                cloth.  ``""`` shows the cloth there.  ``None`` keeps the
                present setting.  It needs a thickness.
            plies: Of how many layers of cloth pieces are made, as
                ``{"Strap": 2}``.  They are shown that many times as thick.
                A piece not named has 1.  ``None`` keeps the present ones.
            view_name: A name for the view.  ``None`` keeps the present one.

        Returns:
            ``not_shown`` lists the cloth that is left out, each with its
            ``name`` and ``why``.  The others are ``object`` (its name),
            ``pieces``, ``seams_joined`` and
            ``layers_kept`` (seams on the face of a piece).  The settings
            come back too: ``smoothness``, ``thickness``, ``firm``,
            ``seam_lines``, ``handmade``, ``stitch_dents``, ``wear``, ``fuzz``,
            ``lining``, ``facing``, ``edge`` and ``plies``
            (those that are not 1).  ``wear_missing`` says why the wear
            shows no creases, as before the first fetch.  When several views are made again,
            ``views`` holds the answer of each instead.

        Raises:
            ValueError: If there is no seam and no named piece, or a named
                object is no cloth, or two views show the named pieces.
                Also when a piece no longer fits its seams, when a material or
                vertex group is not there, and during a job.

        Example::

            solver.add_finished_view(thickness=0.0015)
            solver.add_finished_view(edge="Edge paint", plies={"Strap": 2})
            solver.add_finished_view(["Waistcoat front"], lining="Satin")
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(
            seam_tools.add_finished_view, objects=objects if isinstance(objects, str) else list(objects),
            smoothness=smoothness, thickness=thickness,
            firm=firm if firm is None or isinstance(firm, str) else list(firm), seam_lines=seam_lines,
            lining=lining, facing=facing, edge=edge, plies=plies, handmade=handmade,
            stitch_dents=stitch_dents, wear=wear, fuzz=fuzz, view_name=view_name)

    # [feature] api:_Solver.remove_finished_view
    @blender_api
    def remove_finished_view(self, view="") -> "_Solver":
        """Remove a finished view and show its pieces as they were.

        Args:
            view: Name of the view, or of a piece it shows.  Empty removes
                every finished view.

        Raises:
            ValueError: If there is no such view, or during a job.

        Example::

            solver.remove_finished_view()
            solver.remove_finished_view("Waistcoat front")
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(seam_tools.remove_finished_view, view=view)
        return self

    # [feature] api:_Solver.fasten
    @blender_api
    def fasten(self, object_name: str, piece: str, at=None, *, lift=None, turn=None, inside=None, bend=None,
               simulate=None, grams=None, material=None, tacks=None, points=None, also=None,
               stiffness=None, gap=None, keep_place=False, thread=None, thread_as_placed=False) -> dict:
        """Fasten a trimming, such as a button, to a place on a piece of cloth.

        It sits there on every frame and turns with the cloth around it.  It
        is drawn on the cloth, or on the finished view when there is one, and
        is never simulated.  The place holds when the piece gets a new mesh.
        The object's origin lies on the cloth and its Z axis points away from
        it.  Call it again to move or change it.

        One with ``bend`` goes on over a seam onto the piece sewn there.
        After a seam changes, call it again.

        With a simulated trimming as ``piece``, the object follows it rigidly
        from where it is.  Give nothing else then.

        With ``simulate`` it is a rigid body instead, sewn to the piece at a
        few points.  It touches every layer and pulls with its weight.  It
        needs a closed mesh.  A PDRD group is made for it.

        Args:
            object_name: Name of the trimming: a mesh, curve, surface or text.
            piece: Name of the mesh it sits on.  It needs a UV map that lays
                it flat.
            at: A vertex of the piece, or a place ``(u, v)`` on its UV map.
                Left out for an object already on this piece, it keeps its
                place.  A new one with ``bend`` may leave it out too.  It is then
                drawn on the pattern itself: its x and y are u and v.
            lift: Height above the cloth.
            turn: Turn about the way the cloth faces, in degrees.  At 0 the
                object's X axis runs along u.
            inside: Sit on the side towards the body.
            bend: Lay every point on the cloth, as for a print or a row of
                stitches.  Off, the object stays rigid.
            simulate: Take part in the simulation.  ``None`` keeps it as it is.
            grams: Weight when simulated.
            material: ``"plastic"``, ``"horn"``, ``"corozo"`` or ``"brass"``,
                for the weight by volume.
            tacks: Number of sewing points when simulated, 4 at first.
            points: Vertices of the trimming sewn to ``piece``.
            also: Further cloth it holds, as ``[{"piece": "Belt",
                "vertices": [3, 4]}]``.  Each call gives them again.
            stiffness: Pull of each sewing point, 1 at first.
            gap: Contact gap of the trimming in meters, 0.001 to 0.01, 0.001
                at first.
            thread: Length of each of its stitches in meters.  0 draws it as
                tight as a seam; a new one left out is as long as the point
                starts from the cloth.  Given alone, it changes the stitches
                and leaves the trimming where it is.
            thread_as_placed: Make each stitch as long as its point starts
                from the cloth again.  Do not give ``thread`` with it.
            keep_place: Simulate it where the object is, such as a frame round
                a belt.  Give no ``at`` then.

        ``None`` keeps the present value of ``lift``, ``turn``, ``inside`` and
        ``bend``; at first each is 0 or off.  ``at`` is not kept.

        Returns:
            ``object``, ``piece``, ``at``, ``uv_map``, ``lift``, ``turn`` and
            ``bend``.  ``across`` lists the pieces it goes on to.
            ``off_cloth`` counts the points of a mesh that are on no piece.
            Those are not drawn.

        Raises:
            ValueError: If the object is in a group, or the place is not on
                the pattern.  Also when a name is not there, and during a job.

        Example::

            solver.fasten("Button", "Front", at=120, lift=0.0005)
        """
        from ...mcp.handlers import seam as seam_tools
        vertex = at if _is_vertex(at) else None
        return _handler_result(
            seam_tools.fasten, object_name=object_name, piece=piece,
            vertex=None if vertex is None else int(vertex), at=None if at is None or vertex is not None else [float(x) for x in at],
            lift=lift, turn=turn, inside=inside, bend=bend,
            simulate=simulate, grams=grams, material=material, tacks=tacks,
            points=None if points is None else [int(v) for v in points], also=also, stiffness=stiffness, gap=gap,
            keep_place=keep_place, thread=thread, thread_as_placed=thread_as_placed)

    # [feature] api:_Solver.topstitch
    @blender_api
    def topstitch(self, piece: str, along=None, *, path=None, stitch_line=None, offset=None, length: float = 0.003, gap: float = 0.0002,
                  thread: float = 0.0004, name: str = "", material=None, inside=None, lift=None, remove=False) -> dict:
        """Draw a row of topstitching beside a seam or an edge, along a path or
        on a stitch line.

        The row is thread one can see, on the cloth or on the finished view.
        It is never simulated and holds nothing.  It is drawn on the flat
        pattern, so it stays an even distance from the seam.  Along a cut
        edge it runs inside the cloth, elsewhere to the left.

        Args:
            piece: Name of the piece.  It needs a UV map that lays it flat, or
                is made flat itself.
            along: The name of a seam of the piece, or a run of its vertices
                in order, or a list of runs.  Give this, ``path`` or
                ``stitch_line``.
            path: Points ``(u, v)`` of the flat pattern in order.  The row
                goes straight from one to the next, across the mesh.  A path
                that ends where it starts is closed.
            stitch_line: The name of a stitch line of the piece, or ``"*"``
                for all of them.  The row lies on the line that is simulated.
                :meth:`add_finished_view` draws it again when the line was
                drawn again.
            offset: Distance of the row from there.  Negative is the other
                side.  Left out, 0.002 beside a seam or run, else 0.
            length: Length of one stitch.  It is fitted a little, so that
                whole stitches fill the row.
            gap: Space between two stitches.  Left out, the row
                looks sewn by a machine.  0.001 or more looks sewn by
                hand.
            thread: Diameter of the thread.
            name: Name of the row's object.  The name of a row that is there
                makes that one again.
            material: Name of the thread's material.
            inside: Be on the side towards the body.
            lift: Height above the cloth, as for a row through a layer that is
                fastened on top.  Left out, 0, or as it was when made again.
            remove: Take off the threads shown on ``stitch_line``.  Give only
                the piece and ``stitch_line`` with it.

        Lengths are in meters.

        Returns:
            ``object``, ``piece``, the number of ``stitches`` and how many
            were ``off_cloth``, as they would not lie wholly on the piece.

        Raises:
            ValueError: If the piece has no such seam or run, no flat pattern,
                or no stitch fits.  Also during a job.

        Example::

            for offset in (0.002, 0.008):       # a double row
                solver.topstitch("Yoke", "Yoke seam", offset=offset, material="Orange thread")
            a, b, c, d = (0.0, 0.0), (0.03, 0.0), (0.03, 0.04), (0.0, 0.04)
            solver.topstitch("Strap", path=[a, b, c, d, a, c, d, b])     # a box with a cross
            solver.topstitch("Bib", stitch_line="Line 1")
        """
        from ...mcp.handlers import seam as seam_tools
        seam = along if isinstance(along, str) else None
        runs = None
        if seam is None and along is not None:
            runs = _vertex_runs(along)
        if path is not None:
            path = [[float(v) for v in point] for point in path]
        return _handler_result(seam_tools.topstitch, piece=piece, seam=seam, runs=runs, path=path, stitch_line=stitch_line,
                               offset=offset, length=length, gap=gap, thread=thread, name=name, material=material, inside=inside, lift=lift,
                               remove=remove)

    # [feature] api:_Solver.bar_tack
    @blender_api
    def bar_tack(self, piece: str, a, b, *, width: float = 0.002, thread: float = 0.0004, name: str = "",
                 material=None, inside=None, lift=None) -> dict:
        """Draw a bar tack: a short dense zigzag, as at the corners of a pocket.

        It is thread one can see, laid on the cloth as :meth:`topstitch` lays
        it.  It is never simulated and holds nothing.

        Args:
            piece: Name of the piece.  It needs a UV map that lays it flat, or
                is made flat itself.
            a: One end, a point ``(u, v)`` of the flat pattern.
            b: The other end.  A bar tack is usually about 10 mm long.
            width: Width of the zigzag, at least two threads.
            thread: Diameter of the thread.
            name: Name of its object.  The name of one that is there makes
                that one again.
            material: Name of the thread's material.
            inside: Be on the side towards the body.
            lift: Height above the cloth, as for a row through a layer that is
                fastened on top.  Left out, 0, or as it was when made again.

        Lengths are in meters.

        Returns:
            As :meth:`topstitch`.

        Raises:
            ValueError: If the ends are one point, the piece has no flat
                pattern, or no stitch lies on it.  Also during a job.

        Example::

            solver.bar_tack("Pocket", (0.0, 0.14), (0.01, 0.14), material="Orange thread")
        """
        from ...mcp.handlers import seam as seam_tools
        a, b = ([float(v) for v in point] for point in (a, b))
        return _handler_result(seam_tools.bar_tack, piece=piece, a=a, b=b, width=width, thread=thread, name=name,
                               material=material, inside=inside, lift=lift)

    # [feature] api:_Solver.buttonhole
    @blender_api
    def buttonhole(self, piece: str, a, b, *, eye: bool = True, width: float = 0.0016, thread: float = 0.0004,
                   name: str = "", material=None, inside=None, lift=None) -> dict:
        """Draw a worked buttonhole: threads side by side round a dark slit.

        It is laid on the cloth as :meth:`topstitch` lays a row.  The cloth is
        not cut, and the buttonhole is never simulated and holds nothing.

        Args:
            piece: Name of the piece.  It needs a UV map that lays it flat, or
                is made flat itself.
            a: Where the button sits, a point ``(u, v)`` of the flat pattern:
                the middle of the eye.
            b: The other end of the slit.  The slit is usually 2 to 3 mm
                longer than the button is wide.
            eye: Begin with a round eye, as on a coat or jacket.  Without, a
                bar closes both ends, as on a shirt.
            width: How far the threads reach on each side of the slit, at
                least two threads.  About 0.001 for a shirt.  The slit and the
                eye grow with it.
            thread: Diameter of the thread.  About 0.00025 for a shirt.
            name: Name of its object.  The name of one that is there makes
                that one again.
            material: Name of the thread's material.  A touch lighter than the
                cloth looks right.
            inside: Be on the side towards the body.
            lift: Height above the cloth, as for one through a layer that is
                fastened on top.  Left out, 0, or as it was when made again.

        Lengths are in meters.

        Returns:
            ``object`` (its name), ``piece`` and ``length``.

        Raises:
            ValueError: If it is too short for its width, or does not fit on
                the piece.  Also without a flat pattern, and during a job.

        Example::

            solver.buttonhole("Front L", (0.02, 0.30), (0.048, 0.30), material="Coat thread")
            solver.buttonhole("Placket", (0.0, 0.1), (0.0, 0.115), eye=False, width=0.001, thread=0.00025)
        """
        from ...mcp.handlers import seam as seam_tools
        a, b = ([float(v) for v in point] for point in (a, b))
        return _handler_result(seam_tools.buttonhole, piece=piece, a=a, b=b, eye=eye, width=width, thread=thread, name=name,
                               material=material, inside=inside, lift=lift)

    # [feature] api:_Solver.turn_edge
    @blender_api
    def turn_edge(self, object_name: str, along=None, *, width: float = 0.025, layers: float = 2.0,
                  turned_over: bool = False, stiffen: bool = False) -> "_Solver":
        """Turn cut edges of a piece back, as a hem or the edge of a collar.

        The finished view shows the cloth there thicker, with a round edge.
        The pattern runs round it, and a faint step shows where the turned
        part ends.  The simulation is changed only with ``stiffen``.

        Args:
            object_name: Name of the piece.
            along: A run of vertices along the cut edge in order, or a list
                of runs.  Left out, every cut edge that no seam joins.
            width: Width of the part turned back, in meters.  0 makes the
                edges plain again.
            layers: How many times as thick as the cloth it is.
            turned_over: The piece is turned over here and shows its inside,
                as a collar does.  The step is then faint on that side.
                Where a run turned over meets one that is not, as at the
                break of a lapel, the edge changes sides evenly over 30 mm.
            stiffen: The solve makes the cloth as stiff there as its layers
                together are.  It is their stiffness, not a flap.

        Raises:
            ValueError: If an edge is no cut edge, or during a job.

        Example::

            solver.turn_edge("Skirt front", solver.get_edge_run("Skirt front", "0-40")[0]["vertices"])
            solver.turn_edge("Collar", width=0.005, layers=1.6, turned_over=True)
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(seam_tools.turn_edge, object_name=object_name, runs=None if along is None else _vertex_runs(along),
                        width=width, layers=layers, turned_over=turned_over, stiffen=stiffen)
        return self

    # [feature] api:_Solver.get_turned_edges
    @blender_api
    def get_turned_edges(self, object_name: str) -> list:
        """The turned edges of a piece.

        Args:
            object_name: Name of the piece.

        Returns:
            A dict for each run, with ``vertices``, ``width``, ``layers`` and
            ``turned_over``.

        Raises:
            ValueError: If there is no such mesh.

        Example::

            print(solver.get_turned_edges("Collar"))
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(seam_tools.list_turned_edges, object_name=object_name)["turned"]

    # [feature] api:_Solver.tack
    @blender_api
    def tack(self, object_a: str, at_a, object_b: str, at_b=None, *, radius: float | None = None,
             distance: float | None = None, strength: float | None = None, name: str = "") -> dict:
        """Hold two pieces of cloth together at one spot, as a button does.

        The hold is spread over a disc, so it leaves no dent.  The pieces stay
        a set distance apart, as on the shank of a button.  The places hold
        when a piece gets a new mesh.  A tack holds pieces that already meet;
        if it has to pull them, change the cut.

        Args:
            object_a: Name of the first piece, in a Shell group.
            at_a: A vertex of it, or a place ``(u, v)`` on its flat pattern.
            object_b: Name of the second piece.
            at_b: The spot on the second piece.  Left out, it is the one
                straight under the first.
            radius: Radius of the disc, in meters.  The part beyond the edge
                of a piece is left out.
            distance: How far apart the pieces are held, in meters.
            strength: How hard it holds, over the whole disc.
            name: Its name.  The name of a tack that is there changes that one.
                It keeps the ``radius``, ``distance`` and ``strength`` left
                out; a new one takes 0.010, 0.004 and 4.

        Returns:
            ``name``, ``object_a``, ``object_b``, ``at_a``, ``at_b``,
            ``radius``, ``distance`` and ``strength``.  ``gap`` is how far
            apart the two places start.

        Raises:
            ValueError: If a piece is not cloth or has no flat pattern, a
                place is not on it, or during a job.

        Example::

            solver.tack("Front L", (0.0, -0.17), "Front R")
        """
        from ...mcp.handlers import seam as seam_tools
        spots = {}
        for side, at in (("a", at_a), ("b", at_b)):
            vertex = _is_vertex(at)
            spots[f"vertex_{side}"] = int(at) if vertex else None
            spots[f"at_{side}"] = None if vertex or at is None else [float(x) for x in at]
        return _handler_result(seam_tools.tack, object_a=object_a, object_b=object_b, radius=radius,
                               distance=distance, strength=strength, name=name, **spots)

    # [feature] api:_Solver.start_from_frame
    @blender_api
    def start_from_frame(self, objects, frame: int | None = None) -> list:
        """Start the next solve of some cloth from a solved frame.

        A figure is dressed in the order of life: solve the shirt, start it
        from its last frame, put the waistcoat over it, solve again.  The cloth
        keeps the cut of its Flat Pattern, its groups, seams and pins, and
        starts at rest.  It keeps the folds pressed so far.  All that is
        sewn or tacked to it goes along, simulated trimmings too.  The
        solver's own points are read, so the solver has to be connected.

        The shape arrives a moment after the call returns, and the fetched
        frames are cleared then.  :meth:`list_started_pieces` tells when.

        Args:
            objects: A name, or names, of pieces in Shell groups.
            frame: Blender frame to start from.  Left out, the current one.

        Returns:
            The names of the pieces that move.

        Raises:
            ValueError: If the frame is not solved, or a piece has no Flat
                Pattern, has plasticity on, or is moved by a pin.  Also if
                its rest angle comes from the shape it starts in.  One of
                its own shape keys as the bend reference is taken, with its
                value at 0.

        Example::

            solver.start_from_frame("Shirt front", frame=39)
        """
        from ...mcp.handlers import seam as seam_tools
        names = [objects] if isinstance(objects, str) else list(objects)
        return _handler_result(seam_tools.start_from_frame, object_names=names, frame=frame)["objects"]

    # [feature] api:_Solver.list_started_pieces
    @blender_api
    def list_started_pieces(self) -> dict:
        """The solved frame each piece of cloth starts from, by name.

        A piece at its first start is left out.
        """
        import bpy  # pyright: ignore

        from ...mesh_ops import seam_ops
        from ...ui.dynamics.start_frame_ops import start_frame_of
        found = {obj.name: start_frame_of(obj) for obj in seam_ops._shell_pieces(bpy.context.scene)}
        return {name: frame for name, frame in found.items() if frame is not None}

    # [feature] api:_Solver.back_to_first_start
    @blender_api
    def back_to_first_start(self, objects) -> list:
        """Put cloth back to where it started before :meth:`start_from_frame`.

        All that is sewn or tacked to it goes along, and the fetched frames
        are cleared.

        Args:
            objects: A name, or names, of pieces in Shell groups.

        Returns:
            The names of the pieces moved back.

        Raises:
            ValueError: If none of them starts from a solved frame.
        """
        from ...mcp.handlers import seam as seam_tools
        names = [objects] if isinstance(objects, str) else list(objects)
        return _handler_result(seam_tools.back_to_first_start, object_names=names)["objects"]

    # [feature] api:_Solver.hold_edge
    @blender_api
    def hold_edge(self, object_name: str, vertices, body: str = "") -> dict:
        """Hold an edge of the cloth on the body, as a waistband holds a skirt.

        The edge moves with the body and does not slide.  The hold is a pin
        that follows the surface of the body.  A body that deforms needs its
        own Capture Deformation.  A vertex that is pinned already keeps its pin.

        Args:
            object_name: Name of the piece, in a Shell group.
            vertices: Vertices of the edge, in any order.
            body: Name of the figure, in a Static group.  Left out, it is the
                nearest one.

        Returns:
            ``object``, ``body`` and ``count``, the number of vertices held.

        Raises:
            ValueError: If the piece is not cloth, there is no such body, the
                edge is pinned already, or during a job.

        Example::

            for edge in solver.check_start_pose()["slides"]:
                for run in edge["runs"]:
                    solver.hold_edge(run["object"], run["vertices"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(seam_tools.hold_edge, object_name=object_name,
                               vertices=[int(v) for v in vertices], body_name=body)

    # [feature] api:_Solver.release_edge
    @blender_api
    def release_edge(self, object_name: str, vertices=None) -> "_Solver":
        """Let go of an edge held on the body, or of all that is held of a piece.

        Args:
            object_name: Name of the piece.
            vertices: Vertices to let go. Left out, all of the piece.

        Returns:
            The solver, for chaining.

        Raises:
            ValueError: If nothing is held there, or during a job.

        Example::

            solver.release_edge("Waistband")
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(seam_tools.release_edge, object_name=object_name,
                        vertices=None if vertices is None else [int(v) for v in vertices])
        return self

    # [feature] api:_Solver.get_held_edges
    @blender_api
    def get_held_edges(self) -> list[dict]:
        """What is held on a body: ``object``, ``body`` and ``vertices`` of each hold.

        Example::

            for edge in solver.get_held_edges():
                print(edge["object"], edge["body"], len(edge["vertices"]))
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(seam_tools.list_held_edges)["held"]

    # [feature] api:_Solver.remove_tack
    @blender_api
    def remove_tack(self, name: str) -> "_Solver":
        """Remove a tack, so the two pieces are free there again.

        Args:
            name: Name of the tack.

        Raises:
            ValueError: If there is no such tack, or during a job.

        Example::

            solver.remove_tack("Tack 1")
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(seam_tools.remove_tack, name=name)
        return self

    # [feature] api:_Solver.get_tacks
    @blender_api
    def get_tacks(self) -> list[dict]:
        """Every tack, with its pieces, places and settings.

        Example::

            for tack in solver.get_tacks():
                print(tack["name"], tack["distance"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(seam_tools.list_tacks)["tacks"]

    # [feature] api:_Solver.unfasten
    @blender_api
    def unfasten(self, object_name: str) -> "_Solver":
        """Take a fastened object off the cloth, back to where it was made.

        Args:
            object_name: Name of the fastened object.

        Returns:
            The solver, for chaining.

        Raises:
            ValueError: If it is not fastened, or during a job.

        Example::

            solver.unfasten("Button")
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(seam_tools.unfasten, object_name=object_name)
        return self

    # [feature] api:_Solver.get_fastened
    @blender_api
    def get_fastened(self) -> list:
        """The objects fastened to cloth, each as :meth:`fasten` returns it.

        Example::

            for one in solver.get_fastened():
                print(one["object"], one["piece"])
        """
        from ...mcp.handlers import seam as seam_tools
        return _handler_result(seam_tools.list_fastened)["fastened"]

    # [feature] api:_Solver.rebuild_seams
    @blender_api
    def rebuild_seams(self, object_a: str, object_b: str) -> "_Solver":
        """Rebuild a pair's stitch from its seams after the meshes changed.

        Args:
            object_a: One piece of the pair.
            object_b: The other piece.

        Example::

            solver.rebuild_seams("Sleeve", "Body")
        """
        from ...mcp.handlers import seam as seam_tools
        _handler_result(
            seam_tools.rebuild_seams, object_a=object_a, object_b=object_b)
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
    def recapture_all_deformations(self, wait: bool = False) -> "_Solver":
        """Re-capture every deforming STATIC collider and every animated pin.

        Statics are captured first, then pins.

        Args:
            wait: Return only when all captures are written.  Blender does not
                respond meanwhile.  This also works in ``--background``.

        Note:
            Without ``wait`` this returns once the first capture starts; the
            rest run on Blender's event loop.  Schedule dependent work and gate
            it on :meth:`is_capture_running`.  ``--background`` Blender has no
            event loop, so there this captures before returning, as with
            ``wait``.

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

        The same in a script that may block::

            solver.recapture_all_deformations(wait=True)
            solver.transfer_data()
        """
        import bpy  # pyright: ignore

        # --background runs no event loop, so a capture left to it would stay
        # running and refuse every later call.
        if wait or bpy.app.background:
            from ...ui.dynamics.capture_now import recapture_all_now

            require_editable_scene()
            recapture_all_now(bpy.context)
            return self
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
