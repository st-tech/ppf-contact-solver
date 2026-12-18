# License: GPL-3.0-or-later
"""Scene-level parameter proxies: ``_SceneProxy`` (scalar attrs) and
``_DynParamBuilder`` (keyframed dynamic parameters).

See :mod:`blender_addon.ops.api` for the package overview.
"""

import bpy  # pyright: ignore

from ...models.collection_utils import (
    safe_update_index,
    validate_no_duplicate_frame,
)
from ...models.defaults import SCENE_PARAM_ALIASES
from ...models.groups import get_addon_data
from .._api_markers import blender_api


# ---------------------------------------------------------------------------
# Dynamic parameter builder
# ---------------------------------------------------------------------------

_DYN_PARAM_KEY_MAP = {
    "gravity": "GRAVITY",
    "wind": "WIND",
    "air_density": "AIR_DENSITY",
    "air_friction": "AIR_FRICTION",
    "vertex_air_damp": "VERTEX_AIR_DAMP",
}


# [feature] api:_DynParamBuilder
@blender_api
class _DynParamBuilder:
    """Fluent builder for dynamic scene parameter keyframes.

    Like the frontend's ``session.param.dyn()``, but in **frames**.
    Obtained from :meth:`SceneParam.dyn`.

    Keys: ``"gravity"``, ``"wind"``, ``"air_density"``, ``"air_friction"``, ``"vertex_air_damp"``.

    Frames must strictly increase within a chain.
    Call :meth:`time` before each keyframe, or ``ValueError`` is raised.
    Mutating methods return ``self``.

    Example::

        solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))
        solver.param.dyn("wind").time(30).hold().time(31).change((0, 1, 0), strength=5.0)
    """

    def __init__(self, key: str):
        param_type = _DYN_PARAM_KEY_MAP.get(key)
        if param_type is None:
            raise ValueError(
                f"Unknown dynamic parameter '{key}'. "
                f"Valid keys: {', '.join(_DYN_PARAM_KEY_MAP)}"
            )
        self._param_type = param_type
        self._frame = 1
        self._cleared = False
        # Find or create the DynParamItem. None is created for a setting the
        # solve would not read the list for; adding a keyframe says why, and
        # clear() still removes an entry that stands.
        if self._find_item() is None and self._unused_reason() is None:
            state = get_addon_data(bpy.context.scene).state
            item = state.dyn_params.add()
            item.param_type = param_type
            kf = item.keyframes.add()
            kf.frame = 1
            state.dyn_params_index = len(state.dyn_params) - 1

    def _unused_reason(self) -> str | None:
        """Why the solve would not read this entry: the setting is keyframed
        on the timeline, or gravity is taken from the scene."""
        from ...core.encoder.scene_anim import unused_list_entry_reason

        scene = bpy.context.scene
        return unused_list_entry_reason(
            scene, get_addon_data(scene).state, self._param_type)

    def _find_item(self):
        """This parameter's DynParamItem, looked up on every use.

        Not held: removing an entry above it moves it up a row, and an item
        held across that names whichever parameter took its row.
        """
        state = get_addon_data(bpy.context.scene).state
        for item in state.dyn_params:
            if item.param_type == self._param_type:
                return item
        return None

    # [feature] api:_DynParamBuilder.time
    @blender_api
    def time(self, frame: int) -> "_DynParamBuilder":
        """Advance the frame cursor.

        Args:
            frame: Target frame (must be strictly greater than the current
                cursor position).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *frame* is not strictly increasing.

        Example::

            solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))
        """
        from ...mcp.decorators import api_integer

        frame = api_integer("frame", frame)
        if frame <= self._frame:
            raise ValueError(f"Frame must be increasing: {frame} <= {self._frame}")
        self._frame = frame
        return self

    # [feature] api:_DynParamBuilder.hold
    @blender_api
    def hold(self) -> "_DynParamBuilder":
        """Hold the previous value at the current cursor frame (step function).

        Returns:
            ``self`` for chaining.

        Example::

            solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))
        """
        self._add_keyframe(use_hold=True)
        return self

    # [feature] api:_DynParamBuilder.change
    @blender_api
    def change(self, value, strength=None) -> "_DynParamBuilder":
        """Set a new value at the current cursor frame.

        Args:
            value: An ``(x, y, z)`` tuple for ``"gravity"`` or ``"wind"``
                (direction), else a ``float``.
            strength: Wind strength (``"wind"`` only); defaults to the scene's
                current one.

        Raises:
            ValueError: If *strength* is given for another key.

        Returns:
            ``self`` for chaining.

        Example::

            solver.param.dyn("wind").time(30).hold().time(31).change((0, 1, 0), strength=5.0)
        """
        self._add_keyframe(use_hold=False, value=value, strength=strength)
        return self

    # [feature] api:_DynParamBuilder.clear
    @blender_api
    def clear(self) -> "_DynParamBuilder":
        """Remove this dynamic parameter entirely.

        Returns:
            ``self``; the builder is unusable afterwards.

        Example::

            solver.param.dyn("wind").clear()
        """
        state = get_addon_data(bpy.context.scene).state
        removed = False
        for i, item in enumerate(state.dyn_params):
            if item.param_type == self._param_type:
                state.dyn_params.remove(i)
                state.dyn_params_index = safe_update_index(
                    state.dyn_params_index, len(state.dyn_params)
                )
                removed = True
                break
        self._cleared = True
        if removed:
            from ...models.groups import invalidate_overlays
            invalidate_overlays()
        return self

    def _add_keyframe(self, use_hold=False, value=None, strength=None):
        reason = self._unused_reason()
        if reason is not None:
            raise ValueError(reason)
        item = None if self._cleared else self._find_item()
        if item is None:
            raise ValueError("Dynamic parameter has been cleared")
        validate_no_duplicate_frame(item.keyframes, self._frame)
        if strength is not None and self._param_type != "WIND":
            raise ValueError(f"A {self._param_type} keyframe takes no strength")
        # The MCP tool's own body, add_dynamic_param_keyframe, so a value it
        # refuses (a gravity of two numbers, a missing value, a strength on
        # a scalar key) is refused here BEFORE a keyframe exists, and a hold
        # stores the scene's value as Add Keyframe does.
        from ...mcp.handlers import dyn_params
        from .solver import _handler_result

        fields = {}
        if not use_hold:
            if self._param_type == "GRAVITY":
                fields["gravity"] = None if value is None else list(value)
            elif self._param_type == "WIND":
                fields["wind_direction"] = None if value is None else list(value)
                fields["wind_strength"] = strength
            else:
                fields["value"] = value
        _handler_result(
            dyn_params.add_dynamic_param_keyframe,
            param_type=self._param_type, frame=self._frame,
            use_hold=bool(use_hold), **fields,
        )

# ---------------------------------------------------------------------------
# Scene proxy
# ---------------------------------------------------------------------------

# Scene keys published scripts name that are not settings of this add-on,
# each with the reason. A force field is evaluated exactly at every vertex,
# so nothing sizes, spaces, samples or bounds it; a script naming one of
# these is told so rather than stopped by a bare "not found".
RETIRED_SCENE_PARAMS = {
    key: ("force fields are evaluated exactly at every vertex, with no sampled box, "
          "spacing, time samples or size limit, and an animated or parented field is "
          "sampled at every solve frame; delete the line")
    for key in ("force_field_padding", "force_field_spacing",
                "force_field_time_samples", "force_field_max_mb")
}


def _refuse_retired(key: str) -> None:
    why = RETIRED_SCENE_PARAMS.get(key)
    if why is not None:
        raise AttributeError(f"solver.param.{key} is not a setting: {why}")


# [feature] api:_SceneProxy
@blender_api
class _SceneProxy:
    """Attribute proxy for scene and SSH/connection parameters.

    Accessed as :attr:`Solver.param`.
    Writes go through ``zozo_contact_solver.set``, with type coercion.
    ``gravity`` is an alias for ``gravity_3d``.

    Writing a timeline-keyframed setting raises ``ValueError`` and writes nothing.
    Out-of-range numbers are stored as the nearest limit.

    ``force_field_collection`` and ``force_field_script`` take the datablock or its name; None clears.
    ``force_field_padding``, ``force_field_spacing``, ``force_field_time_samples`` and ``force_field_max_mb`` raise ``AttributeError``.
    They are not settings, since force fields are evaluated exactly at every vertex.

    Example::

        solver.param.step_size = 0.004
        print(solver.param.gravity)
        solver.param.force_field_collection = bpy.data.collections["Fields"]
        solver.param.force_field_preview_resolution = (8, 8, 8)

    Keyframed parameters use :meth:`dyn`::

        solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))
    """

    # [feature] api:_SceneProxy.dyn
    @blender_api
    def dyn(self, key: str) -> _DynParamBuilder:
        """Select a parameter for dynamic keyframing.

        Args:
            key: One of ``"gravity"``, ``"wind"``, ``"air_density"``,
                ``"air_friction"``, ``"vertex_air_damp"``.

        Returns:
            A chainable :class:`DynParam` builder.

        Raises:
            ValueError: If *key* is invalid.  Adding a keyframe also raises it if
                the solve ignores the schedule: the setting is timeline-keyframed,
                or gravity comes from the scene.

        Example::

            solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))
        """
        return _DynParamBuilder(key)

    def __setattr__(self, key, value):
        _refuse_retired(key)
        # A datablock (the force field's Collection or script Text) travels
        # by name, and None clears the pointer.
        if isinstance(value, bpy.types.ID):
            value = value.name
        elif value is None:
            value = ""
        from ...mcp.decorators import api_value

        value = api_value(key, value)
        # A whole number given as a float is that integer, as for an MCP
        # integer argument; the setting is written as text, where "12.0"
        # would not read as one.
        if isinstance(value, float) and value.is_integer():
            addon = get_addon_data(bpy.context.scene)
            name = SCENE_PARAM_ALIASES.get(key, key)
            for owner in (addon.state, addon.ssh_state):
                prop = owner.bl_rna.properties.get(name)
                if prop is not None:
                    if prop.type == "INT" and not prop.is_array:
                        value = int(value)
                    break
        # A setting the timeline keys is driven by its keyframes, so a write
        # is refused as set_scene_parameters refuses it.
        from ...core.encoder.scene_anim import keyed_write_refusal

        refusal = keyed_write_refusal(
            bpy.context.scene, {SCENE_PARAM_ALIASES.get(key, key)})
        if refusal is not None:
            raise ValueError(refusal)
        bpy.ops.zozo_contact_solver.set(key=str(key), value=str(value))

    def __getattr__(self, key):
        _refuse_retired(key)
        key = SCENE_PARAM_ALIASES.get(key, key)
        scene = bpy.context.scene
        addon_data = get_addon_data(scene)
        if hasattr(addon_data.state, key):
            return getattr(addon_data.state, key)
        if hasattr(addon_data.ssh_state, key):
            return getattr(addon_data.ssh_state, key)
        raise AttributeError(f"No scene property '{key}'")
