# License: GPL-3.0-or-later
"""Invisible collider proxies (walls, spheres) and shared collider param proxy.

See :mod:`blender_addon.ops.api` for the package overview.
"""

import bpy  # pyright: ignore

from ...models.collection_utils import (
    collider_keyframe_states,
    generate_unique_name,
    index_after_removal,
    sort_keyframes_by_frame,
    validate_no_duplicate_frame,
)
from ...models.groups import get_addon_data
from .._api_markers import blender_api, blender_api_hide
from ...core.availability import require_editable_scene


# ---------------------------------------------------------------------------
# Invisible collider builders
# ---------------------------------------------------------------------------


def _vec3(name, value):
    """``value`` as three floats, or a ValueError naming it; a Vector or any
    other sequence of three is taken."""
    from ...core.utils import check_vec3

    return check_vec3(name, value, ValueError)


def _init_collider(state, collider_type, name_prefix):
    """Add a new invisible collider to *state* and seed the frame-1 keyframe.

    Shared by the Wall and Sphere builders.  Returns the freshly added
    collider item; the caller fills in the type-specific fields (normal,
    radius).  The collider type, auto-generated unique name, the initial
    keyframe at frame 1, and the active-index update are common to both.
    """
    require_editable_scene()
    item = state.invisible_colliders.add()
    item.collider_type = collider_type
    existing = [c.name for c in state.invisible_colliders if c.collider_type == collider_type]
    item.name = generate_unique_name(name_prefix, existing)
    # A collider is previewed from the moment it is added, as the panel's Add
    # shows it.
    item.show_preview = True
    kf = item.keyframes.add()
    kf.frame = 1
    state.invisible_colliders_index = len(state.invisible_colliders) - 1
    return item


def _collider_index(key) -> int:
    """Index of the collider named by *key*, ``(collider_type, name)``, in the
    active scene's invisible colliders.

    A builder or parameter proxy holds this key rather than a reference to
    the list item. Blender's references into a collection point at a slot of
    its storage, so deleting an earlier collider slides a later one under a
    held reference and adding colliders can move the storage altogether; the
    reference then names another collider, or none. The name is unique within
    its type, since it is generated so (``generate_unique_name``).

    Raises:
        ValueError: If no such collider exists any more (deleted, renamed,
            or ``solver.clear()``).
    """
    collider_type, name = key
    state = get_addon_data(bpy.context.scene).state
    for i, item in enumerate(state.invisible_colliders):
        if item.collider_type == collider_type and item.name == name:
            return i
    raise ValueError(f"Invisible collider '{name}' not found")


def _collider_item(key):
    """The live collider item named by *key* (see :func:`_collider_index`)."""
    state = get_addon_data(bpy.context.scene).state
    return state.invisible_colliders[_collider_index(key)]


def _collider_key(item) -> tuple:
    return (item.collider_type, item.name)


def _delete_collider(key):
    """Remove the collider named by *key* from the active scene's invisible
    colliders.

    Shared by the Wall and Sphere builders' ``delete`` methods so the
    index fix-up and overlay invalidation live in one place.
    """
    require_editable_scene()
    index = _collider_index(key)
    state = get_addon_data(bpy.context.scene).state
    state.invisible_colliders.remove(index)
    state.invisible_colliders_index = index_after_removal(
        state.invisible_colliders_index,
        [index],
        len(state.invisible_colliders),
    )
    from ...models.groups import invalidate_overlays
    invalidate_overlays()


def _resolved_before(item, frame):
    """``(position, radius)`` *item* holds just before *frame*."""
    held = (tuple(item.position), item.radius)
    for kf, state in zip(item.keyframes, collider_keyframe_states(item)):
        if kf.frame >= frame:
            break
        held = state
    return held


# [feature] api:_ColliderParamProxy
@blender_api
class _ColliderParamProxy:
    """Attribute proxy for invisible-collider parameters.

    Accessed via :attr:`Wall.param` or :attr:`Sphere.param`.
    Unlisted names raise :class:`AttributeError`.

    Attributes:

    - ``friction``: contact friction coefficient
    - ``contact_gap``: contact gap thickness
    - ``thickness``: wall/sphere shell thickness
    - ``enable_active_duration``: ``True`` to limit collider lifetime
    - ``active_duration``: first Blender frame where the collider is inactive,
      not a frame count

    Example::

        wall = solver.add_wall((0, 0, 0), (0, 0, 1))
        wall.param.friction = 0.5
        wall.param.contact_gap = 0.002
        wall.param.thickness = 0.01
        wall.param.enable_active_duration = True
        wall.param.active_duration = 60  # active through frame 59; off from 60

        sphere = solver.add_sphere((0, 0, 1), 0.5)
        sphere.param.friction = 0.3
    """

    def __init__(self, item):
        object.__setattr__(self, "_key", _collider_key(item))

    def __setattr__(self, key, value):
        require_editable_scene()
        item = _collider_item(object.__getattribute__(self, "_key"))
        if key in ("contact_gap", "friction", "thickness", "enable_active_duration", "active_duration"):
            from ...mcp.decorators import api_value

            setattr(item, key, api_value(key, value))
        else:
            raise AttributeError(f"Unknown collider param '{key}'")

    def __getattr__(self, key):
        item = _collider_item(object.__getattribute__(self, "_key"))
        if key in ("contact_gap", "friction", "thickness", "enable_active_duration", "active_duration"):
            return getattr(item, key)
        raise AttributeError(f"Unknown collider param '{key}'")

# [feature] api:_InvisibleWallBuilder
@blender_api
class _InvisibleWallBuilder:
    """Chainable builder for invisible wall colliders.

    Returned by :meth:`Solver.add_wall`.
    Keyframe frames must strictly increase.
    Call :meth:`time` before each keyframe, or ``ValueError`` is raised.
    Mutating methods return ``self``.

    Example::

        solver.add_wall((0, 0, 0), (0, 0, 1)).param.friction = 0.5
        (solver.add_wall((0, 0, 0), (0, 1, 0))
               .time(60).hold().time(61).move_to((0, 1, 0)))
    """

    def __init__(self, position, normal):
        state = get_addon_data(bpy.context.scene).state
        item = _init_collider(state, "WALL", "Wall")
        self._key = _collider_key(item)
        self._item.position = tuple(position)
        self._item.normal = tuple(normal)
        self._frame = 1

    @classmethod
    @blender_api_hide
    def attach_to_last(cls) -> "_InvisibleWallBuilder":
        """Return a builder bound to the most-recently-added collider
        without re-adding.  Used by ``_Solver.add_wall`` after the service
        has already performed the add."""
        inst = cls.__new__(cls)
        state = get_addon_data(bpy.context.scene).state
        inst._key = _collider_key(state.invisible_colliders[-1])
        inst._frame = 1
        return inst

    @property
    def _item(self):
        return _collider_item(self._key)

    # [feature] api:_InvisibleWallBuilder.param
    @property
    @blender_api
    def param(self) -> _ColliderParamProxy:
        """Collider parameter proxy.  See :class:`ColliderParam`.

        Example::

            wall = solver.add_wall((0, 0, 0), (0, 0, 1))
            wall.param.friction = 0.5
        """
        return _ColliderParamProxy(self._item)

    # [feature] api:_InvisibleWallBuilder.time
    @blender_api
    def time(self, frame: int) -> "_InvisibleWallBuilder":
        """Advance the keyframe cursor.

        Args:
            frame: Target frame (must be strictly greater than the current
                cursor position).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *frame* is not strictly increasing.

        Example::

            (solver.add_wall((0, 0, 0), (0, 0, 1))
                   .time(60).move_to((0, 0, 0.5)))
        """
        from ...mcp.decorators import api_integer

        frame = api_integer("frame", frame)
        if frame <= self._frame:
            raise ValueError(f"Frame must be increasing: {frame} <= {self._frame}")
        self._frame = frame
        return self

    # [feature] api:_InvisibleWallBuilder.hold
    @blender_api
    def hold(self) -> "_InvisibleWallBuilder":
        """Hold the previous position at the current cursor frame.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_wall((0, 0, 0), (0, 0, 1))
                   .time(60).hold().time(90).move_to((0, 0, 0.5)))
        """
        self._add_keyframe(use_hold=True)
        return self

    # [feature] api:_InvisibleWallBuilder.move_to
    @blender_api
    def move_to(self, position) -> "_InvisibleWallBuilder":
        """Keyframe a new absolute position at the current cursor frame.

        Args:
            position: ``(x, y, z)`` world-space position.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_wall((0, 0, 0), (0, 0, 1))
                   .time(60).move_to((0, 0, 1.0)))
        """
        self._add_keyframe(use_hold=False, position=position)
        return self

    # [feature] api:_InvisibleWallBuilder.move_by
    @blender_api
    def move_by(self, delta) -> "_InvisibleWallBuilder":
        """Keyframe a position offset from the previous keyframe.

        Args:
            delta: ``(dx, dy, dz)`` offset added to the previous
                keyframed position.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_wall((0, 0, 0), (0, 0, 1))
                   .time(60).move_by((0, 0, 0.25)))
        """
        prev, _radius = _resolved_before(self._item, self._frame)
        new_pos = [prev[i] + delta[i] for i in range(3)]
        self._add_keyframe(use_hold=False, position=new_pos)
        return self

    # [feature] api:_InvisibleWallBuilder.delete
    @blender_api
    def delete(self) -> None:
        """Remove this wall collider from the scene.

        Raises:
            ValueError: If the collider no longer exists (already deleted,
                renamed, or after ``solver.clear()``).

        Example::

            wall = solver.add_wall((0, 0, 0), (0, 0, 1))
            wall.delete()
        """
        _delete_collider(self._key)

    def _add_keyframe(self, use_hold=False, position=None):
        require_editable_scene()
        item = self._item  # found by a walk of the colliders
        validate_no_duplicate_frame(item.keyframes, self._frame)
        previous, _radius = _resolved_before(item, self._frame)
        # Every value is read before the keyframe exists, so one that cannot
        # be stored leaves the collider as it was.
        placed = None
        if not use_hold:
            placed = _vec3("position", previous if position is None else position)
        kf = item.keyframes.add()
        kf.frame = self._frame
        kf.use_hold = use_hold
        if not use_hold:
            kf.position = placed
        sort_keyframes_by_frame(item.keyframes)

# [feature] api:_InvisibleSphereBuilder
@blender_api
class _InvisibleSphereBuilder:
    """Chainable builder for invisible sphere colliders.

    Returned by :meth:`Solver.add_sphere`.
    Keyframe frames must strictly increase.
    Call :meth:`time` before each keyframe, or ``ValueError`` is raised.
    Mutating methods return ``self``.

    Example::

        solver.add_sphere((0, 0, 0), 0.98).invert().hemisphere()
        (solver.add_sphere((0, 0, 0), 1.0)
               .time(60).hold().time(61).radius(0.5))
    """

    def __init__(self, position, radius):
        state = get_addon_data(bpy.context.scene).state
        item = _init_collider(state, "SPHERE", "Sphere")
        self._key = _collider_key(item)
        self._item.position = tuple(position)
        self._item.radius = float(radius)
        self._frame = 1

    @classmethod
    @blender_api_hide
    def attach_to_last(cls) -> "_InvisibleSphereBuilder":
        """Bind to the most-recently-added sphere collider without
        adding a new one (the service already did)."""
        inst = cls.__new__(cls)
        state = get_addon_data(bpy.context.scene).state
        inst._key = _collider_key(state.invisible_colliders[-1])
        inst._frame = 1
        return inst

    @property
    def _item(self):
        return _collider_item(self._key)

    # [feature] api:_InvisibleSphereBuilder.param
    @property
    @blender_api
    def param(self) -> _ColliderParamProxy:
        """Collider parameter proxy.  See :class:`ColliderParam`.

        Example::

            sphere = solver.add_sphere((0, 0, 0), 1.0)
            sphere.param.friction = 0.3
        """
        return _ColliderParamProxy(self._item)

    # [feature] api:_InvisibleSphereBuilder.invert
    @blender_api
    def invert(self) -> "_InvisibleSphereBuilder":
        """Flip the sphere inside-out so contact is on the inside surface.

        Returns:
            ``self`` for chaining.

        Example::

            solver.add_sphere((0, 0, 0), 1.0).invert()
        """
        require_editable_scene()
        self._item.invert = True
        return self

    # [feature] api:_InvisibleSphereBuilder.hemisphere
    @blender_api
    def hemisphere(self) -> "_InvisibleSphereBuilder":
        """Treat this collider as a hemisphere rather than a full sphere.

        Returns:
            ``self`` for chaining.

        Example::

            solver.add_sphere((0, 0, 0), 1.0).hemisphere()
        """
        require_editable_scene()
        self._item.hemisphere = True
        return self

    # [feature] api:_InvisibleSphereBuilder.time
    @blender_api
    def time(self, frame: int) -> "_InvisibleSphereBuilder":
        """Advance the keyframe cursor.

        Args:
            frame: Target frame (must be strictly greater than the current
                cursor position).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *frame* is not strictly increasing.

        Example::

            (solver.add_sphere((0, 0, 0), 1.0)
                   .time(60).move_to((0, 0, 1.0)))
        """
        from ...mcp.decorators import api_integer

        frame = api_integer("frame", frame)
        if frame <= self._frame:
            raise ValueError(f"Frame must be increasing: {frame} <= {self._frame}")
        self._frame = frame
        return self

    # [feature] api:_InvisibleSphereBuilder.hold
    @blender_api
    def hold(self) -> "_InvisibleSphereBuilder":
        """Hold the previous position and radius at the current cursor frame.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_sphere((0, 0, 0), 1.0)
                   .time(60).hold().time(90).radius(0.5))
        """
        self._add_keyframe(use_hold=True)
        return self

    # [feature] api:_InvisibleSphereBuilder.move_to
    @blender_api
    def move_to(self, position) -> "_InvisibleSphereBuilder":
        """Keyframe a new absolute position at the current cursor frame.

        Args:
            position: ``(x, y, z)`` world-space position.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_sphere((0, 0, 0), 1.0)
                   .time(60).move_to((0, 0, 2.0)))
        """
        self._add_keyframe(use_hold=False, position=position)
        return self

    # [feature] api:_InvisibleSphereBuilder.radius
    @blender_api
    def radius(self, r) -> "_InvisibleSphereBuilder":
        """Keyframe a new radius at the current cursor frame.

        Args:
            r: New radius.  Values below 0.001 are stored as 0.001.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_sphere((0, 0, 0), 1.0)
                   .time(60).radius(0.25))  # shrink over 60 frames
        """
        self._add_keyframe(use_hold=False, radius=r)
        return self

    # [feature] api:_InvisibleSphereBuilder.transform_to
    @blender_api
    def transform_to(self, position, radius) -> "_InvisibleSphereBuilder":
        """Keyframe both position and radius together.

        Args:
            position: ``(x, y, z)`` world-space position.
            radius: New radius.

        Returns:
            ``self`` for chaining.

        Example::

            (solver.add_sphere((0, 0, 0), 1.0)
                   .time(60).transform_to((0, 0, 1.0), 0.5))
        """
        self._add_keyframe(use_hold=False, position=position, radius=radius)
        return self

    # [feature] api:_InvisibleSphereBuilder.delete
    @blender_api
    def delete(self) -> None:
        """Remove this sphere collider from the scene.

        Raises:
            ValueError: If the collider no longer exists (already deleted,
                renamed, or after ``solver.clear()``).

        Example::

            sphere = solver.add_sphere((0, 0, 0), 1.0)
            sphere.delete()
        """
        _delete_collider(self._key)

    def _add_keyframe(self, use_hold=False, position=None, radius=None):
        require_editable_scene()
        item = self._item  # found by a walk of the colliders
        validate_no_duplicate_frame(item.keyframes, self._frame)
        previous_position, previous_radius = _resolved_before(item, self._frame)
        placed = sized = None
        if not use_hold:
            placed = _vec3(
                "position",
                previous_position if position is None else position)
            from ...mcp.decorators import api_number

            sized = api_number(
                "radius", previous_radius if radius is None else radius)
        kf = item.keyframes.add()
        kf.frame = self._frame
        kf.use_hold = use_hold
        if not use_hold:
            kf.position = placed
            kf.radius = sized
        sort_keyframes_by_frame(item.keyframes)
