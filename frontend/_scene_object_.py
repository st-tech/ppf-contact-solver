# File: _scene_object_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""The :class:`Object` class.

An ``Object`` is a placed instance of a registered asset. It carries a
4x4 transform, per-vertex colors, pins, stitches, and material
parameters. Instances are created via ``scene.add(...)`` in
``_scene_.py`` and are typically configured through chainable methods
defined on this class.

The class is re-exported from :mod:`frontend._scene_` for backward
compatibility.
"""

from typing import Optional, Union

import numpy as np

from . import _rust  # type: ignore[attr-defined]

from ._asset_ import AssetManager
from ._compat_ import ObjectParamHolder
from ._param_ import ParamHolder, object_param
from ._scene_ import EnumColor, _stitch_rest_rows
from ._scene_pin_ import PinHolder
from ._scene_transform_ import (
    TransformAnimation,
    _apply_transform_to_verts,
    _axis_angle_to_quat,
    _quat_multiply,
    _quat_to_mat3,
)

EPS = 1e-3

# The parameters a tetrahedral object can animate with `set_param_anim`. Its
# animated contact values reach its surface triangles, which carry its contact
# material, and `shrink` has a per-tetrahedron schedule of its own, from which
# the solver rebuilds the rest shape every step. Its other elastic material
# lives on its tetrahedra, which have no per-frame table, so such a key would
# be written where nothing reads it.
_TET_ANIMATED_KEYS = frozenset({"friction", "contact-gap", "contact-offset", "shrink"})


def _interp_samples(samples: list, times: list, time: float):
    """`samples` linearly interpolated at `time`, holding at both ends.

    `times` is strictly increasing. A time before the first sample or after the
    last one takes that sample unchanged, which is how the solver reads its own
    keyframe times, so the host and the device agree outside the authored range.
    """
    if len(samples) == 1 or time <= times[0]:
        return samples[0]
    if time >= times[-1]:
        return samples[-1]
    hi = next(i for i, t in enumerate(times) if t > time)
    span = times[hi] - times[hi - 1]
    alpha = (time - times[hi - 1]) / span
    return samples[hi - 1] + (samples[hi] - samples[hi - 1]) * alpha


# [feature] frontend:Object
class Object:
    """The object class.

    An ``Object`` is a placed instance of a registered asset. It carries a
    4x4 transform, per-vertex colors, pins, stitches, and material
    parameters. Instances are created via ``scene.add("<mesh_name>")`` and
    are typically configured through chainable methods.

    Example:
        Chain placement, material, and pinning onto a cloth sheet::

            sheet = scene.add("sheet").at(0, 0.6, 0).jitter()
            sheet.param.set("strain-limit", 0.05)
            sheet.pin(sheet.grab([-1, 0, -1]) + sheet.grab([1, 0, -1]))
    """

    # Declared at class scope as well as in `clear` so an Object unpickled
    # from an app saved before per-object visibility existed still answers
    # the attribute instead of raising the first time a scene is built.
    _visible: bool = True
    # Declared at class scope for the same reason: an Object unpickled from an
    # app saved before Cosserat rods existed reads as a plain object with no
    # authored roll.
    _is_cosserat: bool = False
    _cosserat_tilt: Optional[np.ndarray] = None

    def __init__(self, asset: AssetManager, name: str):
        self._asset = asset
        self._name = name
        self._static = False
        self._is_pdrd = False
        self._is_cosserat = False
        # Per-vertex roll of a Cosserat rod's material frame about its tangent,
        # in radians and this object's own vertex order, or None. Set by
        # `tilt`, which only a Cosserat rod accepts.
        self._cosserat_tilt = None
        self._param = ObjectParamHolder(object_param(self.obj_type))
        # Per-key animated material values, one entry per keyframe in the
        # scene's shared `param_anim_times`. Empty for an object whose
        # materials are constant, which is every object unless the caller
        # keyframed a slider.
        self._param_anim: dict[str, list[float]] = {}
        # Spatial material maps: key -> (per-vertex weights, target value).
        # The effective value is lerp(base, target, w) with `base` the object's
        # ordinary param, so a weight of 0 reproduces the unmapped result
        # exactly and the calibrated presets keep their meaning.
        self._param_spatial: dict[str, tuple[list, list[float], float]] = {}
        self._param_spatial_elem: dict[tuple[str, str], list] = {}
        self._param_scale: dict[str, np.ndarray] = {}
        self.clear()

    # [feature] frontend:Object.name
    @property
    def name(self) -> str:
        """Get name of the object.

        Example:
            Read the asset reference name back from an object::

                obj = scene.add("sheet")
                assert obj.name == "sheet"
        """
        return self._name

    # [feature] frontend:Object.static
    @property
    def static(self) -> bool:
        """Get whether the object is static.

        Example:
            Pinning every vertex turns an object into a static collider::

                obj = scene.add("sphere")
                obj.pin()
                obj.update_static()
                assert obj.static
        """
        return self._static

    # [feature] frontend:Object.pdrd
    @property
    def pdrd(self) -> bool:
        """Get whether the object is a PDRD body.

        A PDRD body is a Tri-asset object whose vertices move
        rigidly through a single best-fit rigid transform shared by
        the whole body. Set via :meth:`as_pdrd`.

        Example:
            Flag a cube as PDRD and inspect the result::

                obj = scene.add("cube").as_pdrd()
                assert obj.pdrd
        """
        return self._is_pdrd

    # [feature] frontend:Object.cosserat
    @property
    def cosserat(self) -> bool:
        """Get whether the object is a Cosserat rod.

        A Cosserat rod is a Rod-asset strand whose segments each carry an
        orientation frame, coupled to the vertex positions by stretch,
        shear, bending and twist energies. Set via :meth:`as_cosserat`.

        Example:
            Flag a rope as a Cosserat rod and inspect the result::

                obj = scene.add("rope").as_cosserat()
                assert obj.cosserat
        """
        return self._is_cosserat

    # [feature] frontend:Object.visible
    @property
    def visible(self) -> bool:
        """Get whether the object is drawn.

        False only when :meth:`invisible` was called. Visibility never
        reaches the solver: an invisible object still simulates and
        collides.

        Example:
            Read back the flag set by :meth:`invisible`::

                obj = scene.add("container").invisible()
                assert not obj.visible
        """
        return self._visible

    def _claim_param_spatial(self, key: str) -> None:
        """Reserve `key` for one map, refusing a second one or a bad key."""
        if key not in self._param.key_list():
            raise KeyError(
                f"Parameter '{key}' not found on a '{self.obj_type}' object, "
                "so it cannot carry a spatial map"
            )
        if key in self._param_spatial:
            raise ValueError(
                f"'{key}' already carries a spatial map on this object; each "
                "parameter takes at most one"
            )
        if self.map_element_key is None:
            raise ValueError(
                f"a spatial map for '{key}' needs an object with elements to "
                f"reduce over; a '{self.obj_type}' object has neither faces, "
                "tetrahedra nor rod segments"
            )

    def _validated_weights(self, key: str, weights, where: str = "") -> np.ndarray:
        """`weights` as one float32 value per vertex, in [0, 1]."""
        w = np.asarray(weights, dtype=np.float32).ravel()
        n_vert = len(self.get("V"))
        if len(w) != n_vert:
            raise ValueError(
                f"spatial map for '{key}'{where} has {len(w)} weights but the "
                f"object has {n_vert} vertices"
            )
        if not np.all(np.isfinite(w)):
            raise ValueError(
                f"spatial map for '{key}'{where} contains non-finite weights"
            )
        if w.min() < 0.0 or w.max() > 1.0:
            raise ValueError(
                f"spatial map weights for '{key}'{where} must lie in [0, 1], "
                f"got [{float(w.min())}, {float(w.max())}]"
            )
        return w

    # [feature] frontend:Object.map_element_key
    @property
    def map_element_key(self) -> Optional[str]:
        """The connectivity array a spatial map on this object is reduced
        over: "F" for an object with faces, "T" for one with tetrahedra only,
        "E" for a rod, or None for an object with no elements.

        A tetrahedralized object answers "F", its surface, which is the table
        a contact parameter is read from; the build reduces a map over its
        tetrahedra as well, by naming "T" itself.
        """
        for element_key in ("F", "T"):
            if self.get(element_key) is not None:
                return element_key
        if self.obj_type == "rod" and self.get("E") is not None:
            return "E"
        return None

    # [feature] frontend:Object.set_param_spatial
    def set_param_spatial(self, key: str, weights, target: float) -> "Object":
        """Vary one material parameter across this object's elements.

        The effective value at a vertex is ``lerp(base, target, w)``, where
        ``base`` is the object's ordinary parameter. A weight of 0 therefore
        reproduces the unmapped result exactly, which is what keeps the
        calibrated material presets meaningful.

        Each element takes the MEAN of its own vertices' weights. A coefficient
        that varied inside an element would make the force stop being the
        gradient of any energy, and its Hessian stop being the one the PSD
        projection was derived for, so the reduction to one value per element
        happens here rather than being left to the solver.

        A rod's elements are its segments, so a segment takes the mean of its
        two ends. Bending acts at the vertex between two segments, and the
        solver gives that vertex the mean of the two segments' values.

        Args:
            key (str): The material parameter key. Must exist on this object.
            weights: One weight per vertex of this object, each in [0, 1].
            target (float): The value reached where the weight is 1.

        Returns:
            Object: This object, for chaining.
        """
        self._claim_param_spatial(key)
        w = self._validated_weights(key, weights)
        self._param_spatial[key] = ([w], [0.0], float(target))
        return self

    # [feature] frontend:Object.set_param_spatial_anim
    def set_param_spatial_anim(
        self, key: str, weight_frames, times, target: float
    ) -> "Object":
        """Vary one material parameter across elements AND over time.

        `weight_frames[i]` holds the weights at `times[i]`, and the weights at
        an intermediate time are the linear interpolation of the two samples
        that bracket it. Outside the authored range the nearest sample holds,
        matching how the solver reads its own keyframe times.

        Args:
            key (str): The material parameter key. Must exist on this object.
            weight_frames: One weight array per entry in `times`.
            times (list[float]): Strictly increasing simulated times, starting
                at 0.0 so every solve time is bracketed or clamped. They are
                this map's own: the scene needs no ``set_param_anim_times`` for
                them, and a scene that has some keeps both sets.
            target (float): The value reached where the weight is 1.

        Returns:
            Object: This object, for chaining.
        """
        self._claim_param_spatial(key)
        if self.obj_type == "rod":
            raise ValueError(
                f"a spatial map for '{key}' on a rod cannot change over time: "
                "the per-frame material tables are written for triangles, so "
                "a rod segment keeps the value it was built with. Give the "
                "rod one weight array with set_param_spatial."
            )
        t = [float(x) for x in times]
        if len(weight_frames) != len(t):
            raise ValueError(
                f"spatial map for '{key}' has {len(weight_frames)} weight "
                f"arrays for {len(t)} times"
            )
        if not t:
            raise ValueError(f"spatial map for '{key}' has no samples")
        if t[0] != 0.0:
            raise ValueError(
                f"spatial map for '{key}' starts at time {t[0]}; the first "
                "sample is the map at simulated time zero"
            )
        if any(b <= a for a, b in zip(t, t[1:])):
            raise ValueError(
                f"spatial map times for '{key}' must strictly increase, got {t}"
            )
        frames = [
            self._validated_weights(key, w, f" at sample {i}")
            for i, w in enumerate(weight_frames)
        ]
        self._param_spatial[key] = (frames, t, float(target))
        return self

    # [feature] frontend:Object.set_param_scale
    def set_param_scale(self, key: str, factors) -> "Object":
        """Multiply one material parameter by a factor that varies over a shell.

        The factor comes last: it multiplies what the parameter, its
        animation and its spatial map give. Use it for a strip that is
        thicker than the rest, as where the cloth lies double along a seam.
        Each triangle takes the mean of its own vertices' factors.

        Args:
            key (str): The material parameter key. Must exist on this object.
            factors: One factor per vertex of this object, above zero.

        Returns:
            Object: This object, for chaining.

        Raises:
            KeyError: If ``key`` is not a parameter of this object.
            ValueError: If the object is no shell, or the factors are not one
                finite number above zero for each vertex.

        Example:
            Make the first 20 vertices of a sheet three times as hard to bend::

                factors = np.ones(len(V))
                factors[:20] = 3.0
                scene.add("sheet").set_param_scale("bend", factors)
        """
        if self.obj_type != "tri":
            raise ValueError(
                f"a factor on '{key}' needs a shell, and this is a '{self.obj_type}' object"
            )
        if key not in self._param.key_list():
            raise KeyError(f"Parameter '{key}' not found on a '{self.obj_type}' object")
        scale = np.asarray(factors, dtype=np.float64).ravel()
        n_vert = len(self.get("V"))
        if len(scale) != n_vert:
            raise ValueError(
                f"the factors on '{key}' are {len(scale)}, but the object has {n_vert} vertices"
            )
        if not (np.isfinite(scale) & (scale > 0.0)).all():
            raise ValueError(f"a factor on '{key}' is not a finite number above zero")
        self._param_scale[key] = scale
        return self

    # [feature] frontend:Object.param_spatial
    @property
    def param_spatial(self) -> dict:
        """Spatial material maps, keyed by parameter."""
        return self._param_spatial

    # [feature] frontend:Object.animated_spatial_keys
    @property
    def animated_spatial_keys(self) -> list[str]:
        """Parameters whose map changes over time."""
        return [k for k, (frames, _t, _target) in self._param_spatial.items()
                if len(frames) > 1]

    def _varies(self, key: str) -> bool:
        """Whether `key` has a map or a factor, so its elements differ."""
        return key in self._param_spatial or key in self._param_scale

    def _reduced_weights(self, key: str, element_key: str) -> list:
        """`key`'s weight samples reduced to one coefficient per element."""
        cached = self._param_spatial_elem.get((key, element_key))
        if cached is not None:
            return cached
        elements = self.get(element_key)
        if elements is None:
            raise ValueError(
                f"a spatial map for '{key}' needs a '{element_key}' element "
                f"table; a '{self.obj_type}' object has none"
            )
        idx = np.asarray(elements)
        frames, _times, _target = self._param_spatial[key]
        # Mean of the element's own vertices: one coefficient per element.
        reduced = [w[idx].mean(axis=1) for w in frames]
        self._param_spatial_elem[(key, element_key)] = reduced
        return reduced

    # [feature] frontend:Object.element_param_values
    def element_param_values(
        self, key: str, base: float, time: float, element_key: str = "F"
    ) -> Optional[np.ndarray]:
        """This object's per-element values for `key`, or None where every
        element has the same: with no map and no factor.

        `base` is the value the map blends away from, which is the object's
        static parameter for an unanimated key and that frame's value for an
        animated one, so a parameter can be animated and mapped at once.
        `element_key` names the asset's connectivity array: "F" for surface
        triangles, "T" for tetrahedra.

        The element mean and the interpolation over time commute, because the
        mean is linear, so the weights are reduced once per element table and
        the interpolation runs on the reduced arrays.
        """
        entry = self._param_spatial.get(key)
        scale = self._param_scale.get(key)
        if scale is not None:
            scale = scale[np.asarray(self.get(element_key))].mean(axis=1)
        if entry is None:
            return None if scale is None else base * scale
        _frames, times, target = entry
        reduced = self._reduced_weights(key, element_key)
        w_elem = _interp_samples(reduced, times, time)
        values = base + (target - base) * w_elem
        return values if scale is None else values * scale

    # [feature] frontend:Object.set_param_anim
    def set_param_anim(self, key: str, values: list[float]) -> "Object":
        """Animate one material parameter over the scene's keyframe times.

        Args:
            key (str): The material parameter key, as registered in
                ``object_param``. Must already exist on this object.
            values (list[float]): One value per entry in the scene's
                ``param_anim_times``, in the same order.

        Returns:
            Object: This object, for chaining.

        The values are matched with the times at :meth:`Scene.build`, which
        raises if the scene was given none with ``Scene.set_param_anim_times``.

        Raises:
            KeyError: If ``key`` is not a parameter of this object.
            ValueError: If ``values`` is empty, or this is a tetrahedral
                object and ``key`` is not ``friction``, ``contact-gap``,
                ``contact-offset`` or ``shrink``, or a shell and ``key`` is the
                solid-only ``shrink``.
        """
        if key not in self._param.key_list():
            raise KeyError(
                f"Parameter '{key}' not found on a '{self.obj_type}' object, "
                "so it cannot be animated"
            )
        if self.obj_type == "tet" and key not in _TET_ANIMATED_KEYS:
            raise ValueError(
                f"'{key}' cannot be animated on a tetrahedral object: its "
                "elastic material lives on its tetrahedra, which carry no "
                "per-frame table. Only "
                f"{', '.join(sorted(_TET_ANIMATED_KEYS))} animate."
            )
        if key == "shrink" and self.obj_type != "tet":
            raise ValueError(
                "'shrink' is a solid's uniform shrink and has no effect on a "
                f"'{self.obj_type}' object; a shell keys 'shrink-x' and "
                "'shrink-y' instead."
            )
        if key in ("shrink-x", "shrink-y") and self.obj_type != "tri":
            raise ValueError(
                f"'{key}' is a shell's per-axis shrink and has no effect on a "
                f"'{self.obj_type}' object."
            )
        if not values:
            raise ValueError(f"Animated parameter '{key}' needs at least one value")
        self._param_anim[key] = [float(v) for v in values]
        return self

    # [feature] frontend:Object.param_anim
    @property
    def param_anim(self) -> dict[str, list[float]]:
        """Animated material values, keyed by parameter, one entry per keyframe."""
        return self._param_anim

    # [feature] frontend:Object.param
    @property
    def param(self) -> ParamHolder:
        """Get the material parameters of the object.

        Returns:
            ParamHolder: The material parameters of the object.

        Example:
            Configure the Young's modulus through the returned holder::

                scene.add("sheet").param.set("young-mod", 1e5)
        """
        return self._param

    # [feature] frontend:Object.obj_type
    @property
    def obj_type(self) -> str:
        """Get the type of the object.

        Returns:
            str: The type of the object, either "rod", "tri", "tet", or
            "points".

        Example:
            Branch on object topology when iterating the scene::

                for obj in scene.object_dict.values():
                    if obj.obj_type == "tet":
                        obj.param.set("young-mod", 1e6)
        """
        return self._asset.fetch.get_type(self._name)

    # [feature] frontend:Object.object_color
    @property
    def object_color(self) -> Optional[list[float]]:
        """Get the object color.

        Example:
            Read the RGB color previously assigned via :meth:`color`::

                obj = scene.add("sheet").color(0.9, 0.3, 0.3)
                print(obj.object_color)
        """
        color = self._color
        if color is None:
            return None
        elif isinstance(color, list):
            return color
        else:
            return color.tolist()

    # [feature] frontend:Object.position
    @property
    def position(self) -> list[float]:
        """Get the object translation from the transform matrix.

        Example:
            Read back the translation set by :meth:`at`::

                obj = scene.add("sheet").at(0, 0.6, 0)
                assert obj.position == [0.0, 0.6, 0.0]
        """
        return self._transform[:3, 3].tolist()

    # [feature] frontend:Object.object_velocity
    @property
    def object_velocity(self) -> list[float] | np.ndarray:
        """Get the object velocity.

        Example:
            Inspect the initial velocity set via :meth:`velocity`::

                obj = scene.add("sheet").velocity(0, 0, -1)
                print(obj.object_velocity)
        """
        return self._velocity

    # [feature] frontend:Object.uv_coords
    @property
    def uv_coords(self) -> Optional[list[np.ndarray]]:
        """Get the UV coordinates.

        Example:
            Check whether the asset carries UV data for texturing::

                obj = scene.add("sheet")
                if obj.uv_coords is not None:
                    print(obj.uv_coords[0].shape)
        """
        return self._uv

    # [feature] frontend:Object.dynamic_color
    @property
    def dynamic_color(self) -> EnumColor:
        """Get the dynamic color type.

        Example:
            Inspect the dynamic color mode previously selected::

                obj = scene.add("sheet")
                print(obj.dynamic_color)
        """
        return self._dyn_color

    # [feature] frontend:Object.dynamic_intensity
    @property
    def dynamic_intensity(self) -> float:
        """Get the dynamic color intensity.

        Example:
            Read the scalar intensity used by dynamic coloring::

                obj = scene.add("sheet")
                print(obj.dynamic_intensity)
        """
        return self._dyn_intensity

    # [feature] frontend:Object.pin_list
    @property
    def pin_list(self) -> list[PinHolder]:
        """Get the list of pin holders.

        Example:
            Iterate pin holders attached to an object::

                obj = scene.add("sheet")
                obj.pin([0, 1, 2])
                for holder in obj.pin_list:
                    print(len(holder.index))
        """
        return self._pin

    # [feature] frontend:Object.clear
    def clear(self):
        """Clear the object data.

        Example:
            Reset an object's transform and pin state::

                obj = scene.select("sheet")
                obj.clear()
                obj.at(0, 0.6, 0)
        """
        self._transform = np.eye(4)  # Single 4x4 matrix for all transforms
        self._color: Union[np.ndarray, list[float], None] = None
        self._dyn_color = EnumColor.NONE
        self._dyn_intensity = 1.0
        self._static_color = [0.75, 0.75, 0.75]
        self._default_color = [1.0, 0.85, 0.0]
        self._velocity = [0.0, 0.0, 0.0]
        self._angular_velocity = [0.0, 0.0, 0.0]
        # The group this object belongs to, as set by :meth:`group`. None is
        # the default group every object told nothing shares.
        self._group_label: Optional[str] = None
        # PDRD hinge spec: None = free body, or ("hinge", pca_axis_index)
        # where pca_axis_index in {0, 1, 2} selects a principal axis of the
        # rest shape as the world rotation axle. See :meth:`hinge`.
        self._joint: Optional[tuple[str, int]] = None
        # Lock Translation axis: None = free (unlocked), or a unit-length
        # world-space direction vector. The solver later restricts this
        # object's mass-weighted center of mass to the line through its
        # initial position along this direction; rotation and deformation
        # stay free. See :meth:`lock_translation`.
        self._translation_lock: Optional[np.ndarray] = None
        # Lock All Translations: True pins the mass-weighted center of
        # mass to its initial POINT rather than to a line. No direction
        # is meaningful in that mode, so `_translation_lock` is None
        # whenever this is True and the two are mutually exclusive. THE
        # FLAG CARRIES THE ENABLE BIT: "is this object's translation
        # locked?" is `_translation_lock is not None or
        # _translation_lock_all`, never the axis alone. See
        # :meth:`lock_all_translations`.
        self._translation_lock_all: bool = False
        # Lock Rotation axis: None = free (unlocked), or a unit-length
        # world-space direction vector. The solver later restricts this
        # object's mass-weighted best-fit rigid rotation to rotation
        # about this axis only; translation and deformation stay free.
        # Coexists independently with `_translation_lock`. See
        # :meth:`lock_rotation`.
        self._rotation_lock: Optional[np.ndarray] = None
        # Lock Rotation mode: False (default) keeps `_rotation_lock` a
        # whitelist (only rotation about the axis is allowed); True flips
        # it to a blacklist (rotation about the axis is forbidden and the
        # perpendicular rotation plane stays free instead). Meaningless
        # while `_rotation_lock` is None. See
        # :meth:`lock_rotation_prohibit_axis`.
        self._rotation_lock_prohibit_axis: bool = False
        # Lock All Rotations: True forbids net rotation about every axis.
        # Neither an axis nor the whitelist/blacklist mode above is
        # meaningful in that mode, so `_rotation_lock` is None and
        # `_rotation_lock_prohibit_axis` is False whenever this is True.
        # THE FLAG CARRIES THE ENABLE BIT, exactly as for translation
        # above. See :meth:`lock_all_rotations`.
        self._rotation_lock_all: bool = False
        # Lock group: None = this object's Lock Translation and Lock
        # Rotation constrain it alone; a name = they constrain, as one
        # body, every object of the scene carrying the same name. See
        # :meth:`lock_group`.
        self._lock_group: Optional[str] = None
        self._velocity_schedule = []
        # Principal-axis angular velocity overwrite keyframes:
        # list of (time, pca_index, speed_rad_per_s). The spin axis is the
        # `pca_index`-th principal axis (0 = largest extent ... 2 = thinnest)
        # of the body's geometry, resolved dynamically in the solver from the
        # live (rotated / deformed) pose each time a keyframe fires. See
        # :meth:`angular_velocity_pca`.
        self._angular_velocity_schedule_pca = []
        # Fixed world-axis angular overwrite keyframes:
        # list of (time, [wx, wy, wz]) where the vector is the full angular
        # velocity (rad/s) in solver space. Used by World X/Y/Z and Custom
        # axis modes; the axis does NOT track the body (it is world-fixed).
        # See :meth:`angular_velocity_world`.
        self._angular_velocity_schedule_world = []
        self._collision_windows = []
        self._pin: list[PinHolder] = []
        # World-space (N, 3) reference vertices for the bending rest angle, or
        # None. When set, the solver computes this object's hinge rest angles
        # from these positions instead of the object's own initial pose. Set
        # by the decoder from the per-object ``bend_rest_vert`` scene field
        # (already transformed to world space, matching ``vertex(True)``).
        self._bend_rest_vert: Optional[np.ndarray] = None
        # Edges that rest folded and their angles in degrees, set through
        # ``set_fold_lines``.
        self._fold_edge: Optional[np.ndarray] = None
        self._fold_angle: Optional[np.ndarray] = None
        # Edges whose rest angle is offset, the key times and the offsets in
        # degrees, one row per key, set through ``set_rest_angle_map``.
        self._angle_edge: Optional[np.ndarray] = None
        self._angle_time: Optional[np.ndarray] = None
        self._angle_value: Optional[np.ndarray] = None
        # Edges that carry a thread, set through ``set_stitch_lines``: the
        # edges, the line each belongs to, and its stretch, bend and shorten.
        self._line_edge: Optional[np.ndarray] = None
        self._line_id: Optional[np.ndarray] = None
        self._line_value: Optional[np.ndarray] = None
        # Optional time-varying bending reference: keyframe times (seconds)
        # and per-keyframe world-space vertices, set by
        # ``set_bend_rest_vert_anim``.
        self._bend_rest_vert_times: Optional[np.ndarray] = None
        self._bend_rest_vert_anim: Optional[np.ndarray] = None
        # Optional rest shape a shell is measured against instead of its
        # starting pose, set by ``set_rest_vert``.
        self._rest_vert: Optional[np.ndarray] = None
        # Optional time-varying rest shape: keyframe times (seconds) and
        # per-keyframe world-space vertices, set by ``set_rest_vert_anim``.
        self._rest_vert_times: Optional[np.ndarray] = None
        self._rest_vert_anim: Optional[np.ndarray] = None
        self._normalize = False
        self._stitch = None
        self._stitch_rest_length = None
        self._uv = None
        self._transform_animation: Optional[TransformAnimation] = None
        # Flagged by the decoder when the object is a static-moving mesh
        # driven by a pin-shell (either fcurve or UI-op). Propagates into
        # PinData.hide_in_preview so the JupyterLab viewer doesn't draw
        # the all-vertex pin as user-facing pin markers.
        self._is_static_moving = False
        # Draw-time only. An invisible object is built, simulated, and
        # collided against exactly as a visible one; it is skipped by every
        # viewer and rendered image. Set via :meth:`invisible`.
        self._visible = True

    # [feature] frontend:Object.as_pdrd
    def as_pdrd(self) -> "Object":
        """Switch the object to Painless Differentiable Rotation Dynamics.

        The body must reference a Tri (surface) asset; PDRD is realized
        as a single exact per-body rigid transform over the surface mesh,
        so no tetrahedralization is needed or used. Swaps the parameter set
        to the PDRD defaults (volumetric ``density``, contact/friction;
        elastic terms are kept as zero placeholders so the existing
        per-face param expansion continues to work without
        per-pipeline branching).

        PDRD and static colliders are mutually exclusive.

        Returns:
            Object: ``self``, to allow chaining with placement and
            velocity builders.

        Example:
            Drop a cube and let contact resolve it as a rigid body::

                scene.add("cube").at(0, 1.0, 0).as_pdrd()
        """
        if self.obj_type != "tri":
            raise ValueError(
                f"as_pdrd() requires a Tri (surface) asset; got {self.obj_type!r}"
            )
        if self._static:
            raise ValueError("as_pdrd() cannot be applied to a static object")
        self._is_pdrd = True
        self._param = ParamHolder(object_param("pdrd"))
        return self

    # [feature] frontend:Object.as_cosserat
    def as_cosserat(self) -> "Object":
        """Switch the object to a Cosserat rod.

        The object must reference a Rod asset. A Cosserat rod keeps the
        strand's segments, and each segment additionally carries an
        orientation frame, so it resists shear, bending and twist where a
        plain rod has stretch and a position-only bending term. Swaps the
        parameter set to the Cosserat defaults: the rod keys, with stretch
        on ``young-mod`` and the usual contact and friction keys, plus the
        keys below (set with ``obj.param.set(key, value)``).

        - ``cosserat-shear`` (default 1000): resistance to a segment
          shearing away from its frame's axis.
        - ``cosserat-bend`` (default 10000): isotropic bending stiffness
          between neighboring frames, in the units of the rod key ``bend``:
          the flexural rigidity is this value times the linear density
          times (1 cm)^2, whatever the segment length.
        - ``cosserat-twist`` (default 10000): torsional stiffness between
          neighboring frames, in the same units.
        - ``cosserat-rest-twist`` (default 0): intrinsic rest twist rate in
          radians per unit length; the sign selects the handedness.
        - ``cosserat-fix-ends`` (default 0): 1 holds the frames of the first
          and last segment fixed. With a rest twist and pinned ends, the
          stored twist can buckle the rod into a helix instead of unwinding.
        - ``cosserat-end-twist-rate`` (default 0): rate in radians per second
          at which the held end frames turn, the two ends in opposite senses,
          like a cable whose clamps are turned against each other. Requires
          ``cosserat-fix-ends``.
        - ``cosserat-straight-rest`` (default 0): 1 takes a straight,
          untwisted rest state instead of the authored shape.

        The rest curvature and twist come from the authored shape, or from
        the bending reference when :meth:`set_bend_rest_vert` gives one, so a
        rod authored bent over a form can rest straight or in another shape
        and carry the pose's bend as strain. The stretch rest lengths stay the
        pose's either way.

        The stiffnesses are density normalized, like ``young-mod``, and
        resolution independent: refining a rod's segments leaves its
        rigidities unchanged. The rod
        key ``bend`` defaults to 0 here, since the frames carry the bending.
        A rod is never a static collider, so a Cosserat rod pinned at every
        vertex stays in the solve, held exactly, as an obstacle.

        Returns:
            Object: ``self``, to allow chaining with placement and
            velocity builders.

        Example:
            Pre-twist a rope and hold its end frames to set up a helical
            perversion::

                rope = scene.add("rope").as_cosserat()
                rope.param.set("cosserat-rest-twist", 10.0)
                rope.param.set("cosserat-fix-ends", 1.0)
        """
        if self.obj_type != "rod":
            raise ValueError(
                f"as_cosserat() requires a Rod asset; got {self.obj_type!r}"
            )
        self._is_cosserat = True
        self._param = ParamHolder(object_param("cosserat"))
        return self

    # [feature] frontend:Object.tilt
    def tilt(self, tilt) -> "Object":
        """Set a Cosserat rod's roll about its tangent, per vertex.

        One angle in radians per vertex, in this object's vertex order. Each
        segment's material frame is rolled by the mean of its two vertices'
        angles, so a varying tilt authors a twist profile along the rod,
        where ``cosserat-rest-twist`` is one uniform rate for the whole
        object. The scene decoder fills it from a COSSERAT object's ``tilt``.

        Args:
            tilt: array-like of per-vertex angles in radians.

        Returns:
            Object: ``self``, for chaining.

        Example:
            Author a rod whose frames turn half a revolution along it::

                rod = scene.add("rope").as_cosserat()
                rod.tilt(np.linspace(0.0, np.pi, len(rod.get("V"))))
        """
        if not self._is_cosserat:
            raise ValueError(
                "tilt() requires a Cosserat rod; call as_cosserat() first"
            )
        arr = np.ascontiguousarray(tilt, dtype=np.float32).reshape(-1)
        n_vert = len(self.get("V"))
        if len(arr) != n_vert:
            raise ValueError(
                f"tilt has {len(arr)} entries but the object has {n_vert} "
                "vertices; it takes exactly one roll angle per vertex"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("tilt contains non-finite angles")
        self._cosserat_tilt = arr
        return self

    # [feature] frontend:Object.report
    def report(self):
        """Report the object data.

        Example:
            Print a summary of an object after configuring it::

                obj = scene.add("sheet").at(0, 0.6, 0)
                obj.pin(obj.grab([-1, 0, -1]))
                obj.report()
        """
        print("transform:")
        print(self._transform)
        print("color:", self._color)
        print("velocity:", self._velocity)
        print("normalize:", self._normalize)
        self.update_static()
        if self.static:
            print("pin: static")
        else:
            print("pin:", sum([len(p.index) for p in self._pin]))

    # [feature] frontend:Object.bbox
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute the bounding box of the object.

        Returns:
            tuple[np.ndarray, np.ndarray]: The dimensions and center of the bounding box.

        Example:
            Read a sheet's size and center in world space::

                sheet = scene.add("sheet")
                size, center = sheet.bbox()
                print(size, center)
        """
        vert = self.get("V")
        if vert is None:
            raise ValueError("vertex does not exist")
        # apply_transform handles both the normalize and non-normalize
        # branches; passing identity to the bbox kernel just iterates
        # the already-transformed buffer.
        transformed = self.apply_transform(vert, False)
        v_in = np.ascontiguousarray(transformed, dtype=np.float64)
        M = np.eye(4, dtype=np.float64)
        size, center = _rust.scene_object_bbox(v_in, M)
        return (size, center)

    # [feature] frontend:Object.normalize
    def normalize(self) -> "Object":
        """Normalize the object so that it fits within a unit cube.

        Returns:
            Object: The normalized object.

        Example:
            Normalize a tetrahedral asset before scaling it into place::

                arm = scene.add("armadillo").normalize().scale(0.75)
                arm.at(0, 1, 0)
        """
        _rust.scene_validate_object_normalize(bool(self._normalize))
        self._bbox, self._center = self.bbox()
        self._normalize = True
        return self

    # [feature] frontend:Object.get
    def get(self, key: str) -> Optional[np.ndarray]:
        """Get an associated value of the object with respect to the key.

        Args:
            key (str): The key of the value.
        Returns:
            Optional[np.ndarray]: The value associated with the key.

        Example:
            Fetch the rest-pose vertices and face list of an asset::

                sheet = scene.add("sheet")
                V = sheet.get("V")
                F = sheet.get("F")
        """
        if key == "color":
            if self._color is not None:
                return np.array(self._color)
            else:
                if self.static:
                    return np.array(self._static_color)
                else:
                    return np.array(self._default_color)
        elif key == "Ind":
            if self._stitch is not None:
                return self._stitch[0]
            else:
                return None
        elif key == "W":
            if self._stitch is not None:
                return self._stitch[1]
            else:
                return None
        else:
            result = self._asset.fetch.get(self._name)
            if key in result:
                return result[key]
            else:
                return None

    # [feature] frontend:Object.vertex
    def vertex(self, translate: bool) -> np.ndarray:
        """Get the transformed vertices of the object.

        Args:
            translate (bool): Whether to translate the vertices.

        Returns:
            np.ndarray: The transformed vertices.

        Example:
            Read world-space vertex positions after ``.at`` has been set::

                sheet = scene.add("sheet").at(0, 0.6, 0)
                world_vert = sheet.vertex(True)
        """
        vert = self.get("V")
        if vert is None:
            raise ValueError("vertex does not exist")
        else:
            return self.apply_transform(vert, translate)

    # [feature] frontend:Object.grab
    def grab(self, direction: list[float], eps: float = 1e-3) -> list[int]:
        """Select vertices that are furthest along a specified direction.

        Args:
            direction (list[float]): The direction vector.
            eps (float, optional): Tolerance (in dot-product units) from the maximum. Defaults to 1e-3.

        Returns:
            list[int]: The indices of the selected vertices.

        Example:
            Pin the two top corners of a sheet to hang it::

                sheet = scene.add("sheet")
                sheet.pin(sheet.grab([-1, 1, 0]) + sheet.grab([1, 1, 0]))
        """
        vert = self.vertex(False)
        v = np.ascontiguousarray(vert, dtype=np.float64)
        d = [float(direction[0]), float(direction[1]), float(direction[2])]
        return [int(i) for i in _rust.scene_grab_indices(v, d, float(eps))]

    # [feature] frontend:Object.mat4x4
    def mat4x4(self, matrix: np.ndarray) -> "Object":
        """Set the full 4x4 transformation matrix directly.

        Replaces the current transform entirely.  The matrix is applied as::

            world_pos = matrix[:3,:3] @ local_pos + matrix[:3,3]

        Args:
            matrix (np.ndarray): A 4x4 transformation matrix.

        Returns:
            Object: The object with the updated transform.

        Example:
            Apply a pre-computed transform imported from Blender::

                import numpy as np
                M = np.eye(4)
                M[:3, 3] = [0, 0.6, 0]
                scene.add("sheet").mat4x4(M)
        """
        self._transform = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
        return self

    # [feature] frontend:Object.transform_matrix
    @property
    def transform_matrix(self) -> np.ndarray:
        """Get the current 4x4 transformation matrix.

        Example:
            Inspect the composed translation, rotation, and scale::

                obj = scene.add("sheet").at(0, 0.6, 0)
                print(obj.transform_matrix)
        """
        return self._transform

    # [feature] frontend:Object.at
    def at(self, x: float, y: float, z: float) -> "Object":
        """Set the translation component of the transform.

        Args:
            x (float): The x-coordinate.
            y (float): The y-coordinate.
            z (float): The z-coordinate.

        Returns:
            Object: The object with the updated position.

        Example:
            Drop a sheet 0.6 units above the origin::

                scene.add("sheet").at(0, 0.6, 0)
        """
        self._transform[:3, 3] = [x, y, z]
        return self

    # [feature] frontend:Object.jitter
    def jitter(self, r: float = 1e-2) -> "Object":
        """Add random jitter to the translation.

        Args:
            r (float, optional): The jitter magnitude.

        Returns:
            Object: The object with the jittered position.

        Example:
            Break symmetry for a falling armadillo on a trampoline::

                scene.add("armadillo").at(0, 1, 0).jitter().velocity(0, -5, 0)
        """
        self._transform[0, 3] += r * np.random.random()
        self._transform[1, 3] += r * np.random.random()
        self._transform[2, 3] += r * np.random.random()
        return self

    # [feature] frontend:Object.scale
    def scale(self, _scale: float) -> "Object":
        """Apply uniform scale to the transform.

        Args:
            _scale (float): The scale factor.

        Returns:
            Object: The object with the updated scale.

        Example:
            Shrink an armadillo to 0.75 of its original size::

                scene.add("armadillo").scale(0.75).at(0, 1, 0)
        """
        M = np.ascontiguousarray(self._transform, dtype=np.float64)
        self._transform = _rust.scene_mat4_apply_scale(M, float(_scale))
        return self

    # [feature] frontend:Object.rotate
    def rotate(self, angle: float, axis: str) -> "Object":
        """Apply rotation around a specified axis to the transform.

        Args:
            angle (float): The rotation angle in degrees.
            axis (str): The rotation axis ('x', 'y', or 'z').

        Returns:
            Object: The object with the updated rotation.

        Example:
            Stand a sheet upright by rotating 90 degrees around x::

                scene.add("sheet").rotate(90, "x").at(0, 0.5, 0)
        """
        a = _rust.scene_validate_object_rotate_axis(axis)
        M = np.ascontiguousarray(self._transform, dtype=np.float64)
        self._transform = _rust.scene_mat4_apply_rotate(M, float(angle), a)
        return self

    # [feature] frontend:Object.move
    def move(
        self, delta, t_start: float = 0.0, t_end: float = 1.0
    ) -> "Object":
        """Animate the static object by a translational delta over time.

        Args:
            delta: [dx, dy, dz] translation delta in world space.
            t_start (float): Start time in seconds.
            t_end (float): End time in seconds.

        Returns:
            Object: The object with the animation added.

        Example:
            Slide a static (fully pinned) collider along +x between t=0 and t=2::

                scene.add("sphere").at(-1, 0, 0).pin()
                scene.select("sphere").move([2, 0, 0], t_start=0.0, t_end=2.0)
        """
        delta = np.asarray(delta, dtype=np.float64)
        _rust.scene_validate_time_window(float(t_start), float(t_end))
        self._ensure_transform_animation()
        anim = self._transform_animation
        if len(anim.times) > 1:
            _rust.scene_validate_collider_time(float(anim.times[-1]), float(t_start))
        start_trans = anim.translations[-1].copy()
        start_quat = anim.quaternions[-1].copy()
        start_scale = anim.scales[-1].copy()
        self._append_transform_keyframe(
            anim, t_start, t_end,
            start_trans + delta, start_quat.copy(), start_scale.copy(),
        )
        return self

    # [feature] frontend:Object.animate_rotate
    def animate_rotate(
        self,
        axis,
        angle: float,
        center=None,
        t_start: float = 0.0,
        t_end: float = 1.0,
    ) -> "Object":
        """Animate the static object by rotating around an axis over time.

        Args:
            axis: [ax, ay, az] rotation axis (will be normalized).
            angle (float): Rotation angle in degrees.
            center: Center of rotation [cx, cy, cz]. Defaults to object centroid.
            t_start (float): Start time in seconds.
            t_end (float): End time in seconds.

        Returns:
            Object: The object with the animation added.

        Example:
            Rotate a pinned static collider 180 degrees around y over 2 seconds::

                roller = scene.add("cylinder").at(0, 0.5, 0).pin()
                scene.select("cylinder").animate_rotate(
                    [0, 1, 0], 180.0, t_start=0.0, t_end=2.0,
                )
        """
        axis = np.asarray(axis, dtype=np.float64)
        _rust.scene_validate_time_window(float(t_start), float(t_end))
        self._ensure_transform_animation()
        anim = self._transform_animation
        if len(anim.times) > 1:
            _rust.scene_validate_collider_time(float(anim.times[-1]), float(t_start))
        start_trans = anim.translations[-1].copy()
        start_quat = anim.quaternions[-1].copy()
        start_scale = anim.scales[-1].copy()
        if center is None:
            center = np.mean(
                _apply_transform_to_verts(anim.local_vert, start_trans, start_quat, start_scale),
                axis=0,
            )
        else:
            center = np.asarray(center, dtype=np.float64)
        rot_quat = _axis_angle_to_quat(axis, angle)
        R = _quat_to_mat3(rot_quat)
        new_trans = center + R @ (start_trans - center)
        new_quat = _quat_multiply(rot_quat, start_quat)
        self._append_transform_keyframe(
            anim, t_start, t_end,
            new_trans, new_quat, start_scale.copy(),
        )
        return self

    def _append_transform_keyframe(
        self, anim, t_start, t_end, new_trans, new_quat, new_scale
    ):
        """Append a transform keyframe, gap-filling the timeline if needed.

        When the last existing keyframe sits before ``t_start``, a holding
        keyframe carrying the current transform is inserted at ``t_start``
        so the new motion starts cleanly. The final keyframe at ``t_end``
        carries the supplied translation, rotation, and scale. Each appended
        array is a fresh copy so later callers cannot mutate shared state.
        """
        start_trans = anim.translations[-1].copy()
        start_quat = anim.quaternions[-1].copy()
        start_scale = anim.scales[-1].copy()
        if anim.times[-1] < t_start:
            anim.times.append(t_start)
            anim.translations.append(start_trans.copy())
            anim.quaternions.append(start_quat.copy())
            anim.scales.append(start_scale.copy())
        anim.times.append(t_end)
        anim.translations.append(new_trans)
        anim.quaternions.append(new_quat)
        anim.scales.append(new_scale)

    def _ensure_transform_animation(self):
        """Initialize TransformAnimation from current transform if not already set."""
        if self._transform_animation is not None:
            return
        vert = self.get("V")
        if vert is None:
            raise ValueError("Object has no vertices; cannot create transform animation")
        # When the object is normalized, the built static geometry is
        # M @ ((v - center) / max(bbox)) (see apply_transform). The
        # animation only folds the decomposed T*R*S of self._transform, so
        # bake the same normalize pre-step into local_vert here; otherwise
        # evaluate(0) would omit the centering/scaling and the animated
        # slice would teleport away from the static base at the first frame.
        # This is a no-op for the common non-normalized path.
        if self._normalize:
            center = np.asarray(self._center, dtype=np.float64)
            bbox_max = np.max(np.asarray(self._bbox, dtype=np.float64))
            local = (np.asarray(vert, dtype=np.float64) - center) / bbox_max
        else:
            local = vert
        translation, quat, scale = _rust.scene_decompose_trs(
            np.ascontiguousarray(self._transform, dtype=np.float64)
        )
        self._transform_animation = TransformAnimation(
            local_vert=local.copy(),
            times=[0.0],
            translations=[translation],
            quaternions=[quat],
            scales=[scale],
        )

    # [feature] frontend:Object.max
    def max(self, dim: str) -> float:
        """Get the maximum coordinate value along a specified dimension.

        Args:
            dim (str): The dimension to get the maximum value along, either "x", "y", or "z".

        Returns:
            float: The maximum coordinate value.

        Example:
            Check that a sheet sits above y=0::

                sheet = scene.add("sheet").at(0, 0.6, 0)
                assert sheet.min("y") >= 0
                print(sheet.max("y"))
        """
        ax = {"x": 0, "y": 1, "z": 2}[dim]
        v = np.ascontiguousarray(self.vertex(True), dtype=np.float64)
        _, hi = _rust.scene_axis_min_max(v, ax)
        return float(hi)

    # [feature] frontend:Object.min
    def min(self, dim: str) -> float:
        """Get the minimum coordinate value along a specified dimension.

        Args:
            dim (str): The dimension to get the minimum value along, either "x", "y", or "z".

        Returns:
            float: The minimum coordinate value.

        Example:
            Lift an object so its lowest point sits at y=0::

                obj = scene.add("armadillo")
                obj.at(0, -obj.min("y"), 0)
        """
        ax = {"x": 0, "y": 1, "z": 2}[dim]
        v = np.ascontiguousarray(self.vertex(True), dtype=np.float64)
        lo, _ = _rust.scene_axis_min_max(v, ax)
        return float(lo)

    # [feature] frontend:Object.apply_transform
    def apply_transform(self, x: np.ndarray, translate: bool) -> np.ndarray:
        """Apply the object's transformation to a set of vertices.

        Args:
            x (np.ndarray): The vertices to transform (N, 3).
            translate (bool): Whether to include the translation component.

        Returns:
            np.ndarray: The transformed vertices (N, 3).

        Example:
            Manually map a batch of points through the object's current transform::

                obj = scene.add("sheet").at(0, 0.6, 0)
                world_pts = obj.apply_transform(obj.get("V"), True)
        """
        if len(x.shape) == 1:
            raise Exception("vertex should be 2D array")
        v_in = np.ascontiguousarray(x, dtype=np.float64)
        M = np.ascontiguousarray(self._transform, dtype=np.float64)
        if self._normalize:
            bbox = np.ascontiguousarray(self._bbox, dtype=np.float64)
            center = np.ascontiguousarray(self._center, dtype=np.float64)
            return _rust.scene_apply_transform_batch(
                v_in, M, bool(translate), bbox, center,
            )
        return _rust.scene_apply_transform_batch(v_in, M, bool(translate))

    # [feature] frontend:Object.static_color
    def static_color(self, red: float, green: float, blue: float) -> "Object":
        """Set the static color of the object.

        Args:
            red (float): The red component.
            green (float): The green component.
            blue (float): The blue component.

        Returns:
            Object: The object with the updated static color.

        Example:
            Tint a fully pinned collider a light gray::

                scene.add("sphere").pin()
                scene.select("sphere").static_color(0.75, 0.75, 0.75)
        """
        self._static_color = [red, green, blue]
        return self

    # [feature] frontend:Object.default_color
    def default_color(self, red: float, green: float, blue: float) -> "Object":
        """Set the default color of the object.

        Args:
            red (float): The red component.
            green (float): The green component.
            blue (float): The blue component.

        Returns:
            Object: The object with the updated default color.

        Example:
            Override the auto-assigned hue for a dynamic object::

                scene.add("sheet").default_color(1.0, 0.85, 0.0)
        """
        self._default_color = [red, green, blue]
        return self

    # [feature] frontend:Object.color
    def color(self, red: float, green: float, blue: float) -> "Object":
        """Set the color of the object.

        Args:
            red (float): The red component.
            green (float): The green component.
            blue (float): The blue component.

        Returns:
            Object: The object with the updated color.

        Example:
            Color a falling armadillo light gray::

                scene.add("armadillo").color(0.75, 0.75, 0.75)
        """
        self._color = [red, green, blue]
        return self

    # [feature] frontend:Object.vert_color
    def vert_color(self, color: np.ndarray) -> "Object":
        """Set the vertex colors of the object.

        Args:
            color (np.ndarray): The vertex colors.

        Returns:
            Object: The object with the updated vertex colors.

        Example:
            Paint each vertex of a sheet with its own RGB::

                import numpy as np
                sheet = scene.add("sheet")
                n = len(sheet.get("V"))
                sheet.vert_color(np.random.rand(n, 3))
        """
        self._color = color
        return self

    # [feature] frontend:Object.direction_color
    def direction_color(self, x: float, y: float, z: float) -> "Object":
        """Set the color along the direction of the object.

        Args:
            x (float): The x-component of the direction.
            y (float): The y-component of the direction.
            z (float): The z-component of the direction.

        Returns:
            Object: The object with the updated color.

        Example:
            Shade a cylinder along its long axis::

                scene.add("cylinder").direction_color(1, 0, 0)
        """
        vertex = self.vertex(False)
        color = _rust.scene_direction_color(
            np.ascontiguousarray(vertex, dtype=np.float64),
            [float(x), float(y), float(z)],
        )
        return self.vert_color(color)

    # [feature] frontend:Object.cylinder_color
    def cylinder_color(
        self, center: list[float], direction: list[float], up: list[float]
    ) -> "Object":
        """Set the color along the cylinder direction.

        Args:
            center (list[float]): The center of the cylinder.
            direction (list[float]): The direction of the cylinder.
            up (list[float]): The up vector of the cylinder.

        Returns:
            Object: The object with the updated color.

        Example:
            Apply a cylinder gradient used in the twist demo::

                obj = scene.add("cylinder").cylinder_color(
                    [0, 0, 0], [1, 0, 0], [0, 1, 0],
                )
        """
        vertex = self.vertex(False)
        color = _rust.scene_cylinder_color(
            np.ascontiguousarray(vertex, dtype=np.float64),
            [float(center[0]), float(center[1]), float(center[2])],
            [float(direction[0]), float(direction[1]), float(direction[2])],
            [float(up[0]), float(up[1]), float(up[2])],
        )
        return self.vert_color(color)

    # [feature] frontend:Object.dyn_color
    def dyn_color(self, color: str, intensity: float = 0.75) -> "Object":
        """Set the dynamic color of the object.

        Args:
            color (str): The dynamic color type. Currently only ``"area"`` is supported.
            intensity (float, optional): Blend intensity of the dynamic color. Defaults to 0.75.

        Returns:
            Object: The object with the updated dynamic color.

        Example:
            Highlight stretched triangles on a trampoline sheet::

                scene.add("sheet").dyn_color("area", 1.0)
        """
        if not _rust.scene_is_supported_dyn_color(color):
            raise Exception("invalid color type")
        self._dyn_color = EnumColor.AREA
        self._dyn_intensity = intensity
        return self

    # [feature] frontend:Object.invisible
    def invisible(self, hidden: bool = True) -> "Object":
        """Take the object out of the picture without taking it out of the scene.

        The object keeps its full role in the simulation: it is built,
        assembled, collided against, and written to the solver just like a
        drawn one. Only the drawing changes. Its triangles, rod segments, pin
        markers, and stitch lines are dropped from the JupyterLab preview
        (:meth:`FixedScene.preview`, ``session.preview()``,
        ``session.animate()``) and from the images ``session.export`` renders
        into ``frame.mp4``, and its vertices are left out of the auto-framed
        camera's fit. Exported ``.ply`` / ``.obj`` meshes still carry the full
        geometry.

        Use it for an obstacle or container that would otherwise sit between
        the camera and what you want to watch.

        Args:
            hidden (bool, optional): True to hide the object, False to draw it
                again. Defaults to True.

        Returns:
            Object: The object, for chaining.

        Example:
            Drop grains into a box and watch them through its walls::

                scene.add("box").pin().invisible()
                scene.add("grains").at(0, 1, 0)
                scene.build().preview()
        """
        self._visible = not hidden
        return self

    # [feature] frontend:Object.group
    def group(self, label: str) -> "Object":
        """Put the object in a named group.

        A group matters to two things. One is the
        ``allow-inter-group-intersection`` parameter: an object that sets it
        passes through every object in a DIFFERENT group (no contact force, no
        line-search stop, no intersection report), while objects of one group
        still collide with each other. The other is which force-field sources
        reach the object: a source given ``groups=[...]``
        (``scene.force_field.add`` or ``scene.force_field.script``) reaches
        only the objects in those groups.
        Objects never given a group share one default group. A static collider
        that becomes a collision mesh counts as another group from every
        object, whatever label it was given. The Blender add-on puts each
        object in its add-on group.

        Args:
            label (str): The group's name. Objects given the same label are in
                the same group.

        Returns:
            Object: The object, for chaining.

        Example:
            Let a garment pass through the body while its own layers collide::

                scene.add("shirt").group("garments").param.set(
                    "allow-inter-group-intersection", 1.0)
                scene.add("jacket").group("garments")
                scene.add("body").group("character").pin()
        """
        if not isinstance(label, str):
            raise TypeError(
                f"group label must be a str, got {type(label).__name__}"
            )
        self._group_label = label
        return self

    # [feature] frontend:Object.velocity
    def velocity(self, u: float, v: float, w: float, t: float = 0.0) -> "Object":
        """Set the velocity of the object.

        Args:
            u (float): The velocity in the x-direction.
            v (float): The velocity in the y-direction.
            w (float): The velocity in the z-direction.
            t (float): Time in seconds. 0.0 sets initial velocity; >0 adds a timed override.

        Returns:
            Object: The object with the updated velocity.

        Example:
            Give an armadillo a downward initial velocity of 5 m/s::

                scene.add("armadillo").at(0, 1, 0).velocity(0, -5, 0)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        replace, vel = _rust.scene_classify_velocity_entry(
            float(u), float(v), float(w), float(t)
        )
        if replace:
            self._velocity = np.array(list(vel))
        else:
            self._velocity_schedule.append((t, list(vel)))
        return self

    # [feature] frontend:Object.angular_velocity
    def angular_velocity(self, wx: float, wy: float, wz: float) -> "Object":
        """Set an initial angular velocity (radians per second) about
        the object's centroid.

        At scene-build time the angular velocity is baked into the
        per-vertex initial velocities as ``ω × (x̄ − c̄)``, on top of
        any linear velocity set via :meth:`velocity`. Primary use case
        is PDRD bodies that should start spinning; works for any
        dynamic object's surface vertices.

        Args:
            wx, wy, wz: Components of the angular velocity vector
                (rad/s), giving rotation about the object's centroid
                following the right-hand rule.

        Returns:
            Object: The object with the updated angular velocity.

        Example:
            A cube spinning at 1 rad/s about the y-axis::

                scene.add("cube").as_pdrd().angular_velocity(0, 1, 0)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._angular_velocity = [float(wx), float(wy), float(wz)]
        return self

    # [feature] frontend:Object.hinge
    def hinge(self, pca_axis: int = 2) -> "Object":
        """Pin a PDRD body as a hinge about one of its principal axes.

        Filters the body's reduced rigid DOF so its position is fixed
        and its rotation is restricted to a single axle, a hinge / pin
        joint. The axle is one of the three principal axes (PCA axes) of
        the body's rest shape, selected by ``pca_axis`` (like Blender's
        torque-axis dropdown), and passes through the body centroid.

        This is the building block for gears: hinge each gear to its
        axle and let tooth contact transmit the torque (no explicit
        gear-ratio constraint is needed).

        Args:
            pca_axis: Which principal axis is the free rotation axle,
                ``0``, ``1`` or ``2``, ordered by descending rest-shape
                variance (``0`` = largest extent, ``2`` = smallest). A
                flat gear or disk spins about its smallest-extent axis,
                so ``pca_axis=2`` is the usual choice (the default).

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object is not a PDRD body, or ``pca_axis``
                is not in ``{0, 1, 2}``.

        Example:
            A gear hinged about its thin axis, given an initial spin::

                gear = scene.add("gear").as_pdrd().hinge(2)
                gear.angular_velocity(0, 0, 6.28)
        """
        if not self._is_pdrd:
            raise ValueError("hinge() requires a PDRD body; call as_pdrd() first")
        if pca_axis not in (0, 1, 2):
            raise ValueError(f"hinge() pca_axis must be 0, 1 or 2; got {pca_axis!r}")
        self._joint = ("hinge", int(pca_axis))
        return self

    # [feature] frontend:Object.lock_translation
    def lock_translation(self, x: float = 1.0, y: float = 0.0, z: float = 0.0) -> "Object":
        """Constrain this object's center of mass to a fixed world-space line.

        The solver restricts the object's mass-weighted center of mass to
        the line through its initial position along ``(x, y, z)``, in
        world space. Rotation and deformation stay free; only the COM's
        motion transverse to the axis is removed. Works for any dynamic
        object type (SOLID, SHELL, ROD, PDRD, SAND).

        There is no separate "unlock" call: an object that never calls
        this stays free (the disabled state), matching a zero vector in
        the exported ``translation_lock.bin`` table.

        This and :meth:`lock_all_translations` are the two spellings of
        Lock Translation and the last call wins: setting an axis here
        clears the all-axes flag, so the object holds exactly one of an
        axis and the flag at any time.

        Args:
            x, y, z: World-space direction of the allowed line of motion.
                Must be finite and non-zero; normalized internally (only
                the direction matters, not the magnitude).

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object is static, or the axis is not
                finite or is the zero vector.

        Example:
            Let a bead slide only along world Y::

                scene.add("bead").as_pdrd().lock_translation(0, 1, 0)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        axis = np.array([float(x), float(y), float(z)], dtype=np.float64)
        if not np.all(np.isfinite(axis)):
            raise ValueError(
                f"lock_translation() axis must be finite; got {(x, y, z)!r}"
            )
        norm = float(np.linalg.norm(axis))
        if norm <= 0.0:
            raise ValueError("lock_translation() axis must be non-zero")
        self._translation_lock = axis / norm
        self._translation_lock_all = False
        return self

    # [feature] frontend:Object.lock_all_translations
    def lock_all_translations(self) -> "Object":
        """Pin this object's center of mass to a fixed world-space point.

        The solver holds the object's mass-weighted center of mass at
        its initial position, removing all three translational degrees
        of freedom. Rotation and deformation stay free, and this
        coexists independently with the Lock Rotation family. Works for
        any dynamic object type (SOLID, SHELL, ROD, PDRD, SAND).

        This takes no axis because there is no direction to give: every
        direction is locked. It is a separate method rather than a mode
        argument on :meth:`lock_translation` so that the finite and
        non-zero axis validation there always runs on a real axis,
        instead of being skipped for a mode that carries none.

        This and :meth:`lock_translation` are the two spellings of Lock
        Translation and the last call wins: enabling all axes here
        clears any axis already set, so the exported record has one
        canonical spelling (a zero axis row beside the all-axes mode).

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object is static.

        Example:
            Hold a hanging lantern's center of mass in place while it
            swings and deforms freely::

                scene.add("lantern").lock_all_translations()
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._translation_lock_all = True
        self._translation_lock = None
        return self

    # [feature] frontend:Object.lock_rotation
    def lock_rotation(self, x: float = 1.0, y: float = 0.0, z: float = 0.0) -> "Object":
        """Restrict this object's rigid rotation to a fixed world-space axis.

        The solver restricts the object's mass-weighted best-fit rigid
        rotation to rotation about ``(x, y, z)``, in world space, only;
        the two transverse rotational degrees of freedom are removed.
        Translation and deformation stay free, and this coexists
        independently with :meth:`lock_translation`: enabling one has no
        effect on the other. Works for any dynamic object type (SOLID,
        SHELL, ROD, PDRD, SAND).

        There is no separate "unlock" call: an object that never calls
        this stays free (the disabled state), matching a zero vector in
        the exported ``rotation_lock.bin`` table.

        This and :meth:`lock_all_rotations` are the two spellings of
        Lock Rotation and the last call wins: setting an axis here
        clears the all-axes flag, so the object holds exactly one of an
        axis and the flag at any time.

        Args:
            x, y, z: World-space direction of the allowed rotation axis.
                Must be finite and non-zero; normalized internally (only
                the direction matters, not the magnitude).

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object is static, or the axis is not
                finite or is the zero vector.

        Example:
            Let a plank rotate only about world Y, while translating and
            deforming freely::

                scene.add("plank").lock_rotation(0, 1, 0)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        axis = np.array([float(x), float(y), float(z)], dtype=np.float64)
        if not np.all(np.isfinite(axis)):
            raise ValueError(
                f"lock_rotation() axis must be finite; got {(x, y, z)!r}"
            )
        norm = float(np.linalg.norm(axis))
        if norm <= 0.0:
            raise ValueError("lock_rotation() axis must be non-zero")
        self._rotation_lock = axis / norm
        self._rotation_lock_all = False
        return self

    # [feature] frontend:Object.lock_all_rotations
    def lock_all_rotations(self) -> "Object":
        """Forbid this object's rigid rotation about every world axis.

        The solver removes all three rotational degrees of freedom from
        the object's mass-weighted best-fit rigid rotation, so it keeps
        its orientation. Translation and deformation stay free, and this
        coexists independently with the Lock Translation family. Works
        for any dynamic object type (SOLID, SHELL, ROD, PDRD, SAND).

        This takes no axis because there is no direction to give: every
        direction is locked. It is a separate method rather than a mode
        argument on :meth:`lock_rotation` so that the finite and
        non-zero axis validation there always runs on a real axis,
        instead of being skipped for a mode that carries none.

        This and :meth:`lock_rotation` are the two spellings of Lock
        Rotation and the last call wins: enabling all axes here clears
        any axis already set and resets the whitelist/blacklist mode
        of :meth:`lock_rotation_prohibit_axis`, which has no axis left
        to modify. The exported record then has one canonical spelling
        (a zero axis row beside the all-axes mode).

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object is static.

        Example:
            Let a sign board sway on its chains without ever turning to
            face away from the street::

                scene.add("sign").lock_all_rotations()
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._rotation_lock_all = True
        self._rotation_lock = None
        self._rotation_lock_prohibit_axis = False
        return self

    # [feature] frontend:Object.lock_rotation_prohibit_axis
    def lock_rotation_prohibit_axis(self, prohibit: bool = True) -> "Object":
        """Flip Lock Rotation between an allow-only axis and a forbidden one.

        Only meaningful after :meth:`lock_rotation` has set a rotation-lock
        axis on this object. With ``prohibit=False`` (the mode
        :meth:`lock_rotation` itself establishes), the axis is a
        whitelist: rotation about it is the object's only rotational
        freedom. With ``prohibit=True``, the axis becomes a blacklist:
        rotation about it is forbidden instead, and the whole
        perpendicular rotation plane stays free. Deformation and
        translation stay free either way, and this coexists independently
        with :meth:`lock_translation`.

        Args:
            prohibit: True to forbid rotation about the locked axis
                instead of restricting rotation to it.

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if the object holds no rotation-lock axis, either
                because :meth:`lock_rotation` has not been called on it
                yet or because :meth:`lock_all_rotations` is in effect;
                there is no axis for the mode to modify in either case.

        Example:
            Forbid a wheel from spinning about its own drive axle while
            leaving it free to tip and roll about every other axis::

                scene.add("wheel").lock_rotation(0, 0, 1).lock_rotation_prohibit_axis(True)
        """
        if self._rotation_lock is None:
            raise ValueError(
                "lock_rotation_prohibit_axis() requires lock_rotation() to "
                "be called first; the object has no rotation-lock axis set"
            )
        self._rotation_lock_prohibit_axis = bool(prohibit)
        return self

    # [feature] frontend:Object.lock_group
    def lock_group(self, name: str) -> "Object":
        """Lock this object together with every object of the same group.

        Lock Translation and Lock Rotation normally constrain each object's
        own center of mass and its own best-fit rigid rotation. Objects that
        share a group name are constrained as one body instead: the lock acts
        on the combined center of mass and the combined mass-weighted best-fit
        rotation of all their vertices, so each member can still move and turn
        relative to the others. Every member must state the same Lock
        Translation and Lock Rotation settings, since the group carries one
        lock.

        Args:
            name: the group's name; objects with equal names form one group.

        Returns:
            Object: ``self``, for chaining.

        Raises:
            ValueError: if ``name`` is empty, or (at build time) if the members
                of a group state different lock settings.

        Example:
            Hold the yarns of a woven sheet against turning about the vertical
            axis as one sheet, while each yarn stays free to slide and twist::

                for yarn in yarns:
                    yarn.lock_rotation(0, 1, 0).lock_rotation_prohibit_axis(True)
                    yarn.lock_group("sheet")
        """
        if not isinstance(name, str) or not name:
            raise ValueError("lock_group() takes a non-empty group name")
        self._lock_group = name
        return self

    # [feature] frontend:Object.velocity_schedule
    def velocity_schedule(self, schedule: list) -> "Object":
        """Set a list of (time, [vx, vy, vz]) velocity overrides.

        Each entry is routed exactly like :meth:`velocity`: an entry at
        ``t <= 0`` sets the initial velocity (``self._velocity``), while
        ``t > 0`` entries are timed overrides. The object must not be static.

        Example:
            Give an initial downward kick, then stop the object a second later::

                obj = scene.add("armadillo").at(0, 1, 0)
                obj.velocity_schedule([
                    (0.0, [0, -5, 0]),
                    (1.0, [0, 0, 0]),
                ])
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._velocity_schedule = []
        for t, vel in schedule:
            replace, vel = _rust.scene_classify_velocity_entry(
                float(vel[0]), float(vel[1]), float(vel[2]), float(t)
            )
            if replace:
                self._velocity = np.array(list(vel))
            else:
                self._velocity_schedule.append((t, list(vel)))
        return self

    # [feature] frontend:Object.angular_velocity_pca
    def angular_velocity_pca(
        self, pca_index: int, speed: float, t: float = 0.0
    ) -> "Object":
        """Add a principal-axis angular velocity overwrite keyframe.

        Unlike :meth:`angular_velocity` (which bakes a single free-vector spin
        at t=0), this spins the body about one of its **principal axes**, and
        the axis is resolved dynamically in the solver from the body's live
        geometry at the keyframe time, so it tracks the simulated (rotated or
        deformed) pose. Applies to solid, shell, and PDRD objects.

        Args:
            pca_index: Principal axis to spin about, 0 = largest extent,
                1 = medium, 2 = thinnest (same convention as :meth:`hinge`).
            speed: Signed angular speed in radians per second (right-hand rule
                about the canonically-oriented axis).
            t: Time in seconds at which the spin is applied (0.0 = at start).

        Returns:
            Object: The object with the angular keyframe appended.

        Example:
            Spin a gear up about its thinnest axis at t = 0.5 s::

                scene.add("gear").as_pdrd().angular_velocity_pca(2, 6.28, t=0.5)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        if int(pca_index) not in (0, 1, 2):
            raise ValueError(f"pca_index must be 0, 1, or 2 (got {pca_index})")
        self._angular_velocity_schedule_pca.append(
            (float(t), int(pca_index), float(speed))
        )
        return self

    # [feature] frontend:Object.angular_velocity_schedule_pca
    def angular_velocity_schedule_pca(self, schedule: list) -> "Object":
        """Set the list of principal-axis angular velocity overwrite keyframes.

        Replaces the current schedule with ``schedule``, a list of
        ``(time, pca_index, speed_rad_per_s)`` entries (see
        :meth:`angular_velocity_pca` for the axis convention). The object must
        not be static.

        Example:
            Spin up at 1 s, reverse at 2 s::

                obj.angular_velocity_schedule_pca([
                    (1.0, 2, 6.28),
                    (2.0, 2, -6.28),
                ])
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._angular_velocity_schedule_pca = []
        for t, pca_index, speed in schedule:
            if int(pca_index) not in (0, 1, 2):
                raise ValueError(f"pca_index must be 0, 1, or 2 (got {pca_index})")
            self._angular_velocity_schedule_pca.append(
                (float(t), int(pca_index), float(speed))
            )
        return self

    # [feature] frontend:Object.angular_velocity_world
    def angular_velocity_world(
        self, wx: float, wy: float, wz: float, t: float = 0.0
    ) -> "Object":
        """Add a fixed world-axis angular velocity overwrite keyframe.

        Unlike :meth:`angular_velocity_pca` (whose axis tracks the body), the
        spin axis here is a fixed world-space direction: ``(wx, wy, wz)`` is
        the full angular velocity vector (rad/s), its direction the axle and
        its magnitude the speed. Applies to solid, shell, and PDRD objects.

        Args:
            wx, wy, wz: World-space angular velocity components (rad/s).
            t: Time in seconds at which the spin is applied.

        Returns:
            Object: The object with the angular keyframe appended.

        Example:
            Spin about the world Y axis at 2pi rad/s starting at t = 0.5 s::

                obj.angular_velocity_world(0.0, 6.28, 0.0, t=0.5)
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._angular_velocity_schedule_world.append(
            (float(t), [float(wx), float(wy), float(wz)])
        )
        return self

    # [feature] frontend:Object.angular_velocity_schedule_world
    def angular_velocity_schedule_world(self, schedule: list) -> "Object":
        """Set the list of fixed world-axis angular overwrite keyframes.

        Replaces the current schedule with ``schedule``, a list of
        ``(time, [wx, wy, wz])`` entries (see :meth:`angular_velocity_world`).
        """
        _rust.scene_validate_object_not_static(bool(self.static))
        self._angular_velocity_schedule_world = []
        for t, vec in schedule:
            self._angular_velocity_schedule_world.append(
                (float(t), [float(vec[0]), float(vec[1]), float(vec[2])])
            )
        return self

    # [feature] frontend:Object.collision_windows
    def collision_windows(self, windows: list) -> "Object":
        """Set collision active time windows: list of (t_start, t_end) pairs.

        Example:
            Enable contact only during t in [0.2, 1.0] and [2.0, 3.0]::

                scene.add("sheet").collision_windows([(0.2, 1.0), (2.0, 3.0)])
        """
        self._collision_windows = windows
        return self

    # [feature] frontend:Object.update_static
    def update_static(self, stitched: bool = False):
        """Recompute whether the object is static.

        When every vertex is pinned and no pin carries operations, a pull
        strength, or an unpin time, the object is treated as static. The
        result is cached on ``self._static``.

        Args:
            stitched (bool, optional): True when a cross-stitch of the scene
                names this object (:meth:`Scene.cross_stitch`). Such an
                object is never static. A static object becomes a
                contact-only collision mesh outside the solved vertices, and
                a stitch can join only solved vertices, so a fully pinned
                object with no operations stays solved instead, every vertex
                held at rest by its pins. :meth:`Scene.build` passes this.
                Defaults to False.

        Example:
            Typically invoked internally by :meth:`Scene.build` after pins
            are finalized, but can be called directly to refresh the cached
            flag after editing pin data in place::

                obj = scene.select("sheet")
                obj.pin()
                obj.update_static()
                assert obj.static
        """
        if stitched:
            self._static = False
            return

        if not self._pin:
            self._static = False
            return

        for p in self._pin:
            if len(p.operations) > 0 or p.pull_strength or p.unpin_time is not None:
                self._static = False
                return

        vert = self.get("V")
        if vert is None:
            self._static = False
            return

        # ONLY A SURFACE CAN BE A COLLISION MESH. The static pool holds
        # triangles, and every contact, CCD and intersection pass that reaches
        # it walks faces and their edges and vertices, so a rod or a point set
        # has nothing to contribute there: built as static it would leave the
        # scene, and every other object would pass through where it stands.
        # A faceless object therefore stays solved however it is pinned, every
        # vertex held exactly by its fix pins, which is what a cross-stitch
        # endpoint does above. A fully pinned rod is then a prescribed obstacle
        # in the solved namespace, where the pair filter admits a contact pair
        # whenever either side is free.
        if self.get("F") is None:
            self._static = False
            return

        self._static = _rust.scene_all_vertices_pinned(
            int(len(vert)),
            [list(p.index) for p in self._pin],
        )

    # [feature] frontend:Object.pin
    def pin(self, ind: Optional[list[int]] = None,
            allow_intersection: bool = False) -> PinHolder:
        """Set specified vertices as pinned.

        A surface object (triangles or tetrahedra) with every vertex pinned
        is a *static collider*: its motion is prescribed, not simulated. A
        rod or a point set pinned whole stays in the solve, every vertex held
        exactly, and other objects collide with it the same way. Use the returned
        :class:`PinHolder` to animate it via
        :meth:`PinHolder.move_by`, :meth:`PinHolder.move_to`, or
        :meth:`PinHolder.transform_keyframes`.

        Args:
            ind (Optional[list[int]], optional): The indices of the vertices to pin.
            If None, all vertices are pinned. Defaults to None.
            allow_intersection (bool, optional): Let the elements this pin
            FULLY covers pass through whatever they meet: such a pair gets no
            contact force, is not held apart by the line search, and is not
            reported as an intersection. An element qualifies only when every
            one of its vertices is pinned and every pin covering those
            vertices set this, so a partially pinned band still collides. Use
            it for a pinned region whose prescribed placement overlaps other
            geometry, such as a garment band captured from a rig-deformed
            pose. Defaults to False.

        Returns:
            PinHolder: The pin holder.

        Example:
            Static sphere that slides across the scene::

                (scene.add("sphere")
                      .at(-1, 0, 0)
                      .pin()
                      .move_by([8, 0, 0], t_start=0.0, t_end=5.0))
        """
        if ind is None:
            vert: np.ndarray = self.vertex(False)
            ind = list(range(len(vert)))

        holder = PinHolder(self, ind).set_allow_intersection(allow_intersection)
        self._pin.append(holder)
        return holder

    # [feature] frontend:Object.stitch
    def stitch(self, name: str, rest_length=None) -> "Object":
        """Apply stitch to the object.

        Args:
            name (str): The name of stitch registered in the asset manager.
            rest_length (optional): The length each stitch's spring holds its
                two points at. ``None`` (the default) derives it from the
                contact gaps of the stitch's vertices, half their weighted
                mean, which closes the seam to contact distance.
                ``"initial"`` measures it at :meth:`Scene.build` from the two
                points' positions in the built scene, so points that rest
                apart are held there with no preload. A positive number
                applies to every stitch of the asset, and an array gives one
                per stitch row. The spring's energy is in strain units,
                ``l / l0 - 1``, so a longer rest length makes the same
                ``stitch-stiffness`` a softer spring: the force at an
                extension ``d`` is ``stiffness * d / l0``.

        Setting the ``stitch-weld`` parameter welds a shell's stitches
        instead: the vertices each one joins become one simulated vertex, so
        the seam stretches and bends as if the mesh had none. They must start
        together, which :meth:`Scene.build` checks.

        Returns:
            Object: The stitched object.

        Raises:
            ValueError: If ``rest_length`` is not one of the forms above, or a
                rest length is not a finite positive distance.

        Example:
            Attach a glue stitch registered earlier in the asset manager::

                app.asset.add.stitch("glue", stitch_data)
                scene.add("dress").stitch("glue").rotate(-90, "x")

            Hold each stitch at the distance its two points start at::

                scene.add("dress").stitch("glue", rest_length="initial")

            Weld a seam whose two borders already meet::

                scene.add("dress").stitch("glue").param.set("stitch-weld", 1.0)
        """
        # Static check first (matches Python source: avoids asset fetch
        # when the object is already pinned every-vertex).
        _rust.scene_validate_object_not_static(bool(self.static))
        stitch = self._asset.fetch.get(name)
        _rust.scene_validate_stitch_attach(
            False, "Ind" in stitch, "W" in stitch
        )
        # Resolved now so a malformed rest length is refused at the call
        # that names it; the build resolves it again against the rows.
        _stitch_rest_rows(rest_length, len(stitch["Ind"]), f"stitch '{name}'")
        self._stitch = (stitch["Ind"], stitch["W"])
        self._stitch_rest_length = rest_length
        return self

    # [feature] frontend:Object.set_uv
    def set_uv(self, uv: list[np.ndarray]) -> "Object":
        """Set the UV coordinates of the object.

        Args:
            uv (list[np.ndarray]): The UV coordinates for each face.

        Returns:
            Object: The object with the updated UV coordinates.

        Example:
            Supply per-face UVs for a triangulated sheet::

                import numpy as np
                sheet = scene.add("sheet")
                n_faces = len(sheet.get("F"))
                uv = [np.zeros((3, 2), dtype=np.float32) for _ in range(n_faces)]
                sheet.set_uv(uv)
        """
        _rust.scene_validate_set_uv_obj_type(self.obj_type)
        self._uv = uv
        return self

    # [feature] frontend:Object.set_bend_rest_vert
    def set_bend_rest_vert(self, vert: np.ndarray) -> "Object":
        """Set the world-space reference vertices for the bending rest angle.

        ``vert`` is an ``(N, 3)`` array in the SAME vertex order and world
        space as :meth:`vertex` ``(True)``; the solver uses it to compute
        this object's hinge rest angles from the reference shape instead of
        the object's own initial pose, and for a Cosserat rod its rest
        curvature and twist (the rest Darboux vector) too, so a rod authored
        in a bent pose rests in the reference's shape and carries the pose's
        bend as strain. The rod's stretch rest lengths stay the pose's.
        """
        self._bend_rest_vert = np.ascontiguousarray(vert, dtype=np.float64)
        return self

    # [feature] frontend:Object.set_fold_lines
    def set_fold_lines(self, edge, angle) -> "Object":
        """Rest chosen edges of a shell folded: a pressed pleat, a crease.

        Each listed edge rests at its angle; every other edge keeps the rest
        angle it has. A listed edge wins over a bending reference
        (:meth:`set_bend_rest_vert`), an animated one included.

        Args:
            edge: ``(K, 2)`` vertex pairs of this object, in either order. Two
                triangles must share each edge.
            angle: ``(K,)`` degrees from -180 to 180, or one number for all.
                Positive folds toward the side the face normals point to.

        Example:
            Press a crease into a sheet::

                sheet.set_fold_lines([[4, 5], [5, 6]], 170.0)
        """
        edge = np.asarray(edge)
        if edge.ndim != 2 or edge.shape[1] != 2 or not np.issubdtype(edge.dtype, np.integer):
            raise ValueError(f"fold lines are (K, 2) vertex numbers, got {edge.dtype} {edge.shape}")
        angle = np.asarray(angle, dtype=np.float64)
        if angle.ndim == 0:
            angle = np.full(len(edge), float(angle))
        if angle.shape != (len(edge),):
            raise ValueError(f"{len(edge)} fold lines have {angle.shape} angles")
        self._fold_edge = np.ascontiguousarray(edge, dtype=np.int64)
        self._fold_angle = np.ascontiguousarray(angle)
        return self

    # [feature] frontend:Object.set_rest_angle_map
    def set_rest_angle_map(self, edge, angle, time=None) -> "Object":
        """Offset the rest angle of chosen edges of a shell, still or over time.

        The offset adds to the rest angle an edge has otherwise: its pose, its
        reference shape, that reference animated, or a fold line. Small random
        offsets start a cloth with weak wrinkles.

        Args:
            edge: ``(K, 2)`` vertex pairs of this object, in either order. Each
                must be an edge exactly two triangles share.
            angle: Offsets in degrees, from -180 to 180. Without ``time``, one
                number or ``(K,)``. With it, ``(T, K)``, a row per key.
                Positive folds toward the side the face normals point to.
            time: ``(T,)`` key times in seconds, strictly increasing from 0 or
                later. The offset is linear between keys and held outside them.

        Bend plasticity goes with a still offset, which it starts from, and is
        refused beside one with more than one key.

        Example:
            Let weak wrinkles come in over the first second::

                wrinkle = np.random.default_rng(0).normal(0.0, 5.0, len(edge))
                sheet.set_rest_angle_map(edge, [0.0 * wrinkle, wrinkle], [0.0, 1.0])
        """
        edge = np.asarray(edge)
        if edge.ndim != 2 or edge.shape[1] != 2 or not np.issubdtype(edge.dtype, np.integer):
            raise ValueError(f"a rest angle map lists (K, 2) vertex numbers, got {edge.dtype} {edge.shape}")
        angle = np.asarray(angle, dtype=np.float64)
        if time is None:
            if angle.shape not in ((), (len(edge),)):
                raise ValueError(f"{len(edge)} edges of a rest angle map have {angle.shape} angles")
            time, angle = np.zeros(1), np.broadcast_to(angle, (1, len(edge)))
        time = np.array(time, dtype=np.float64)
        if time.ndim != 1 or not len(time) or not np.isfinite(time).all() or time[0] < 0.0 or (np.diff(time) <= 0.0).any():
            raise ValueError("the key times of a rest angle map must be 0 or later and strictly increase")
        if angle.shape != (len(time), len(edge)):
            raise ValueError(
                f"a rest angle map of {len(edge)} edges and {len(time)} keys needs "
                f"({len(time)}, {len(edge)}) angles, got {angle.shape}"
            )
        self._angle_edge = np.ascontiguousarray(edge, dtype=np.int64)
        self._angle_time = time
        self._angle_value = np.array(angle)
        return self

    # [feature] frontend:Object.set_stitch_lines
    def set_stitch_lines(self, edge, line, stretch=0.0, bend=0.0, shorten=0.0) -> "Object":
        """Let chosen edges of a shell carry a thread: embroidery, topstitching.

        A line stiffens the cloth along its edges and, if shortened, puckers
        it. It has no weight, no thickness and no contact of its own. The
        stiffnesses are those of a strip of this cloth 1 cm wide, so they hold
        for any density and any mesh.

        Args:
            edge: ``(K, 2)`` vertex pairs of this object, in either order, each
                an edge of its triangles.
            line: ``(K,)`` numbers saying which line an edge belongs to, or one
                number for all. A line bends where exactly two of its own edges
                meet, so lines may cross.
            stretch: How stiff a line is along itself: the Young's modulus of
                the strip, in the unit of ``young-mod``. The default shell model
                pulls along an axis with ``young-mod / (2 (1 + poiss-rat))``, so
                a cloth of that model is softer than a line of the same value.
            bend: How much a line resists leaving the curve it was drawn in, in
                the unit of a rod's ``bend``.
            shorten: How much shorter than drawn a line rests, from 0 to below
                1. 0.1 is a thread pulled 10% tight. It acts through ``stretch``.

            Each value is one number, or ``(K,)``, one per edge.

        A line is elastic, also where the cloth is plastic. It takes the cloth's
        damping, which may not be keyframed beside it.

        Example:
            Pucker a sheet along one row of its vertices::

                sheet.set_stitch_lines([[4, 5], [5, 6]], 0, stretch=5000.0, shorten=0.2)
        """
        edge = np.asarray(edge)
        if edge.ndim != 2 or edge.shape[1] != 2 or not np.issubdtype(edge.dtype, np.integer):
            raise ValueError(f"stitch lines are (K, 2) vertex numbers, got {edge.dtype} {edge.shape}")
        line = np.asarray(line)
        if not np.issubdtype(line.dtype, np.integer) or line.shape not in ((), (len(edge),)):
            raise ValueError(f"{len(edge)} stitch line edges have {line.dtype} {line.shape} line numbers")
        values = []
        for name, value in (("stretch", stretch), ("bend", bend), ("shorten", shorten)):
            value = np.asarray(value, dtype=np.float64)
            if value.shape not in ((), (len(edge),)):
                raise ValueError(f"{len(edge)} stitch line edges have {value.shape} {name} values")
            values.append(np.broadcast_to(value, (len(edge),)))
        self._line_edge = np.ascontiguousarray(edge, dtype=np.int64)
        self._line_id = np.array(np.broadcast_to(line, (len(edge),)), dtype=np.int64)
        self._line_value = np.stack(values, axis=1)
        return self

    # [feature] frontend:Object.set_bend_rest_vert_anim
    def set_bend_rest_vert_anim(self, times, verts) -> "Object":
        """Animate the reference vertices of the bending rest angle.

        The rest angle of every hinge of this shell then follows the reference
        shape over time: the solver measures each keyframe's hinge rest angles
        from ``verts[k]`` and interpolates them linearly between keyframes,
        holding the first keyframe before it and the last one after it. The
        static reference (:meth:`set_bend_rest_vert`) is the shape the scene
        is built with; when it is not set, the first keyframe is used.

        Bend plasticity also rewrites the rest angle, so an object carrying
        both is refused when the scene is built. Only shells take an animated
        bending rest shape.

        Args:
            times: Keyframe times in seconds, strictly increasing, the first
                at or after 0.
            verts: ``(len(times), N, 3)`` world-space vertices in the same
                vertex order and space as :meth:`vertex` ``(True)``.

        Example:
            Fold a sheet along a crease over its first second::

                sheet.set_bend_rest_vert_anim([0.0, 1.0], [flat, folded])
        """
        times = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        verts = np.ascontiguousarray(verts, dtype=np.float64)
        if self.obj_type != "tri":
            raise ValueError(
                "an animated bending rest shape applies to a shell; this "
                f"object is a {self.obj_type}"
            )
        if times.size == 0:
            raise ValueError("an animated bending rest shape needs a keyframe")
        if not np.all(np.isfinite(times)) or times[0] < 0.0:
            raise ValueError("bending rest keyframe times must be finite and >= 0")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("bending rest keyframe times must strictly increase")
        if verts.ndim != 3 or verts.shape[0] != times.size or verts.shape[2] != 3:
            raise ValueError(
                f"verts must have shape ({times.size}, N, 3), got {verts.shape}"
            )
        if not np.all(np.isfinite(verts)):
            raise ValueError("bending rest keyframe vertices must be finite")
        self._bend_rest_vert_times = times
        self._bend_rest_vert_anim = verts
        return self

    # [feature] frontend:Object.set_rest_vert
    def set_rest_vert(self, vert) -> "Object":
        """Give a shell a rest shape apart from the pose it starts in.

        Stretch is measured against ``vert`` from the first step, so a garment
        can be cut flat, as a tailor cuts cloth, and start wrapped around a
        body: every edge pulls toward its length in the flat piece. The rest
        shape holds for the whole run. Where it lies does not matter, only its
        shape; the mass is that of its area.

        The bending rest angle is separate: it is flat unless the object's
        bending settings say otherwise (:meth:`set_bend_rest_vert`).

        Refused when the scene is built: a rest shape that collapses a
        triangle, a strain limit the starting pose already passes, and an
        animated rest shape or a pin tracking its rest shape on the same
        object. Welded pieces each keep their own. Solids and rods do not take
        one.

        Args:
            vert: ``(N, 3)`` vertices in the order of :meth:`vertex`.

        Example:
            Start a flat sheet rolled into a tube::

                flat = sheet.vertex(True).copy()
                sheet.set_rest_vert(flat)
        """
        vert = np.ascontiguousarray(vert, dtype=np.float64)
        if self.obj_type != "tri":
            raise ValueError(
                f"a rest shape applies to a shell; this object is a {self.obj_type}"
            )
        if vert.ndim != 2 or vert.shape[1] != 3:
            raise ValueError(f"vert must have shape (N, 3), got {vert.shape}")
        if not np.all(np.isfinite(vert)):
            raise ValueError("rest-shape vertices must be finite")
        self._rest_vert = vert
        return self

    # [feature] frontend:Object.set_rest_vert_anim
    def set_rest_vert_anim(self, times, verts) -> "Object":
        """Animate this object's rest shape.

        The object stays fully dynamic and needs no pin: its elastic energy is
        measured against a rest shape that follows ``verts`` over time, so the
        body settles toward each keyframe's shape while contact and gravity
        still act on it. A shell takes its stretch rest lengths from the
        keyframes (a garment can get shorter or longer), and a solid its whole
        volume, interior included. The first keyframe holds before it
        and the last one after it. Between two keyframes the solver mixes the
        INVERSES of each element's rest edges linearly, so a size on the way is
        a little nearer the smaller one; add keyframes where that matters.
        Topology stays fixed.

        The bending rest angle of a shell is not part of this rest shape: it
        stays what the object's bending settings make it
        (:meth:`set_bend_rest_vert_anim` animates it separately).

        Mass is conserved: a rest shape that grows keeps the mass the object
        was built with, and its elastic energy keeps the build-time element
        sizes as weights, as a keyframed shrink does.

        Refused when the scene is built, beside it: a strain limit on the
        same shell (the limit would be crossed the moment the rest shape
        shrinks), plasticity on any object (the streamed rest shape replaces
        every element's rest shape each step, erasing the creep), a pin
        tracking its rest shape on the same object, and a keyframed shrink
        anywhere in the scene. Rods do not take an animated rest shape.

        Args:
            times: Keyframe times in seconds, strictly increasing, the first
                at or after 0.
            verts: ``(len(times), N, 3)`` world-space vertices in the same
                vertex order and space as :meth:`vertex` ``(True)``. For a
                solid that is every tetrahedral-mesh vertex, interior
                included.

        Example:
            Shrink a cloth tube to 60% of its length over two seconds::

                tube.set_rest_vert_anim([0.0, 2.0], [long_tube, short_tube])
        """
        times = np.ascontiguousarray(times, dtype=np.float64).reshape(-1)
        verts = np.ascontiguousarray(verts, dtype=np.float64)
        if self.obj_type not in ("tri", "tet"):
            raise ValueError(
                "an animated rest shape applies to a shell or a solid; this "
                f"object is a {self.obj_type}"
            )
        if times.size == 0:
            raise ValueError("an animated rest shape needs a keyframe")
        if not np.all(np.isfinite(times)) or times[0] < 0.0:
            raise ValueError("rest-shape keyframe times must be finite and >= 0")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("rest-shape keyframe times must strictly increase")
        if verts.ndim != 3 or verts.shape[0] != times.size or verts.shape[2] != 3:
            raise ValueError(
                f"verts must have shape ({times.size}, N, 3), got {verts.shape}"
            )
        if not np.all(np.isfinite(verts)):
            raise ValueError("rest-shape keyframe vertices must be finite")
        self._rest_vert_times = times
        self._rest_vert_anim = verts
        return self

    # [feature] frontend:Object.direction
    def direction(self, _ex: list[float], _ey: list[float]) -> "Object":
        """Set two orthogonal directions of a shell required for Baraff-Witkin model.

        Args:
            _ex (list[float]): The 3D x-direction vector.
            _ey (list[float]): The 3D y-direction vector.

        Returns:
            Object: The object with the updated direction.

        Example:
            Pin the warp and weft directions of a flat sheet in the xz plane::

                sheet = scene.add("sheet")
                sheet.param.set("model", "baraff-witkin")
                sheet.direction([1, 0, 0], [0, 0, 1])
        """
        vert, tri = self.vertex(False), self.get("F")
        if vert is None:
            raise ValueError("vertex does not exist")
        if tri is None:
            raise ValueError("face does not exist")
        uv_arr = _rust.scene_uv_from_directions(
            np.ascontiguousarray(vert, dtype=np.float64),
            np.ascontiguousarray(tri, dtype=np.int64),
            [float(_ex[0]), float(_ex[1]), float(_ex[2])],
            [float(_ey[0]), float(_ey[1]), float(_ey[2])],
            EPS,
        )
        self._uv = [uv_arr[i] for i in range(uv_arr.shape[0])]
        return self
