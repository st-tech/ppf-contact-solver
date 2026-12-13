# File: yarn.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or `blender --python yarn.py`)
# to build the same interwoven yarn fabric as examples/yarn.ipynb,
# expressed as Bezier curves combined into a single object. Each strand
# is a separate spline with its own material slot. Two ROD-group pins
# (added via the ppf_contact_solver addon) grab the open warp ends and
# stretch them apart along X.

import colorsys

import bpy
import numpy as np


def _resolve_solver():
    # Look up the addon under whichever extension repo Blender installed
    # it into (``user_default`` for Install-from-Disk, or the remote repo
    # id when installed from a hosted repository).
    import addon_utils
    import importlib
    name = next(
        (m.__name__ for m in addon_utils.modules()
         if m.__name__.endswith(".ppf_contact_solver")),
        None,
    )
    if name is None:
        raise ImportError(
            "ZOZO's Contact Solver addon not found; enable it in "
            "Preferences > Add-ons first."
        )
    return importlib.import_module(f"{name}.ops.api").solver

def _remove_example_curve(name: str) -> None:
    """Delete the example's own curve object and its curve data, whichever
    group still lists it, so a second run replaces the first. Done here
    because ``solver.create_curve`` refuses to replace a curve a group holds."""
    obj = bpy.data.objects.get(name)
    if obj is not None:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(data, bpy.types.Curve) and data.users == 0:
            bpy.data.curves.remove(data)


def resample(xyz: np.ndarray, count: int) -> np.ndarray:
    # ``count`` points at equal arc length along the traced curve ``xyz``.
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    at = np.linspace(0.0, arc[-1], count)
    return np.stack([np.interp(at, arc, xyz[:, k]) for k in range(3)], axis=1)


def _fabric_counts(offset: float, width: float, res: float):
    """The fabric's counts, or ``ValueError`` when it has no fabric to build."""
    offset = 1.3 * offset
    n_vertical_yarns = int(res * 0.28 / offset)
    n_points_per_seg = int(res * 14)
    n_ring_points = int(res * 11)
    n_segs = int(width * n_vertical_yarns)
    n_points = n_segs * n_points_per_seg + 1
    if min(n_vertical_yarns, n_segs, n_points_per_seg) < 1 or n_ring_points < 2:
        raise ValueError(
            f"the fabric has {n_vertical_yarns} warp yarns, {n_segs} segments "
            f"and {n_ring_points} points per loop: lower offset, or raise res "
            "or width")
    return (offset, n_vertical_yarns, n_points_per_seg, n_ring_points,
            n_segs, n_points)


def make_strands(offset: float, width: float, res: float):
    (offset, n_vertical_yarns, n_points_per_seg, n_ring_points,
     n_segs, n_points) = _fabric_counts(offset, width, res)
    strands = []

    # Vertical (warp) yarns with a sinusoidal weave displacement. Each one is
    # traced finely and then sampled at equal arc length, so that all of its
    # segments are the same length and clearly longer than twice the contact
    # offset set in ``build``: two neighboring points of a strand then start
    # outside each other's contact range.
    u = np.linspace(0.0, n_segs, 64 * n_segs + 1)
    t = 2.0 * np.pi * u
    for k in range(n_vertical_yarns):
        y_base = (k / (n_vertical_yarns - 1) - 0.5
                  if n_vertical_yarns > 1 else 0.0)
        x_disp = -width * (0.5 / n_segs) * np.sin(2.0 * t)
        y_disp = (0.85 / n_vertical_yarns) * np.sin(t)
        z_disp = 0.75 * offset * np.cos(2.0 * t)
        xyz = np.zeros((len(u), 3))
        xyz[:, 0] = width * (2.0 * u / n_segs - 1.0) + x_disp
        xyz[:, 1] = y_base + y_disp
        xyz[:, 2] = z_disp
        strands.append((resample(xyz, n_points), False))

    # Horizontal selvedge loops along the two long edges.
    for pos_index in range(2):
        for k in range(n_segs - 1):
            dx_local = 2.0 * width / n_segs
            y_base = (0.5 + 0.25 * dx_local
                      if pos_index == 0 else -0.5 - 0.25 * dx_local)
            z_base = 0.15 * dx_local
            x_center = dx_local * (k + 0.77) - width
            if pos_index == 1:
                x_center += 0.5 * dx_local
            j_vals = np.arange(n_ring_points)
            t = 2.0 * np.pi * j_vals / n_ring_points
            r = 0.78 * width / n_segs
            z_val = r * np.cos(t)
            theta = 0.25 * np.pi
            xyz = np.zeros((n_ring_points, 3))
            xyz[:, 0] = x_center + r * np.sin(t)
            if pos_index == 0:
                xyz[:, 1] = y_base + z_val * np.sin(theta)
            else:
                xyz[:, 1] = y_base - z_val * np.sin(theta)
            xyz[:, 2] = z_base + z_val * np.cos(theta)
            strands.append((xyz, True))

    return strands


def _strand_material(name: str, rgb: tuple):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.45
    mat.diffuse_color = (*rgb, 1.0)
    return mat


# The most a panel field or an MCP call may ask of a size-driving parameter:
# {name: (lowest, highest)}. A value outside is refused before anything is built.
LIMITS = {"offset": (1e-3, 0.1), "res": (0.2, 4.0), "width": (0.05, 4.0)}
# The most the whole build may ask for: curve points counted from the parameters,
# which LIMITS cannot bound alone because the sizes multiply. A call asking for
# more is refused before anything is built.
BUDGET = ("curve points",
          "int(res*0.28/(1.3*offset))"
          " * (int(width*int(res*0.28/(1.3*offset))) * int(res*14) + 1)",
          2_000_000)


def check(offset: float, width: float, res: float, object_name: str,
          group_name: str, pin: bool, motion: bool,
          motion_frame_start: int, motion_frame_end: int, **_):
    """Refuse, before anything is built or cleared, a set of values the build
    would stop on part way: a fabric with no yarn in it, an object with no
    name, and for the pins a group with no name and a motion that covers no
    time (a frame below 1 is frame 1, so the end is after both the start and
    1). Each value is inside its LIMITS, which cannot say that two of them
    together leave no fabric."""
    if not object_name:
        raise ValueError("object_name cannot be empty")
    _fabric_counts(offset, width, res)
    if pin:
        if not group_name.strip():
            raise ValueError("group_name cannot be blank")
        if motion and motion_frame_end <= max(motion_frame_start, 1):
            raise ValueError(
                f"motion_frame_end {motion_frame_end} must be after "
                f"motion_frame_start {motion_frame_start} and after frame 1")


def build(offset: float = 4e-3, width: float = 0.5, res: float = 1.0,
          bevel_depth: float = 2.3e-3, object_name: str = "Yarn",
          group_name: str = "YarnStrands", colorize: bool = True,
          pin: bool = True, motion: bool = True,
          move_delta: float = -5.0,
          motion_frame_start: int = 1, motion_frame_end: int = 1000):
    """Interwoven yarn.

    A yarn fabric of ROD strands whose two pinned warp ends are pulled
    apart, as in examples/yarn.ipynb.
    """
    solver = _resolve_solver()

    strands = make_strands(offset, width, res)

    # Golden-ratio hue increment so neighboring strands land on
    # well-separated hues instead of a smooth ramp.
    phi = 0.61803398875
    left_indices, right_indices = [], []
    point_cursor = 0

    _remove_example_curve(object_name)
    curve = solver.create_curve(
        object_name, bevel_depth=bevel_depth,
        bevel_resolution=2, resolution_u=1,
    )

    for k, (V, closed) in enumerate(strands):
        spline_index = curve.add_spline(V, closed=closed)
        if colorize:
            hue = (k * phi + (0.0 if closed else 0.37)) % 1.0
            sat = 0.75 + 0.25 * ((k * 7) % 5) / 4.0
            val = 0.70 + 0.30 * ((k * 11) % 4) / 3.0
            rgb = colorsys.hsv_to_rgb(hue, sat, val)
            curve.set_material(spline_index, _strand_material(f"mat-{k}", rgb))
        if not closed:
            left_indices.append(point_cursor)
            right_indices.append(point_cursor + len(V) - 1)
        point_cursor += len(V)

    obj = curve.finalize()

    if pin and left_indices:
        # Mirror examples/yarn.ipynb's session parameters:
        # frames=120, dt=1e-2, gravity off, MAX friction-mode.
        solver.param.frame_count = 120
        solver.param.step_size = 1e-2
        solver.param.gravity = (0.0, 0.0, 0.0)
        solver.param.friction_mode = "MAX"

        # Wipe any stale group with the same name so re-runs of the
        # script start from a clean slate.
        for g in solver.get_groups():
            if g.name == group_name:
                g.delete()
                break

        grp = solver.create_group(group_name, type="ROD")
        grp.add(object_name)
        # Mirror the notebook's rod material parameters
        # (bend=0, young-mod=1e5, contact-gap=1e-3, contact-offset=2.3e-3,
        # length-factor=0.85).
        grp.param.bend = 0.0
        grp.param.rod_young_modulus = 1e5
        grp.param.contact_gap = 1e-3
        grp.param.contact_offset = 2.3e-3
        grp.param.length_factor = 0.85

        left = grp.create_pin(object_name, "left", indices=left_indices)
        right = grp.create_pin(object_name, "right", indices=right_indices)

        if motion:
            # Match the notebook: leftmost warp ends translate by
            # move_delta along X, rightmost ends by -move_delta, pulling
            # the fabric apart. The notebook's 0..t_end=10 second span
            # at dt=1e-2 maps to frame_start..frame_end = 1..1000.
            left.move_by(delta=(move_delta, 0.0, 0.0),
                         frame_start=motion_frame_start,
                         frame_end=motion_frame_end)
            right.move_by(delta=(-move_delta, 0.0, 0.0),
                          frame_start=motion_frame_start,
                          frame_end=motion_frame_end)

    print(f"yarn: {len(strands)} splines in '{object_name}'"
          f" (pin groups: {len(left_indices)} left, {len(right_indices)} right)")
    return obj


if __name__ == "__main__":
    _resolve_solver().clear()
    build()
