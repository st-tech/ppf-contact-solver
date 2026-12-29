# File: force_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP tools for the scene's force fields (issues #151 and #114): the settings
# the Force Fields panel shows, and the server's Compile and Check.

from typing import Optional

import bpy  # pyright: ignore

from ..decorators import MCPError, mcp_handler
from ._helpers import refuse_unshown as _refuse_unshown
from ...models.groups import get_addon_data


def _settings(state) -> dict:
    return {
        "collection": state.force_field_collection.name if state.force_field_collection else None,
        "script_text": state.force_field_script.name if state.force_field_script else None,
        "visualize": state.force_field_visualize,
        "preview_resolution": list(state.force_field_preview_resolution),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_force_field_settings
@mcp_handler
def get_force_field_settings():
    """Get the force field settings, the field objects, and the last Compile and Check answer.

    `fields` lists each force field object Transfer considers (chosen collection, or whole scene):

    - `object`: the object's name.
    - `type`: Blender's `field.type` identifier. `type_name` is its Physics tab name. Sent:
      FORCE (Force), WIND (Wind), VORTEX (Vortex), TURBULENCE (Turbulence),
      MAGNET (Magnetic), DRAG (Drag), HARMONIC (Harmonic), TEXTURE
      (Texture, an image texture) and FLUID_FLOW (Fluid Flow). Refused, having
      no effect on cloth: CHARGE (Charge), BOID (Boid), LENNARDJ (Lennard-Jones)
      and GUIDE (Curve Guide).
    - `refused`: why Transfer refuses the field, or null. It covers settings, scene and Fluid Flow source metadata at the current frame. A finding on a frame Transfer does not read goes to `fluid.note`. A non-sequence Volume is read at every frame. Transfer can still refuse for other frames, keyed settings or voxel data.
    - `groups`: group uuids the field is narrowed to, or null for all. `script_groups` is the same for the script.
    - `pushes`: the simulated objects reached; a field pushing none is refused.
    - `tracked`: true when sampled at every solve frame (movable, animated or Fluid Flow). Transfer then steps the timeline through them.
    - `fluid` (Fluid Flow only): the source's metadata at the current frame:

      - `source`: the Domain Object's name; `kind`: "domain", "volume" or null.
      - `frame`, `solve_start`, `solve_frames` (the frame count).
      - `resolution`: cells along x, y, z, or null.
      - `bytes_per_frame_max`, `bytes_max`: upper bounds on the parameter payload, per frame and in total.
      - `last_read`: `frames`, `resolution`, `bricks`, `brick_slots`, `occupancy`, `bytes` of the last encode, or null.
      - `problem`: the source's part of `refused`; `note`: a non-refusing finding; either may be null.
      - A domain adds `domain_type` (GAS or LIQUID), `cache_type` (REPLAY, MODULAR or ALL), `baked`, `cache_frames`.
      - A Volume adds `file`, `sequence`, `velocity_grids`, `density_grid`.

    `settings.script_source` is the chosen script's text.
    `available_texts` and `available_collections` are the picker choices.
    `check_unavailable_reason` says why Compile and Check cannot run, or is null.
    `preview_errors` names fields the Visualize arrows last left out, and why.
    `check` is the server's answer for the current text, or null if unchecked or changed.
    `check_running` is true while an answer is awaited.
    `script_builtins` lists each script function and constant: section, name, signature, description.
    `script_reference` is the Built-in Functions popup as text, including language rules and noise arguments.
    """
    from ...core import force_field as ff
    from ...core import script_api
    from ...ui.dynamics import force_field_status as status
    from ...ui.dynamics.force_field_ops import check_unavailable_reason
    from ...ui.dynamics.overlay_geometry.force_field import preview_errors

    scene = bpy.context.scene
    state = get_addon_data(scene).state
    text = state.force_field_script
    from ...models import force_field_targets as targets

    return {
        "settings": {
            **_settings(state),
            "script_source": text.as_string() if text is not None else None,
        },
        "available_texts": [t.name for t in bpy.data.texts],
        "available_collections": [c.name for c in bpy.data.collections],
        "check_unavailable_reason": check_unavailable_reason(bpy.context) or None,
        "preview_errors": list(preview_errors()),
        "fields": status.field_rows(scene, state),
        "script_groups": targets.target_group_uuids(state, targets.SCRIPT),
        "check": ff.check_result_for(text.as_string()) if text is not None else None,
        "check_running": ff.check_state()["running"],
        "script_builtins": ff.builtins_reference(),
        "script_reference": script_api.reference_text(),
    }


def _checked_settings(
    state, collection=None, script_text=None, script_source=None,
    visualize=None, preview_resolution=None, new_script=False,
):
    """Every refusal of set_force_field_settings, and the collection and Text
    it chooses. The node editor's Check asks it too."""

    def lookup(kind, name):
        if name == "":
            return None
        found = getattr(bpy.data, kind).get(name)
        if found is None:
            raise MCPError(f"no {kind[:-1]} named {name!r}")
        return found

    if preview_resolution is not None and (
        len(preview_resolution) != 3 or any(int(v) < 2 for v in preview_resolution)
    ):
        raise MCPError(
            "preview_resolution takes three counts, each at least 2, got "
            f"{preview_resolution!r}")
    shown = state.force_field_visualize if visualize is None else visualize
    # get_force_field_settings reports the resolution while it is not drawn, so
    # writing the report back names it; the value it holds is not a change.
    if (
        preview_resolution is not None
        and not shown
        and [int(v) for v in preview_resolution]
        != list(state.force_field_preview_resolution)
    ):
        _refuse_unshown(
            ["preview_resolution"], "while visualize is on",
            "pass visualize true, which the same call may",
        )
    if new_script and script_text is not None:
        raise MCPError("new_script creates the script, so script_text cannot name one")
    chosen_collection = None if collection is None else lookup("collections", collection)
    chosen_text = None if script_text is None else lookup("texts", script_text)
    if script_source is not None and not new_script:
        target = state.force_field_script if script_text is None else chosen_text
        if target is not None and target.library is not None:
            raise MCPError(
                f"Text {target.name!r} is linked from another .blend, so source "
                "written into it is lost when the file is reopened; edit it in "
                "that file, or pass new_script"
            )
    return chosen_collection, chosen_text


# [feature] tool:set_force_field_settings
@mcp_handler
def set_force_field_settings(
    collection: Optional[str] = None,
    script_text: Optional[str] = None,
    script_source: Optional[str] = None,
    visualize: Optional[bool] = None,
    preview_resolution: Optional[list[int]] = None,
    new_script: bool = False,
):
    """Set the scene's force field settings.

    Transfer sends Blender's force field objects, evaluated exactly at every vertex, without resolution or domain.
    Movable or animated fields (keys, drivers, parent, constraint) are sampled at every solve frame.
    Other settings must not change during the solve.

    Settings mean what they do in Blender's Physics tab, except:

    - Strength is per unit mass, matching Blender's force at mass 1. Lengths are scene units; t is seconds.
    - Shape: Point or Plane only. Falloff: Sphere, Tube or Cone; weight W from Falloff Power, Min and Max Distance. A Cone's Radial Min and Max are degrees. Z Direction keeps one side of the XY plane.
    - Gravitation multiplies by 1/d^2, unbounded by Min Distance. A vertex exactly at the center or plane stops the run with an error naming the field.
    - Force: s W toward or away from the center (a Plane pushes from its plane), in m/s^2.
    - Wind: air velocity s W m/s along Z, through air drag. Needs positive Air Drag. Flow and Wind Factor are unused.
    - Vortex: a Point swirls at `s W |p|` around Z, Strength in 1/s^2, p in the field's frame. Inflow damps velocity by Inflow W. A Plane drives velocity toward swirl s F(r) r (Strength in 1/s), always damping.
    - Turbulence: this add-on's own noise, swirls Size across, in m/s^2. Size 0 is refused.
    - Magnetic: s W (v x t) on a Point (t: tangent around Z), s W (v x z) on a Plane, in 1/s. Cloth at rest feels nothing.
    - Harmonic: spring `-s W (|p| - Rest Length)` toward the center (`-s W z` toward a Plane), in 1/s^2, critically damped by Harmonic Damping. Negative pushes away. Multiple Springs is refused.
    - Drag: `-W (Linear Drag |v| + Quadratic Drag) v`, as Blender behaves (labels read swapped). Strength is unused.
    - Texture (image only): RGB mode pushes s W (0.5 - color), in m/s^2. Gradient and Curl take forward differences Nabla apart.

      - The image spans x, y from -1 to 1 in world scene units (the field's with Object Coordinates).
      - Extension: Extend, Repeat, Clip or Clip Cube. Pixels are linearized by colorspace; Interpolation reads bilinearly.
      - Refused: procedural textures, Checker, Root Texture Coordinates, image sequences, movies, UDIM, Render Result.
      - Refused: colorspaces other than sRGB, Non-Color or Linear Rec.709.
      - Refused: Use Coordinates on a sheared field object.
      - Refused unless default: Flip Axis, Crop, Repeat and Mirror under Repeat, Brightness, Contrast, Saturation, color factors, color ramp, Filter Size, Calculate Alpha.

    - Fluid Flow: pushes `s W rho (U - Flow v)`, in 1/s, solved implicitly. U is fluid velocity, v vertex velocity.

      - rho is smoke density with Apply Density, else 1 inside the fluid's box. Outside, nothing acts.
      - U is read trilinearly and follows World Scaling and Time Scale.
      - Domain Object: a Mantaflow gas domain baked with Cache Type All or Modular over every solve frame.
        Its grid velocity is converted at 2.5 longest-axis cells per second, times the domain's Time Scale and effective_fps * time_scale / scene fps.
        Blender's field ignores the domain's Time Scale and scales non-cubic domains per axis.
        Refused: Replay cache, unbaked, Adaptive Domain, modifier after Fluid, Apply Density with Noise.
      - Or a Volume object: the grid its Velocity settings name (one vector or three component grids).
        Velocity Unit (per frame at the scene's frame rate, or per second) and Velocity Scale apply.
        A staggered grid is read at cell centers.
        A `density` grid on the same voxels serves Apply Density.
        Velocity turns and scales with the object, per voxel axis.
        Refused: modifiers; transforms that shear, mirror or flatten voxels; files inside a domain's cache.
        For the last, point the field at the domain.
      - The solver blends the two frames around each step; Blender holds the next frame's grid.
      - Refused: Noise Amount, Wind Factor, Absorption. Gravitation is sent off.
      - The volume is in the parameter payload, resent by Transfer and Update Params. get_force_field_settings bounds its size.

    - Noise Amount adds this add-on's own gusts, a fraction of strength. Their size is the object's scale (Size for Turbulence). On Wind they drift with the flow.
    - Wind Factor weighs a push by facing: `(1 - wf) a + wf (a . n) n`.
    - Drag, Harmonic, Vortex damping and Fluid Flow are implicit, so strong values stay stable.
    - Also refused: Charge, Boid, Lennard-Jones, Curve Guide, 2D, Absorption, Affect Location off.
    - Also refused: Apply Density off Fluid Flow; Flow outside Wind, Vortex and Fluid Flow; zero or mirrored scale.

    The script is a Text with `def eval(x, y, z, t):` returning `(ax, ay, az)` in m/s^2.
    It uses Blender's axes and scene units, t in seconds, evaluated exactly at every vertex.
    Allowed: arithmetic, comparisons, if/else, locals, `for i in range(<number>)`, abs, min, max, float, math functions.
    Also `noise(x, y, z, octaves=1, seed=0, time=0.0, frequency=1.0, decay=0.0)`, a scalar in about [-1, 1].
    `curl_noise(...)` takes the same arguments and returns a divergence-free vector; return or unpack it.
    octaves is a literal whole number 1 to 8.
    With time=t the pattern evolves `frequency` times per second, fading as exp(-decay * t).
    get_force_field_settings' `script_builtins` has the full list.
    Check the script with check_force_field_script.
    Sources reach every group unless narrowed with set_force_field_targets.

    An empty string for `collection` or `script_text` clears it.

    Args:
        collection: Take field objects only from this collection.
        script_text: Name of the Text to use as the script.
        script_source: Replace the chosen script's text, or create force_field.py
            if none is chosen. Refused for a Text linked from another .blend.
        visualize: Draw the field as arrows in the viewport.
        preview_resolution: Arrows drawn along X, Y and Z (drawing only), at
            the current frame. Refused while visualize is off.
        new_script: Create and choose a Text holding the template, like New
            Script. Not with script_text; script_source replaces the template.
    """
    if (
        collection is None and script_text is None and script_source is None
        and visualize is None and preview_resolution is None
        and not new_script
    ):
        raise MCPError(
            "Nothing to set: pass one or more of collection, script_text, "
            "script_source, new_script, visualize, preview_resolution "
            "(get_force_field_settings reads them)"
        )
    state = get_addon_data(bpy.context.scene).state
    chosen_collection, chosen_text = _checked_settings(
        state, collection, script_text, script_source, visualize,
        preview_resolution, new_script)

    if collection is not None:
        state.force_field_collection = chosen_collection
    if preview_resolution is not None:
        state.force_field_preview_resolution = [int(v) for v in preview_resolution]
    if script_text is not None:
        state.force_field_script = chosen_text
    if new_script:
        bpy.ops.scene.force_field_new_script()
    if script_source is not None:
        text = state.force_field_script
        if text is None:
            text = bpy.data.texts.new("force_field.py")
            state.force_field_script = text
        text.from_string(script_source)
    if visualize is not None:
        state.force_field_visualize = visualize
    return {"settings": _settings(state)}


# [feature] tool:check_force_field_script
@mcp_handler
def check_force_field_script():
    """Ask the server to compile the force field script, without a Transfer.

    Returns at once.
    The answer appears in get_force_field_settings under `check` (ok, plus summary, or error with line).
    Needs a running server connection and a chosen script.
    """
    from ...core import force_field as ff
    from ...core.facade import communicator as com
    from ...ui.dynamics.force_field_ops import check_unavailable_reason

    reason = check_unavailable_reason(bpy.context)
    if reason:
        raise MCPError(reason)
    if ff.check_state()["running"]:
        # A second request is dropped, and the answer that arrives belongs to
        # the text the first one sent.
        raise MCPError(
            "A check is already running; read its answer with "
            "get_force_field_settings and call again once check_running is false"
        )
    text = get_addon_data(bpy.context.scene).state.force_field_script
    try:
        ff.request_check(com.channel_opener(), text.as_string(), text.name)
    except RuntimeError as e:
        raise MCPError(str(e)) from e
    return {"message": "check started"}


def _require_targets_shown(scene, state, source) -> None:
    """Refuse to narrow a source the Force Fields box offers no groups for:
    the script with none chosen, an object it does not list, and a field it
    lists as one that cannot be sent."""
    from ...core import force_field as ff
    from ...models import force_field_targets as targets
    from ...ui.dynamics import force_field_status

    if source == targets.SCRIPT:
        if state.force_field_script is None:
            _refuse_unshown(
                ["SCRIPT"], "while a force field script is chosen",
                "choose one with set_force_field_settings first",
            )
        return
    if source not in ff.field_objects(scene, state):
        _refuse_unshown(
            [source.name], "for the field objects the Force Fields box lists",
            "it lists those of the scene, or of its chosen collection",
        )
    refusal = force_field_status.static_refusal(source)
    if refusal is not None:
        _refuse_unshown(
            [source.name], "for a field Transfer can send", str(refusal))


# [node] force_field_target
# [feature] tool:set_force_field_targets
@mcp_handler
def set_force_field_targets(source: str, group_uuids: Optional[list[str]] = None):
    """Point a force field source at every simulated group, or at chosen groups.

    Sources reach every group by default.
    Narrowed, they push only the named groups' objects.
    Static groups are refused, since colliders ignore force fields.
    Linked or library-override field objects cannot be narrowed.
    Narrowing is also refused for SCRIPT with no script chosen.
    It is refused too for fields outside the chosen collection, or that Transfer cannot send.
    Null (every group) is always accepted.

    Args:
        source: A force field object's name, or "SCRIPT" for the script
        group_uuids: The groups to push, by uuid; null or omitted for every group
    """
    from ...models import force_field_targets as targets

    scene = bpy.context.scene
    state = get_addon_data(scene).state
    try:
        resolved = targets.resolve_source(state, source)
        if group_uuids is not None:
            _require_targets_shown(scene, state, resolved)
        targets.set_targets(scene, state, resolved, group_uuids)
    except ValueError as e:
        raise MCPError(str(e)) from None
    return {"source": source,
            "groups": targets.target_group_uuids(state, resolved)}
