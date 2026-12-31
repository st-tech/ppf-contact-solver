# License: GPL-3.0-or-later
"""General Blender operation handlers using the decorator system.

This module contains MCP handlers for basic Blender operations like scene management,
object creation, material handling, and other general Blender functionality.
"""

import functools
import io
import os
import sys

from typing import Literal, Optional

import bmesh  # pyright: ignore
import bpy  # pyright: ignore

from mathutils import Vector  # pyright: ignore

from ..core.image_check import incomplete_image
from ..core.replace_file import replacing
from ..core.utils import redraw_all_windows
from ..models.groups import get_addon_data
from .decorators import MCPError, ValidationError, mcp_handler, refuse_long_name, refuse_unreadable_name
from .undo_steps import mark_written, note_history_moved

_PENDING_CURVE_BUILDERS: dict[str, object] = {}
# Builders a file load or an undo took away, so their next call says why.
_DROPPED_CURVE_BUILDERS: set[str] = set()


def _require_curve_builder(name: str):
    builder = _PENDING_CURVE_BUILDERS.get(name)
    if builder is None:
        if name in _DROPPED_CURVE_BUILDERS:
            raise MCPError(
                f"The pending curve builder '{name}' was discarded: a file was "
                "loaded, or an edit undone or redone, after create_curve. Call "
                "create_curve again."
            )
        raise MCPError(
            f"No pending curve builder named '{name}'. Call create_curve first."
        )
    # Its curve has no object yet, so Purge Unused Data or a script can take it.
    if not any(c.session_uid == builder._curve_uid for c in bpy.data.curves):
        del _PENDING_CURVE_BUILDERS[name]
        raise MCPError(
            f"The curve of the pending builder '{name}' was removed from the "
            "file (it had no object yet, so purging unused data takes it). "
            "Call create_curve again."
        )
    return builder


@bpy.app.handlers.persistent
def _on_history_moved(*_):
    note_history_moved()
    # A builder holds a pointer to a curve datablock, which none of these
    # keeps valid.
    _DROPPED_CURVE_BUILDERS.update(_PENDING_CURVE_BUILDERS)
    _PENDING_CURVE_BUILDERS.clear()


def _history_handler_lists():
    handlers = bpy.app.handlers
    return (handlers.load_post, handlers.undo_post, handlers.redo_post)


def register_handlers():
    unregister_handlers()
    for handler_list in _history_handler_lists():
        handler_list.append(_on_history_moved)


def unregister_handlers():
    # By name, so one left by an earlier copy of this module goes too.
    for handler_list in _history_handler_lists():
        for handler in list(handler_list):
            if getattr(handler, "__name__", "") == _on_history_moved.__name__:
                handler_list.remove(handler)


def _coerce_curve_points(points: list[list[float]]) -> list[tuple[float, float, float]]:
    coerced: list[tuple[float, float, float]] = []
    for index, point in enumerate(points):
        if len(point) != 3:
            raise ValidationError(
                f"points[{index}] must contain exactly 3 coordinates; got {len(point)}"
            )
        try:
            coerced.append((float(point[0]), float(point[1]), float(point[2])))
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"points[{index}] must contain numeric coordinates"
            ) from exc
    return coerced


# The most characters of a script's output the reply carries (and the most the
# capture holds in memory while the script runs: a loop printing for a minute
# would otherwise fill the memory of the Blender process and then the reply).
MAX_SCRIPT_OUTPUT_CHARS = 1_000_000


class _CappedOutput(io.TextIOBase):
    """Standard output of a script: keeps the first *limit* characters and
    counts the rest, so a script that prints without end costs no memory."""

    def __init__(self, limit: int):
        super().__init__()
        self._limit = limit
        self._parts: list[str] = []
        self._kept = 0
        self.dropped = 0

    def writable(self) -> bool:
        return True

    def write(self, text) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        room = self._limit - self._kept
        if room > 0:
            piece = text[:room]
            self._parts.append(piece)
            self._kept += len(piece)
        self.dropped += max(0, len(text) - max(room, 0))
        return len(text)

    def getvalue(self) -> str:
        text = "".join(self._parts)
        if self.dropped:
            text += (
                f"\n[output truncated: the first {self._limit} characters are "
                f"kept and {self.dropped} more were dropped]\n"
            )
        return text


# [node] action.run_python_script
# [feature] tool:run_python_script
@mcp_handler(
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True,
    }
)
def run_python_script(code: str):
    """Run Python code in Blender, with bpy, bmesh, mathutils and Vector bound.

    Args:
        code: Python code to execute in Blender context.

    Returns `output` and `has_output`.

    - `output`: what the code printed, or an empty string; standard error is not captured.
    - `has_output`: false for a script that wrote nothing.
    - Output past 1,000,000 characters is dropped. A last line says how many, and `output_truncated` is true.

    A script that raises, or calls sys.exit, is an error reply naming the exception.
    Its `output` still holds what it printed before.
    """
    # Compiled before anything runs: code that does not parse is refused, and
    # a refused call leaves no undo step.
    try:
        compiled = compile(code, "<run_python_script>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise ValidationError(f"code does not compile: {exc}") from exc

    # Capture stdout to return any printed output
    old_stdout = sys.stdout
    captured_output = _CappedOutput(MAX_SCRIPT_OUTPUT_CHARS)
    sys.stdout = captured_output

    try:
        # Create a safe execution environment with common Blender modules
        exec_globals = {
            "__builtins__": __builtins__,
            "bpy": bpy,
            "bmesh": bmesh,
            "mathutils": __import__("mathutils"),
            "Vector": Vector,
        }

        # Execute the code. What it writes stays however it ends.
        mark_written()
        exec(compiled, exec_globals)

        # Get any printed output
        output = captured_output.getvalue()

        return {
            "message": "Python script executed successfully",
            "output": output,
            "has_output": bool(output),
            "output_truncated": captured_output.dropped > 0,
            "success": True,
        }

    except BaseException as e:  # noqa: BLE001 - sys.exit() must not quit Blender
        # Set a top-level "status": "error" so the mcp_handler wrapper passes
        # the dict through unchanged (it checks for "status") and the MCP client
        # sees status='error'. Returning the dict (instead of raising MCPError)
        # preserves the captured pre-exception stdout, which the bare raise path
        # would discard.
        return {
            "status": "error",
            "message": f"Python script execution failed: {type(e).__name__}: {e}",
            "output": captured_output.getvalue(),
            "error": str(e),
        }

    finally:
        # Restore stdout
        sys.stdout = old_stdout


# The image format each suffix capture_viewport_image takes is written as.
_CAPTURE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


def _find_viewport_area():
    """The first 3D viewport area of the active screen, or None. With no
    window (``bpy.context.screen`` is None) the first window's screen."""
    screen = bpy.context.screen
    if screen is None:
        windows = bpy.context.window_manager.windows
        if not windows:
            return None
        screen = windows[0].screen
    for area in screen.areas:
        if area.type == "VIEW_3D":
            return area
    return None


# [node] action.capture_viewport_image
# [feature] tool:capture_viewport_image
@mcp_handler
def capture_viewport_image(filepath: str, max_size: int = 800):
    """Save a picture of the 3D viewport's objects to a file.

    Leaves out what the add-on draws over them, such as the Flow View, pins and
    arrows. save_flow_pictures saves the view with the flow.
    Needs a window with an OpenGL context, so Blender run with --background refuses it.

    Args:
        filepath: Target file ending in .png, .jpg or .jpeg, which picks the format.
            Its folder must exist. Absolute, '~' for home, or '//' beside a saved
            .blend. Other relative paths are refused.
        max_size: Largest dimension in pixels, at least 4.
    """
    viewport_area = _find_viewport_area()
    if viewport_area is None:
        raise MCPError("No 3D viewport found")
    if viewport_area.width < 1 or viewport_area.height < 1:
        raise MCPError(
            "The 3D viewport has no visible size "
            f"({viewport_area.width} x {viewport_area.height} pixels), so "
            "there is nothing to capture. Enlarge or unhide the area."
        )

    file_format = _CAPTURE_FORMATS.get(os.path.splitext(filepath)[1].lower())
    if file_format is None:
        raise MCPError(
            f"filepath must end in {', '.join(_CAPTURE_FORMATS)}, got {filepath!r}"
        )
    # Blender refuses an image smaller than 4 pixels by clamping it silently.
    if max_size < 4:
        raise MCPError(f"max_size must be at least 4, got {max_size}")
    from .handlers._helpers import output_path

    resolved = output_path(filepath)
    if not os.path.isdir(os.path.dirname(resolved)):
        raise MCPError(
            f"Destination directory does not exist: {os.path.dirname(resolved)}"
        )

    # A viewport render needs an OpenGL context, which Blender --background has not.
    if bpy.app.background:
        raise MCPError(
            "capture_viewport_image needs a window with an OpenGL context; "
            "Blender is running in background mode (--background)"
        )

    # Set up render settings for viewport screenshot
    render = bpy.context.scene.render
    image = render.image_settings
    saved = [
        (render, name, getattr(render, name))
        for name in ("filepath", "resolution_x", "resolution_y",
                     "resolution_percentage", "use_file_extension")
    ]
    # A scene set to write video holds media_type VIDEO, which offers no
    # image format; it is restored after the format it constrains.
    saved += [(image, name, getattr(image, name))
              for name in ("media_type", "file_format")]

    try:
        # Calculate resolution maintaining aspect ratio
        current_x = viewport_area.width
        current_y = viewport_area.height

        if current_x > current_y:
            new_x = min(max_size, current_x)
            new_y = max(4, int((current_y / current_x) * new_x))
        else:
            new_y = min(max_size, current_y)
            new_x = max(4, int((current_x / current_y) * new_y))

        render.use_file_extension = False
        render.resolution_x = new_x
        render.resolution_y = new_y
        render.resolution_percentage = 100
        image.media_type = "IMAGE"
        image.file_format = file_format

        # Rendered beside the destination and put in its place only once
        # whole: Blender writes the image into the file it is given, so a
        # write that failed part way left a truncated image where the
        # previous one was.
        try:
            with replacing(resolved) as staged:
                render.filepath = staged
                # Override context to render from 3D viewport
                with bpy.context.temp_override(area=viewport_area):
                    bpy.ops.render.opengl(write_still=True)
                if not os.path.isfile(staged):
                    raise MCPError(
                        f"Blender wrote no image at {resolved}; the file "
                        "there, if any, is as it was"
                    )
                # Blender answers FINISHED for an image it could not write
                # to the end, so the staged file is read for its end.
                cut_short = incomplete_image(staged)
                if cut_short is not None:
                    raise MCPError(
                        f"{cut_short}; {resolved} was not replaced and is as it was"
                    )
        except OSError as e:
            raise MCPError(f"{e}; nothing was written") from e

        return {
            "message": f"Viewport screenshot saved to '{resolved}'",
            "filepath": resolved,
            "resolution": [new_x, new_y],
            "max_size": max_size,
        }

    finally:
        # Restore original render settings
        for owner, name, value in saved:
            setattr(owner, name, value)


# ============================================================================
# Curve Construction
# ============================================================================


# The widest tube radius create_curve takes, in scene units: the top of the
# slider Blender gives Curve.bevel_depth.
MAX_BEVEL_DEPTH = 100.0


# [node] action.create_curve
# [feature] tool:create_curve
@mcp_handler
def create_curve(
    name: str,
    bevel_depth: float = 0.0,
    bevel_resolution: int = 2,
    resolution_u: int = 4,
    dimensions: Literal["3D", "2D"] = "3D",
    clear_existing: bool = True,
):
    """Create a pending curve builder for ROD-scene authoring.

    Args:
        name: Object name for the curve to be finalized later.
        bevel_depth: Tube radius for viewport display, 0 to 100.
        bevel_resolution: Tube cross-section subdivisions.
        resolution_u: Spline interpolation resolution.
        dimensions: Curve dimensions, "3D" or "2D".
        clear_existing: Remove a same-name curve now. A same-name object that is
            not a curve, or a curve in a simulation group, is refused and kept.
            Rename or delete it first.
    """
    from ..ops.api.curve import _CurveBuilder

    # The name rule is the builder's as well (ops/api/curve.py), which a
    # script's solver.create_curve meets; it is asked here first, naming the
    # argument, as every tool that writes a name does.
    # Blender names an unnamed object "Object", which is not the name asked for.
    if not name:
        raise ValidationError("name cannot be empty")
    refuse_unreadable_name("name", name)
    refuse_long_name("name", name, "ID")
    # Blender stores a negative radius, which inverts the tube, and a radius of
    # kilometres without complaint, so the range is stated here.
    if not (isinstance(bevel_depth, (int, float))
            and not isinstance(bevel_depth, bool)
            and 0.0 <= bevel_depth <= MAX_BEVEL_DEPTH):
        raise ValidationError(
            f"bevel_depth must be within [0, {MAX_BEVEL_DEPTH:g}], "
            f"got {bevel_depth!r}"
        )
    try:
        builder = _CurveBuilder(
            name,
            bevel_depth=float(bevel_depth),
            bevel_resolution=int(bevel_resolution),
            resolution_u=int(resolution_u),
            dimensions=str(dimensions),
            clear_existing=bool(clear_existing),
        )
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    replaced = _PENDING_CURVE_BUILDERS.get(name)
    if replaced is not None:
        # The builder this one replaces holds a curve no object ever used;
        # left behind it would keep the name, and the new curve would be
        # finalized as "<name>.001". Found by session_uid, since a script may
        # have removed it already.
        for unused in [c for c in bpy.data.curves
                       if c.session_uid == replaced._curve_uid and c.users == 0]:
            bpy.data.curves.remove(unused)
            builder._curve.name = name
    _PENDING_CURVE_BUILDERS[name] = builder
    _DROPPED_CURVE_BUILDERS.discard(name)
    return {
        "message": f"Created pending curve builder '{name}'",
        "curve_name": name,
        "bevel_depth": float(bevel_depth),
        "bevel_resolution": int(bevel_resolution),
        "resolution_u": int(resolution_u),
        "dimensions": str(dimensions),
        "clear_existing": bool(clear_existing),
    }


# [node] action.add_curve_spline
# [feature] tool:add_curve_spline
@mcp_handler
def add_curve_spline(name: str, points: list[list[float]], closed: bool = False):
    """Append a Bezier spline to a pending curve builder.

    A spline needs at least two control points, each exactly [x, y, z]. Returns
    `spline_index` (zero-based, used by set_curve_material), `point_count` and `closed`.

    Args:
        name: Curve builder name passed to create_curve.
        points: List of at least two [x, y, z] control points.
        closed: Make the spline cyclic.
    """
    builder = _require_curve_builder(name)
    coerced_points = _coerce_curve_points(points)
    if len(coerced_points) < 2:
        raise ValidationError(
            "add_curve_spline needs at least 2 control points in points; "
            f"got {len(coerced_points)}"
        )
    try:
        spline_index = builder.add_spline(coerced_points, closed=bool(closed))
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return {
        "message": f"Added spline {spline_index} to pending curve '{name}'",
        "curve_name": name,
        "spline_index": spline_index,
        "point_count": len(coerced_points),
        "closed": bool(closed),
    }


# [node] action.set_curve_material
# [feature] tool:set_curve_material
@mcp_handler
def set_curve_material(
    name: str,
    spline_index: int,
    material_name: str,
    create_if_missing: bool = False,
):
    """Bind a Blender material to a spline on a pending curve builder.

    Args:
        name: Curve builder name passed to create_curve.
        spline_index: Spline index returned by add_curve_spline.
        material_name: Existing Blender material name.
        create_if_missing: Create the material when it does not exist.
    """
    builder = _require_curve_builder(name)
    if not material_name:
        raise ValidationError("material_name cannot be empty")
    # Before a material is created, so a refused call leaves none behind.
    try:
        builder.check_spline_index(int(spline_index))
    except IndexError as exc:
        raise ValidationError(str(exc)) from exc
    material = bpy.data.materials.get(material_name)
    if material is None and create_if_missing:
        refuse_unreadable_name("material_name", material_name)
        refuse_long_name("material_name", material_name, "ID")
        material = bpy.data.materials.new(material_name)
    if material is None:
        raise MCPError(
            f"Material '{material_name}' not found. "
            "Pass create_if_missing=true to create it."
        )
    builder.set_material(int(spline_index), material)
    return {
        "message": f"Bound material '{material_name}' to spline {spline_index}",
        "curve_name": name,
        "spline_index": spline_index,
        "material_name": material_name,
    }


# [node] action.finalize_curve
# [feature] tool:finalize_curve
@mcp_handler
def finalize_curve(name: str):
    """Finalize a pending curve builder, link it to the scene, and return the object.

    Args:
        name: Curve builder name passed to create_curve.
    """
    builder = _require_curve_builder(name)
    try:
        obj = builder.finalize()
    except RuntimeError as exc:
        raise MCPError(str(exc)) from exc
    _PENDING_CURVE_BUILDERS.pop(name, None)
    return {
        "message": f"Finalized curve '{obj.name}'",
        "curve_name": name,
        "object_name": obj.name,
        "object_type": obj.type,
        "spline_count": len(obj.data.splines),
    }


# ============================================================================
# UI Element Status Functions
# ============================================================================

# The categories this tool reports under. Operators are grouped by the module
# that registers them; properties are grouped by _categorize_state_property
# and by the property group they live on.
_UI_CATEGORIES = frozenset({"solver", "dynamics", "client", "debug", "nodes"})


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_ui_element_status
@mcp_handler
def get_ui_element_status(
    element_type: Literal["operator", "property", "all"] = "all",
    element_name: Optional[str] = None,
    category: Optional[Literal["solver", "dynamics", "client", "debug", "nodes"]] = None,
):
    """Get add-on UI elements: whether operators are clickable, and property values.

    - Operator: `clickable` is its poll, asked with no viewport button under the
      cursor. When false, `unavailable_reason` holds the greyed button's tooltip,
      if it has one.
    - Property: its value and `type`. Types are bool, int, float, string,
      file_path, enum, enum_flag (flags set), color, float_vector, int_vector,
      bool_vector, pointer (datablock name or null) and collection.
    - Group properties are named group_<group uuid>_<property>.

    Args:
        element_type: "operator", "property" or "all".
        element_name: One operator (class name or bl_idname) or property, as this
            tool reports it. Optional; an unknown name is an error.
        category: "solver", "dynamics", "client", "debug" or "nodes".
    """
    result = {"operators": [], "properties": []}

    # Validate element_type
    if element_type not in ["operator", "property", "all"]:
        raise ValidationError("element_type must be 'operator', 'property', or 'all'")

    # An empty name is no element: read as "no filter" it would answer with
    # every element for a call that named one.
    if element_name is not None and not element_name.strip():
        raise ValidationError(
            "element_name is empty; leave it out to read every element"
        )

    # An unrecognized category would filter everything out and report an empty
    # list, which reads as "this surface is empty" rather than "you asked for
    # something that does not exist".
    if category is not None and category not in _UI_CATEGORIES:
        raise ValidationError(
            f"category must be one of {', '.join(sorted(_UI_CATEGORIES))}; "
            f"got {category!r}"
        )

    try:
        # Get operators if requested
        if element_type in ["operator", "all"]:
            operators = _get_operator_status(element_name, category)
            result["operators"] = operators

        # Get properties if requested
        if element_type in ["property", "all"]:
            properties = _get_property_status(element_name, category)
            result["properties"] = properties

        if element_name is not None and not result["operators"] and not result["properties"]:
            raise ValidationError(
                f"no {'element' if element_type == 'all' else element_type} "
                f"named {element_name!r}"
                + (f" in category {category!r}" if category else "")
            )

        return {
            "elements": result,
            "total_operators": len(result["operators"]),
            "total_properties": len(result["properties"]),
        }

    except ValidationError:
        raise
    except Exception as e:
        raise MCPError(f"Failed to get UI element status: {str(e)}") from e


def _first_paragraph(doc: Optional[str]) -> str:
    """The first paragraph of *doc* on one line: the sentence a docstring wraps
    over several lines is one sentence, not a first line that stops mid-way."""
    if not doc:
        return ""
    paragraph = doc.strip().split("\n\n", 1)[0]
    return " ".join(paragraph.split())


def _poll_refusal(operator_class, op) -> Optional[str]:
    """The reason a refused poll gave, which the panel shows as the greyed
    button's tooltip, or None when the poll named none.

    An operator names the reason by ``cls.poll_message_set(message)`` inside
    its poll, and Blender keeps it for the tooltip alone. The poll is asked
    again with that call answered by a recorder on the class itself, which is
    taken off again whatever the poll does.
    """
    if "poll_message_set" in operator_class.__dict__:
        return None
    heard: list[str] = []
    operator_class.poll_message_set = staticmethod(
        lambda message, *_rest: heard.append(str(message))
    )
    try:
        op.poll()
    finally:
        del operator_class.poll_message_set
    return heard[-1] if heard else None


def _get_operator_status(
    element_name: Optional[str], category: Optional[str]
) -> list[dict]:
    """Get status of all operators with poll method results."""
    operators = []

    # Import UI modules to discover operators
    try:
        from ..ui import (
            addon_ops,
            connection_ops,
            debug_ops,
            dynamics,
            examples,
            geometry_cleanup_ops,
            install_ops,
            jupyter_ops,
            main_panel,
            mcp_ops,
            solver,
            solver_control_ops,
        )
        from ..nodes import editor as node_editor
        from ..nodes import nozzle as node_nozzle
        from ..nodes import widgets as node_widgets
        from ..ui.dynamics import (
            flow_picture, fluid_sim_ops, force_field_ops, material_map_ops, nozzle_view, start_frame_ops,
            removed_pins, statistics, tailor_mode, tailor_panel,
        )
        from ..mesh_ops import (
            angle_map_ops,
            arrange_ops,
            cleaning_ops,
            fasten_ops,
            finished_ops,
            fold_ops,
            hold_ops,
            geometry_ref_ops,
            intersection_ops,
            merge_ops,
            refine_ops,
            seam_ops,
            shell_intersection_ops,
            snap_ops,
            stitch_line_ops,
            stitch_ops,
            tack_ops,
            turn_edge_ops,
            utility_ops,
        )

        # Every module that registers operators, grouped under the categories
        # this tool advertises. A category that named no module would report an
        # empty list for a surface that exists, so the table covers each.
        # `material_map_ops`, `force_field_ops` and `statistics` are named
        # explicitly because `ui.dynamics` does not re-export them, and the
        # Mesh Repair operators live outside `ui` altogether, so reaching any
        # of them through a package would report their operators as absent.
        # bl_mcp_operator_coverage G holds this table to every operator Blender
        # registered for the add-on.
        operator_modules = {
            "solver": (solver, solver_control_ops, jupyter_ops, main_panel, examples),
            "dynamics": (
                dynamics, geometry_cleanup_ops, material_map_ops, force_field_ops, fluid_sim_ops,
                nozzle_view, flow_picture, removed_pins,
                start_frame_ops, statistics, cleaning_ops, geometry_ref_ops, intersection_ops,
                angle_map_ops, arrange_ops, fasten_ops, finished_ops, fold_ops, hold_ops, merge_ops, refine_ops, seam_ops, shell_intersection_ops, snap_ops,
                stitch_line_ops, stitch_ops, tack_ops, turn_edge_ops, utility_ops, tailor_mode, tailor_panel,
            ),
            "client": (connection_ops, install_ops),
            "debug": (debug_ops, mcp_ops, addon_ops),
            "nodes": (node_editor, node_widgets, node_nozzle),
        }

        # One operator is reported once, whichever module exposes it.
        seen_idnames = set()

        for module_name, modules in operator_modules.items():
            # Skip if category filter doesn't match
            if category and category != module_name:
                continue

            for module in modules:
                # Get all operator classes from the module
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)

                    # Check if it's an operator class. Asked of the whole
                    # ancestry: the mesh repairs derive from a shared base
                    # class, so their direct base is not named Operator.
                    if isinstance(attr, type) and issubclass(attr, bpy.types.Operator):
                        # Report a class only from the module or package that
                        # OWNS it. A package owns what its submodules define,
                        # which is how `ui.dynamics` covers its operator
                        # modules; a module that merely imports a sibling's
                        # operator for its own use does not, which is what
                        # keeps one operator from being reported several times
                        # under whichever category was scanned first.
                        owner = getattr(attr, "__module__", "")
                        if not owner.startswith(module.__name__):
                            continue
                        # A shared base class (the mesh cleaners have one)
                        # names no operator, and Blender never registered it.
                        idname = getattr(attr, "bl_idname", None)
                        if not idname or idname in seen_idnames:
                            continue
                        seen_idnames.add(idname)

                        # Skip if element_name filter doesn't match
                        if element_name and element_name not in (attr_name, idname):
                            continue

                        op_info = {
                            "name": attr_name,
                            "bl_idname": idname,
                            "description": _first_paragraph(attr.__doc__),
                            "category": module_name,
                        }

                        # Blender's own answer: it runs the poll, and an
                        # operator without one is always available.
                        namespace, _, op_name = idname.partition(".")
                        try:
                            op = getattr(getattr(bpy.ops, namespace), op_name)
                            op_info["clickable"] = bool(op.poll())
                        except Exception as poll_error:
                            op_info["clickable"] = False
                            op_info["poll_error"] = str(poll_error)
                        else:
                            if not op_info["clickable"]:
                                reason = _poll_refusal(attr, op)
                                if reason:
                                    op_info["unavailable_reason"] = reason

                        operators.append(op_info)

    except Exception as e:
        raise MCPError(f"Failed to discover operators: {str(e)}") from e

    return operators


def _get_property_status(
    element_name: Optional[str], category: Optional[str]
) -> list[dict]:
    """Get current values of scene properties by dynamically discovering them."""
    properties = []

    try:
        scene = bpy.context.scene

        # Dynamically discover State properties (solver/debug categories)
        addon_data = get_addon_data(scene)
        if addon_data and hasattr(addon_data, "state"):
            properties.extend(_discover_property_group_properties(
                addon_data.state, "state",
                _property_rows(addon_data.state, _categorize_state_property, category), element_name))

        # Dynamically discover SSH State properties (client category)
        if addon_data and hasattr(addon_data, "ssh_state"):
            properties.extend(_discover_property_group_properties(
                addon_data.ssh_state, "ssh_state",
                _property_rows(addon_data.ssh_state, lambda name: "client", category), element_name))

        # Dynamically discover Object group properties (dynamics category)
        if category in [None, "dynamics"]:
            from ..models.groups import iterate_active_object_groups

            rows = None
            for i, group in enumerate(iterate_active_object_groups(scene)):
                # Read-only: never call ensure_uuid() here; this runs in
                # a timer context where ID-property writes are forbidden.
                group_uuid = group.uuid if group.uuid else f"idx{i}"
                # Every group has the same properties.
                rows = rows or _property_rows(group, lambda name: "dynamics", category)
                properties.extend(_discover_property_group_properties(
                    group, f"group_{group_uuid}", rows, element_name))

    except Exception as e:
        raise MCPError(f"Failed to get property values: {str(e)}") from e

    return properties


def _property_rows(prop_group, categorize_func, category: Optional[str]) -> list[tuple]:
    """``(name, reader, type, category)`` of every RNA property of a PropertyGroup
    that is in *category*. *reader* turns its value into JSON terms, or is None
    when the value is one already."""
    rows = []
    for prop_info in prop_group.bl_rna.properties:
        attr_name = prop_info.identifier
        own = categorize_func(attr_name)
        if attr_name == "rna_type" or category and own != category:
            continue
        kind = _get_blender_rna_property_type(prop_info)
        plain = kind in ("bool", "int", "float", "string", "file_path", "enum")
        reader = None if plain else functools.partial(_serialize_property_value, prop_info)
        rows.append((attr_name, reader, kind, own))
    return rows


def _discover_property_group_properties(
    prop_group, prefix: str, rows: list[tuple], element_name: Optional[str]
) -> list[dict]:
    """The properties *rows* of a PropertyGroup, with their values and types: all
    of them, or the one reported as *element_name*."""
    properties = []
    for attr_name, reader, kind, category in rows:
        name = f"{prefix}_{attr_name}"
        if element_name and name != element_name:
            continue
        value = getattr(prop_group, attr_name)
        properties.append({
            "name": name,
            "value": reader(value) if reader else value,
            "type": kind,
            "category": category,
        })
    return properties


def _get_blender_rna_property_type(prop_info) -> str:
    """The type string for a Blender RNA property."""
    if prop_info.type == "ENUM":
        return "enum_flag" if prop_info.is_enum_flag else "enum"
    if prop_info.type == "STRING":
        return "file_path" if prop_info.subtype == "FILE_PATH" else "string"
    if prop_info.type in ("COLLECTION", "POINTER"):
        return prop_info.type.lower()
    scalar = {"BOOLEAN": "bool", "INT": "int", "FLOAT": "float"}[prop_info.type]
    if not prop_info.is_array:
        return scalar
    if prop_info.subtype in ("COLOR", "COLOR_GAMMA"):
        return "color"
    return f"{scalar}_vector"


def _array_values(value):
    """An RNA array, or a vector or matrix of them, as nested lists."""
    if isinstance(value, bool | int | float):
        return value
    return [_array_values(item) for item in value]


def _serialize_property_value(prop_info, value):
    """A property's value in JSON terms."""
    if prop_info.type == "POINTER":
        return None if value is None else getattr(value, "name", "")
    if prop_info.type == "COLLECTION":
        entries = []
        for item in value:
            entry = {"type": type(item).__name__}
            if hasattr(item, "name"):
                entry["name"] = item.name
            if getattr(item, "uuid", ""):
                entry["uuid"] = item.uuid
            entries.append(entry)
        return entries
    if prop_info.type == "ENUM":
        return sorted(value) if prop_info.is_enum_flag else value
    if prop_info.type != "STRING" and prop_info.is_array:
        return _array_values(value)
    return value


def _categorize_state_property(prop_name: str) -> str:
    """Categorize state properties into solver or debug categories."""
    debug_props = {
        "server_script",
        "shell_command",
        "mcp_port",
        "max_console_lines",
        "use_shell",
        "data_size",
        "log_file_path",
        "reload_port",
        "uuid_migration_result",
    }
    return "debug" if prop_name in debug_props else "solver"


# ============================================================================
# UI Management Functions
# ============================================================================


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_average_edge_length
@mcp_handler
def get_average_edge_length(object_name: str):
    """Compute the average edge length of a mesh object.

    Args:
        object_name: Name of the mesh object to analyze
    """
    # Get the object from the scene
    obj = bpy.data.objects.get(object_name)

    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")

    if obj.type != "MESH":
        raise MCPError(
            f"Object '{object_name}' is not a mesh object (type: {obj.type})"
        )

    from ..core.uuid_registry import get_object_uuid
    obj_uuid = get_object_uuid(obj)  # read-only: timer context forbids ID writes
    # In Edit Mode the mesh holds what it held on entering it.
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    mesh = obj.data

    if len(mesh.edges) == 0:
        return {
            "object_name": object_name,
            "object_uuid": obj_uuid,
            "average_edge_length": 0.0,
            "total_edges": 0,
            "message": "Object has no edges",
        }

    # Edge lengths in world space, read in bulk: a Python loop over the edges
    # held Blender's main thread for seconds on a mesh of a million vertices.
    import numpy as np

    matrix = np.array(obj.matrix_world, dtype=np.float64)
    local = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", local)
    world = local.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T
    ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    total_edge_length = float(
        np.linalg.norm(world[ends[:, 1]] - world[ends[:, 0]], axis=1).sum())

    average_length = total_edge_length / len(mesh.edges)

    return {
        "object_name": object_name,
        "object_uuid": obj_uuid,
        "average_edge_length": average_length,
        "total_edges": len(mesh.edges),
        "total_vertices": len(mesh.vertices),
        "message": f"Average edge length computed for '{object_name}'",
    }


# The object types the encoder measures a contact length over.
_MEASURED_TYPES = ("MESH", "CURVE", "CURVES")


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_object_bounding_box_diagonal
@mcp_handler
def get_object_bounding_box_diagonal(object_name: str):
    """Compute an object's bounding box diagonals.

    The two values can differ for a rotated mesh:

    - ``largest_diagonal_distance``: world-space box around the local bounding
      box corners. Rotation enlarges it.
    - ``contact_length_diagonal``: world-space box around the object's vertices
      or points. A curve uses its bounding box corners.

    A relative-mode group multiplies ``contact_length_diagonal`` by Contact Gap
    Ratio and Contact Offset Ratio. Use it to predict the gap and offset.

    Args:
        object_name: A mesh, curve or hair curves object. Others are refused.
    """
    # Get the object from the scene
    obj = bpy.data.objects.get(object_name)

    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")
    # What no group can hold has no extent to measure: its box is its own
    # location, and the encoder's contact length for it is only the floor.
    if obj.type not in _MEASURED_TYPES:
        raise MCPError(
            f"Object '{object_name}' is not a mesh, curve or hair curves "
            f"object (type: {obj.type}), so it has no extent to measure"
        )

    from ..core.uuid_registry import get_object_uuid
    obj_uuid = get_object_uuid(obj)  # read-only: timer context forbids ID writes

    # In Edit Mode the mesh holds what it held on entering it, and the
    # object's bounding box is that of the last evaluation.
    if obj.mode == "EDIT" and obj.type == "MESH":
        obj.update_from_editmode()
        bpy.context.view_layer.update()

    # Get bounding box in local coordinates
    bbox_corners = [Vector(corner) for corner in obj.bound_box]

    # Transform to world coordinates
    world_mat = obj.matrix_world
    world_bbox_corners = [world_mat @ corner for corner in bbox_corners]

    # Find min and max coordinates for each axis
    min_x = min(corner.x for corner in world_bbox_corners)
    max_x = max(corner.x for corner in world_bbox_corners)
    min_y = min(corner.y for corner in world_bbox_corners)
    max_y = max(corner.y for corner in world_bbox_corners)
    min_z = min(corner.z for corner in world_bbox_corners)
    max_z = max(corner.z for corner in world_bbox_corners)

    # Calculate bounding box dimensions
    width = max_x - min_x
    height = max_y - min_y
    depth = max_z - min_z

    # Calculate the main diagonal (3D diagonal of the bounding box)
    diagonal_distance = (Vector((width, height, depth))).length

    # The length the encoder sizes this object's contact distances from, asked
    # of the encoder itself so the two cannot drift apart.
    from ..core.encoder.mesh import compute_object_bounding_box_diagonal
    contact_length_diagonal = compute_object_bounding_box_diagonal(obj)

    return {
        "object_name": object_name,
        "object_uuid": obj_uuid,
        "bounding_box": {
            "min": [min_x, min_y, min_z],
            "max": [max_x, max_y, max_z],
            "center": [(min_x + max_x) / 2, (min_y + max_y) / 2, (min_z + max_z) / 2],
            "dimensions": [width, height, depth],
        },
        "largest_diagonal_distance": diagonal_distance,
        "contact_length_diagonal": contact_length_diagonal,
        "message": f"Bounding box diagonal computed for '{object_name}'",
    }


# [node] action.refresh_ui
# [feature] tool:refresh_ui
@mcp_handler
def refresh_ui():
    """Redraw Blender's UI after programmatic changes."""
    import bpy  # pyright: ignore

    # Every area of every window: the current screen is None with no window.
    redraw_all_windows()

    return "UI refresh completed successfully"
