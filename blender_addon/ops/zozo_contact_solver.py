# License: GPL-3.0-or-later
"""Auto-generated bpy.ops.zozo_contact_solver.* operators from MCP handler registry.

This module dynamically creates Blender operator classes for every registered
MCP handler, making them callable as bpy.ops.zozo_contact_solver.<handler_name>().
"""

import inspect
import json
from typing import Any, get_type_hints

import bpy  # pyright: ignore
from ..i18n.text import iface_, tip_
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty  # pyright: ignore

# All dynamically generated operator classes
_generated_classes: list[type] = []


def _get_base_type(python_type):
    """Unwrap Optional[T] and ``T | None`` and return the base type.

    Both spellings, through the decorator's own union test: a handler typed
    ``list[int] | None`` is the PEP 604 form, a ``types.UnionType`` with no
    ``typing.Union`` origin, and reading it as a plain type made its operator
    property a string that was never decoded as JSON, so the handler received
    the list as text.
    """
    from ..mcp.decorators import _union_args

    args = _union_args(python_type)
    if args is not None and len(args) == 2 and type(None) in args:
        return args[0] if args[1] is type(None) else args[1]
    return python_type


def _make_property(python_type, default, description):
    """Create a Blender property from a Python type annotation."""
    base = _get_base_type(python_type)

    if base is int:
        kwargs = {"name": "", "description": description}
        if default is not inspect.Parameter.empty and default is not None:
            kwargs["default"] = default
        return IntProperty(**kwargs)
    elif base is float:
        kwargs = {"name": "", "description": description}
        if default is not inspect.Parameter.empty and default is not None:
            kwargs["default"] = default
        return FloatProperty(**kwargs)
    elif base is bool:
        kwargs = {"name": "", "description": description}
        if default is not inspect.Parameter.empty and default is not None:
            kwargs["default"] = default
        return BoolProperty(**kwargs)
    else:
        # str, list, dict, and anything else → StringProperty (JSON-encoded for complex types)
        kwargs = {"name": "", "description": description}
        if default is not inspect.Parameter.empty:
            if isinstance(default, str):
                kwargs["default"] = default
            elif default is None:
                kwargs["default"] = ""
            else:
                kwargs["default"] = json.dumps(default)
        return StringProperty(**kwargs)


def _is_json_property(python_type):
    """Check if this type should be JSON-decoded before passing to handler."""
    base = _get_base_type(python_type)
    return base in (list, dict) or (
        hasattr(base, "__origin__") and base.__origin__ in (list, dict)
    )


def _build_operator_class(
    name: str, handler_info: dict[str, Any], idname: str = "",
) -> type:
    """Build a bpy.types.Operator subclass for a single MCP handler."""
    from ..mcp.undo_steps import operator_pushes_undo, scene_not_editable

    wrapper = handler_info["func"]
    schema = handler_info["schema"]
    original_func = getattr(wrapper, "_original_func", None)

    # Extract parameter info from the original function
    params_info = {}  # name -> (python_type, default, is_json)
    if original_func:
        sig = inspect.signature(original_func)
        try:
            hints = get_type_hints(original_func)
        except Exception:
            hints = {}

        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue
            python_type = hints.get(param_name, str)
            params_info[param_name] = (
                python_type,
                param.default,
                _is_json_property(python_type),
            )

    from ..core.compat.api import operator_parameters

    params_info.update(operator_parameters(name))

    # Get param descriptions from schema
    schema_props = schema.get("inputSchema", {}).get("properties", {})

    # Build class attributes
    annotations = {}
    class_attrs = {
        "bl_idname": f"zozo_contact_solver.{idname or name}",
        "bl_label": name.replace("_", " ").title(),
        "bl_description": schema.get("description", ""),
        # As the panel operator of the same job declares it, so one invoked
        # from Blender is undoable. A script calling it pushes nothing, as for
        # any operator a script calls.
        "bl_options": (
            {"REGISTER", "UNDO"} if operator_pushes_undo(name) else {"REGISTER"}
        ),
    }

    # Add properties. Blender takes property descriptors from __annotations__,
    # not from plain class attributes.
    for param_name, (python_type, default, _) in params_info.items():
        desc = schema_props.get(param_name, {}).get("description", param_name)
        prop = _make_property(python_type, default, desc)
        annotations[param_name] = prop

    # Capture in closure
    _wrapper = wrapper
    _params_info = params_info

    def execute(self, context):
        # THE HANDLER RECEIVES EXACTLY THE ARGUMENTS THE CALLER GAVE, as an
        # MCP call carries only the ones it names. An operator property always
        # reads a value (False, 0 or "" when nobody set it), so passing every
        # one would hand the handler a value nobody gave: an
        # `Optional[bool] = None` would arrive as False and act, and an
        # explicit "" could not be told from an omitted string. So a
        # property is passed only when set: one left out takes the handler's
        # default, or is refused by name when the handler requires it.
        args = {}
        set_flags = bpy.types.bpy_struct.__getattribute__(self, "properties")
        for p_name, (p_type, _, p_is_json) in _params_info.items():
            # Not `self.properties`: a handler argument named `properties`
            # replaces that attribute with its string value. The base class
            # lookup still reaches the operator's own property group.
            if not set_flags.is_property_set(p_name):
                continue
            value = getattr(self, p_name)
            # A list or dict travels as its JSON text.
            if p_is_json:
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    # [feature] msg:_build_operator_class.invalid_json_for_parameter
                    self.report({"ERROR"}, iface_("Invalid JSON for parameter '{param}': {value}").format(param=p_name, value=value))
                    return {"CANCELLED"}
            elif _get_base_type(p_type) is float:
                # A float operator property is stored in single precision, so
                # 0.01 reads back as 0.0099999997764..., which a handler that
                # states "at least 0.01" refuses as below its minimum, where
                # the same call over MCP is taken. The decimal that names that
                # single-precision number is the one the caller wrote.
                from ..core.float_text import float32_decimal

                value = float32_decimal(value)
            args[p_name] = value

        # The gate the MCP tool of the same name passes.
        locked = scene_not_editable(name, args)
        if locked is not None:
            self.report({"ERROR"}, locked)
            return {"CANCELLED"}

        result = _wrapper(args)

        if isinstance(result, dict) and result.get("status") == "error":
            self.report({"ERROR"}, result.get("message", iface_("Unknown error")))
            return {"CANCELLED"}

        return {"FINISHED"}

    class_attrs["execute"] = execute
    class_attrs["__annotations__"] = annotations

    # Create the class
    cls = type(f"ZOZO_CTS_OT_{idname or name}", (bpy.types.Operator,), class_attrs)
    return cls


def register():
    """Register all auto-generated operators from MCP handler registry."""
    global _generated_classes

    # Import handlers to ensure they're registered
    from ..mcp import blender_handlers  # noqa: F401
    from ..mcp.handlers import connection, console, debug, group, remote, scene, seam, simulation  # noqa: F401
    from ..mcp.decorators import get_handler_registry

    registry = get_handler_registry()

    for name, info in registry.items():
        try:
            cls = _build_operator_class(name, info)
            bpy.utils.register_class(cls)
            _generated_classes.append(cls)
        except Exception as e:
            print(f"Failed to register zozo_contact_solver.{name}: {e}")

    # The names a released script calls, for the tools that replaced them.
    from ..core.compat.api import RETIRED_TOOLS

    for old, new in RETIRED_TOOLS.items():
        cls = _build_operator_class(new, registry[new], idname=old)
        bpy.utils.register_class(cls)
        _generated_classes.append(cls)

    # Register state_ops operators
    from . import state_ops

    state_ops.register()

    # NO TOP-LEVEL MODULE NAME IS REGISTERED HERE. A Blender 5 extension may
    # not register a Python module outside its own extension id, since two
    # extensions would then collide on one global name, and the extension
    # validator reports such a registration as a policy violation. So
    # ``sys.modules["zozo_contact_solver"] = api`` does not belong in this
    # function, and a script reaches the API by the extension's package path:
    # ``from bl_ext.user_default.ppf_contact_solver.ops.api import solver``.

    print(f"Registered {len(_generated_classes)} zozo_contact_solver.* operators")


def unregister():
    """Unregister all auto-generated operators."""
    global _generated_classes

    # Unregister state_ops first
    try:
        from . import state_ops

        state_ops.unregister()
    except Exception:
        pass

    for cls in reversed(_generated_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _generated_classes.clear()
