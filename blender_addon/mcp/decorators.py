# License: GPL-3.0-or-later
"""MCP handler decorators for simplified and clean handler implementation.

This module provides decorators that eliminate boilerplate code by automatically:
- Extracting tool names, descriptions, and parameters from function signatures and docstrings
- Generating JSON schemas for MCP tools
- Handling parameter validation and type conversion
- Providing consistent error handling and response formatting
- Registering handlers for auto-discovery
"""

import contextlib
import functools
import inspect
import math
import numbers
import os
import re
import types

from collections.abc import Callable
from typing import Any, Literal, Union, get_type_hints

from .deferred import Deferred, drive

# Registry for all decorated handlers
_handler_registry: dict[str, dict[str, Any]] = {}

# What a Blender integer property holds.
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1


# Custom exceptions for clean error handling
class MCPError(Exception):
    """Base exception for MCP handler errors."""


class ValidationError(MCPError):
    """Exception for parameter validation errors."""


_TRANSLATE_SWITCHES = (
    "use_translate_interface",
    "use_translate_tooltips",
    "use_translate_reports",
    "use_translate_new_dataname",
)


@contextlib.contextmanager
def english_text():
    """Run a tool with Blender's text translation off.

    A refusal the panel and a tool share is written by one function, which
    translates it through the catalogs for the artist's language. The tool's
    client is a program, and the model behind it matches an error against the
    tool's description, which is English: so a call runs with the four
    translation switches of the preferences off, which makes every
    ``pgettext_*`` call answer its English source, and puts them back. The
    call is synchronous on Blender's main thread, so no panel is drawn while
    they are off. A switch already off is not touched.
    """
    import bpy  # pyright: ignore  # call time: this module loads without Blender

    from ..i18n.text import english_mode

    view = bpy.context.preferences.view
    on = [name for name in _TRANSLATE_SWITCHES if getattr(view, name)]
    for name in on:
        setattr(view, name, False)
    try:
        # A message kept from the panel (its text in the artist's language)
        # and formatted into this call's text formats as its English.
        with english_mode():
            yield
    finally:
        for name in on:
            setattr(view, name, True)


def _poll_reason(exc: BaseException) -> str:
    """The reason in bpy.ops' refusal of an operator at its poll, or "".

    Blender raises ``Operator bpy.ops.<module>.<name>.poll() <reason>`` where
    the poll set a message; one that set none reads ``poll() failed, context
    is incorrect``, which carries no reason and is left as it is."""
    text = str(exc)
    if not isinstance(exc, RuntimeError) or not text.startswith("Operator bpy.ops."):
        return ""
    head, sep, reason = text.partition(".poll() ")
    reason = reason.strip()
    if not sep or not reason or reason.startswith("failed, context is incorrect"):
        return ""
    return reason


def refuse_long_name(label: str, value: str, struct: str) -> None:
    """Refuse a name Blender would cut short, for a ``bpy.types`` *struct*.

    A name past the field's length is stored without its end and reported by
    nothing, so the call would make something other than what it was asked
    for, and the name given would find it no more.
    """
    import bpy  # pyright: ignore

    # length_max reports one more byte than a name can occupy.
    longest = getattr(bpy.types, struct).bl_rna.properties["name"].length_max - 1
    if len(value.encode()) > longest:
        raise ValidationError(
            f"{label} is longer than the {longest} bytes Blender keeps"
        )


def refuse_unreadable_name(label: str, value: str, *, allow_empty: bool = False) -> None:
    """Refuse a name the panel could not show or pick: blank, or holding a
    line break, a control character or a bidirectional control.

    The rule is ``core.display_names``, which the panel's fields and dialogs
    apply too, so a name refused here is refused there.
    """
    from ..core.display_names import name_text_refusal

    refusal = name_text_refusal(label, value, allow_empty=allow_empty)
    if refusal:
        raise ValidationError(refusal)


def parse_bool_text(text: str) -> bool | None:
    """The checkbox value *text* names, or None when it names none.

    The one reading of a boolean given as text, shared by MCP arguments and
    the ``zozo_contact_solver.set`` operator behind ``solver.param``, so the
    same text sets the same value through either. ``bool("false")`` is
    truthy, so the builtin would invert the off case.
    """
    normalized = text.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off", ""):
        return False
    return None


# The most digits a whole number given as text may have: one more than the
# widest 64-bit integer, so a range check still names any value a caller
# means, while int() is never handed thousands of digits.
_MAX_WHOLE_DIGITS = 20


def whole_number_text(text: str) -> int | None:
    """The integer *text* spells, or None when it spells none.

    The one reading of a whole number given as text, shared by tool arguments
    and prompt arguments, so the same text names the same number through
    either: ASCII digits with an optional leading "-", and nothing else. The
    builtin ``int()`` also takes surrounding spaces, a "+", "_" between digits
    and the digits of every script ("１２", "١٢"), which a reader of the
    argument would not take for a number.
    """
    digits = text[1:] if text.startswith("-") else text
    if not (digits.isascii() and digits.isdigit()):
        return None
    if len(digits.lstrip("0")) > _MAX_WHOLE_DIGITS:
        return None
    return int(text)


def integer_argument(name: str, value: Any) -> int:
    """The integer *value* names, or a ValidationError naming *name*.

    A whole number given as a float (``10.0``) or as text (``"10"``) is that
    integer. A fractional one is refused: ``int()`` truncates it, so the tool
    would act on a different frame, count or index than the caller asked for
    and report that as the answer. A boolean is refused too, although bool is
    a subclass of int: JSON ``true`` is not an integer. So is one past the 32
    bits a Blender property holds, which would otherwise fail at whichever
    assignment met it, after the writes made before it.
    """
    number = _whole_number(name, value)
    if not _INT_MIN <= number <= _INT_MAX:
        raise ValidationError(
            f"Parameter '{name}' must be within [{_INT_MIN}, {_INT_MAX}], "
            f"got {value!r}"
        )
    return number


def _whole_number(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValidationError(f"Parameter '{name}' must be an integer, got {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValidationError(
                f"Parameter '{name}' must be a whole number, got {value!r}"
            )
        return int(value)
    number = whole_number_text(value)
    if number is None:
        raise ValidationError(
            f"Parameter '{name}' must be an integer, got {clipped_repr(value)}"
        )
    return number


def clipped_repr(value: str, limit: int = 40) -> str:
    """*value* quoted for a refusal, cut at *limit* characters with the cut
    said (a quoted text that stops short reads as the whole value)."""
    if len(value) <= limit:
        return repr(value)
    return f"{value[:limit]!r}... ({len(value)} characters in all)"


def parse_docstring(func: Callable) -> dict[str, Any]:
    """Parse function docstring to extract description and parameter info.

    Args:
        func: Function to parse docstring from

    Returns:
        Dictionary containing:
        - description: First line of docstring
        - long_description: All of the docstring but its Args section
        - parameters: Dict mapping parameter names to descriptions
    """
    if not func.__doc__:
        return {"description": "", "long_description": "", "parameters": {}}

    # Keep the raw lines so indentation is available for terminating the
    # Args section and for detecting wrapped (continuation) descriptions.
    raw_lines = inspect.cleandoc(func.__doc__).split("\n")

    # EVERYTHING OUTSIDE THE ARGS SECTION IS THE TOOL DESCRIPTION, which is the
    # only place a caller reads a handler's constraints before calling it. The
    # arguments go into the input schema instead, so nothing the docstring
    # says is left out of both.
    prose_lines: list[str] = []
    parameters: dict[str, str] = {}
    args_indent = None      # set while inside the Args section
    param_indent = None
    last_param = None

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        indent = len(raw_line) - len(raw_line.lstrip())

        if args_indent is not None:
            if not stripped:
                continue
            if indent > args_indent:
                match = re.match(r"(\w+):\s*(.+)", stripped)
                if match and (param_indent is None or indent <= param_indent):
                    last_param, text = match.groups()
                    parameters[last_param] = text.strip()
                    param_indent = indent
                elif last_param is not None and indent > param_indent:
                    # Wrapped continuation of the previous description.
                    parameters[last_param] = f"{parameters[last_param]} {stripped}"
                else:
                    last_param = None
                continue
            # A line no deeper than "Args:" is past the section.
            args_indent = None
            prose_lines.append("")

        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            args_indent = indent
            param_indent = None
            last_param = None
            continue
        prose_lines.append(raw_line)

    return {
        "description": raw_lines[0].strip(),
        "long_description": "\n".join(prose_lines).strip(),
        "parameters": parameters,
    }


def _union_args(python_type: Any) -> tuple | None:
    """Return the member types of a Union, or None if not a Union.

    Covers both the typing.Union form (Optional[T], Union[A, B]) and the
    PEP 604 'A | B' form (types.UnionType), which has no typing.Union origin.
    """
    if getattr(python_type, "__origin__", None) is Union:
        return python_type.__args__
    if isinstance(python_type, types.UnionType):
        return python_type.__args__
    return None


def get_json_schema_type(python_type: type) -> dict[str, Any]:
    """Convert Python type to JSON Schema type definition.

    Args:
        python_type: Python type to convert

    Returns:
        JSON Schema type definition
    """
    # Handle Union types (Optional[T] is Union[T, None]); also the PEP 604
    # 'T | None' form, which is a types.UnionType with no typing.Union origin.
    union_args = _union_args(python_type)
    if union_args is not None:
        non_none = [arg for arg in union_args if arg is not type(None)]
        # Optional[T] / 'T | None' -> just use T
        if len(non_none) == 1:
            return get_json_schema_type(non_none[0])
        # Genuine multi-member union -> advertise the alternatives.
        return {"anyOf": [get_json_schema_type(arg) for arg in non_none]}

    # A closed set of spellings: the handler refuses every other text, so the
    # schema offers exactly these.
    if getattr(python_type, "__origin__", None) is Literal:
        return {"type": "string", "enum": list(python_type.__args__)}

    # Handle List types
    if hasattr(python_type, "__origin__") and python_type.__origin__ is list:
        item_type = python_type.__args__[0] if python_type.__args__ else str
        return {"type": "array", "items": get_json_schema_type(item_type)}

    if getattr(python_type, "__origin__", None) is dict:
        return get_json_schema_type(dict)

    # Basic type mapping
    type_mapping = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        dict: {"type": "object", "additionalProperties": True},
        list: {"type": "array"},
    }

    return type_mapping.get(python_type, {"type": "string"})


# Name prefixes whose annotation is unambiguous from the handler's contract.
# A handler outside these families gets no hint rather than a guessed one: an
# annotation a client acts on is worse wrong than absent.
_READ_ONLY_PREFIXES = ("get_", "list_")
_DESTRUCTIVE_PREFIXES = ("remove_", "delete_", "clear_")


# Hints for tools outside those families, each one PROVEN by the rig and
# listed here only then (bl_mcp_accepted_effects reads them back from the
# served list and fails on one it cannot show):
#
# * readOnlyHint: the call, made with valid arguments on the fuzzer's fixture,
#   leaves the snapshot of the add-on state, the object data, the datablocks,
#   the files, the selection and the mode exactly as it was.
# * destructiveHint false (an additive tool): the call only ADDS to that
#   snapshot. Nothing it held is removed or rewritten, and the handler
#   refuses where it would otherwise replace an entry.
# * idempotentHint: the same call made a second time leaves the snapshot as
#   the first left it.
#
# A tool that overwrites a value (every set_*) says nothing about
# destructiveHint, so a client keeps the protocol's default for it.
_READ_ONLY_PROVEN = {"readOnlyHint": True, "idempotentHint": True}
_ADDITIVE_PROVEN = {"readOnlyHint": False, "destructiveHint": False}
_ADDITIVE_IDEMPOTENT_PROVEN = {
    "readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
}
_IDEMPOTENT_PROVEN = {"readOnlyHint": False, "idempotentHint": True}

PROVEN_ANNOTATIONS: dict[str, dict[str, bool]] = {
    "detect_isolated_static_vertices": _READ_ONLY_PROVEN,
    "scan_meshes": _READ_ONLY_PROVEN,
    "add_invisible_wall": _ADDITIVE_PROVEN,
    "add_invisible_sphere": _ADDITIVE_PROVEN,
    "add_collision_window": _ADDITIVE_PROVEN,
    "add_static_op": _ADDITIVE_PROVEN,
    "add_pin_operation": _ADDITIVE_PROVEN,
    "create_group": _ADDITIVE_PROVEN,
    "duplicate_group": _ADDITIVE_PROVEN,
    "add_merge_pair": _ADDITIVE_IDEMPOTENT_PROVEN,
    "add_dynamic_param": _ADDITIVE_IDEMPOTENT_PROVEN,
    "set_collider_properties": _IDEMPOTENT_PROVEN,
    "set_console_max_lines": _IDEMPOTENT_PROVEN,
    "set_console_log_path": _IDEMPOTENT_PROVEN,
    # No idempotentHint: new_script=true makes another Text on every call.
    "set_object_included": _IDEMPOTENT_PROVEN,
    "set_object_refine_in_passes": _IDEMPOTENT_PROVEN,
    "set_group_overlay_color": _IDEMPOTENT_PROVEN,
    "set_group_material_properties": _IDEMPOTENT_PROVEN,
    "set_group_material_locks": _IDEMPOTENT_PROVEN,
    "set_material_map": _IDEMPOTENT_PROVEN,
    "set_pin_settings": _IDEMPOTENT_PROVEN,
    "set_pin_operation": _IDEMPOTENT_PROVEN,
    "set_static_op": _IDEMPOTENT_PROVEN,
    "set_object_locks": _IDEMPOTENT_PROVEN,
    "set_velocity_keyframe": _IDEMPOTENT_PROVEN,
    "set_merge_pair_properties": _IDEMPOTENT_PROVEN,
    "set_visualization_settings": _IDEMPOTENT_PROVEN,
    "set_flow_view_settings": _IDEMPOTENT_PROVEN,
    "set_group_type": _IDEMPOTENT_PROVEN,
    "set_viewport_preview": _IDEMPOTENT_PROVEN,
    "set_scene_parameters": _IDEMPOTENT_PROVEN,
    "set_save_checkpoint_frames": _IDEMPOTENT_PROVEN,
    "set_collision_window": _IDEMPOTENT_PROVEN,
    "set_use_collision_windows": _IDEMPOTENT_PROVEN,
    "set_object_tet_settings": _IDEMPOTENT_PROVEN,
    "set_pdrd_hinge": _IDEMPOTENT_PROVEN,
    "set_group_material_keyframe": _IDEMPOTENT_PROVEN,
    "set_scene_keyframe": _IDEMPOTENT_PROVEN,
}


def derive_annotations(name: str) -> dict[str, bool]:
    """Tool annotations implied by the handler naming convention.

    ``get_*`` and ``list_*`` handlers report state without changing it, which
    also makes them idempotent. ``remove_*``, ``delete_*`` and ``clear_*``
    handlers destroy state.

    Only ``clear_*`` earns ``idempotentHint`` among the destructive family. A
    remover addressed by INDEX is not idempotent: the collection renumbers, so
    repeating the same call with the same arguments deletes a different row.
    Claiming otherwise would invite a client to retry a delete.
    """
    if name.startswith(_READ_ONLY_PREFIXES):
        return {"readOnlyHint": True, "idempotentHint": True}
    if name.startswith(_DESTRUCTIVE_PREFIXES):
        annotations = {"destructiveHint": True}
        if name.startswith("clear_"):
            annotations["idempotentHint"] = True
        return annotations
    if name in PROVEN_ANNOTATIONS:
        return dict(PROVEN_ANNOTATIONS[name])
    return {}


def humanize(name: str) -> str:
    """A display label for a handler name, for the tool's ``title``."""
    words = name.split("_")
    return " ".join([words[0].capitalize(), *words[1:]])


# Parameter kinds that name no argument of their own.
_VARIADIC = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)


# Read once per handler: a graph made from a scene of thousands of objects
# calls tools by the ten thousand, and reading a signature costs more than most
# of them do.
_signature = functools.cache(inspect.signature)
_type_hints = functools.cache(get_type_hints)


def accepts_undeclared_arguments(func: Callable) -> bool:
    """Whether a handler takes arguments it does not name (``**kwargs``).

    One test serves the schema and the call: a handler without ``**kwargs``
    advertises a closed ``inputSchema`` and refuses an undeclared argument by
    name when called.
    """
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in _signature(func).parameters.values())


def generate_tool_schema(
    func: Callable,
    description: str,
    param_descriptions: dict[str, str],
    *,
    title: str | None = None,
    annotations: dict[str, bool] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate MCP tool schema from function signature and docstring.

    Args:
        func: Function to generate schema for
        description: Tool description
        param_descriptions: Parameter descriptions from docstring
        title: Display label; derived from the handler name when absent
        annotations: Behavior hints; derived from the name when absent
        output_schema: JSON Schema for the tool's structured result

    Returns:
        Complete MCP tool schema
    """
    # Get function signature
    sig = inspect.signature(func)
    type_hints = get_type_hints(func)

    # Build properties and required lists
    properties = {}
    required = []

    for param_name, param in sig.parameters.items():
        # Skip 'self', and *args / **kwargs, which name no argument
        if param_name == "self" or param.kind in _VARIADIC:
            continue

        # Get parameter type
        param_type = type_hints.get(param_name, str)
        schema_type = get_json_schema_type(param_type)

        # Add description if available
        if param_name in param_descriptions:
            schema_type["description"] = param_descriptions[param_name]

        # Add default value if present. An argument whose default is None is
        # simply optional: "default": null would fail the property's own
        # type, so the schema leaves the default out and the argument out of
        # `required`, and a call that omits it (or sends null, which is read
        # as omitted) gets the handler's none case.
        if param.default != inspect.Parameter.empty:
            if param.default is not None:
                schema_type["default"] = param.default
        else:
            # Parameter is required if no default
            required.append(param_name)

        properties[param_name] = schema_type

    # Build complete schema
    input_schema = {"type": "object", "properties": properties}

    if required:
        input_schema["required"] = required

    # The schema states the refusal `validate_and_convert_args` makes: a tool
    # that takes no **kwargs refuses every argument it does not declare, so a
    # client validating against the schema sees the same closed set.
    if not accepts_undeclared_arguments(func):
        input_schema["additionalProperties"] = False

    name = func.__name__
    schema: dict[str, Any] = {
        "name": name,
        "title": title or humanize(name),
        "description": description,
        "inputSchema": input_schema,
    }
    resolved_annotations = (
        derive_annotations(name) if annotations is None else annotations
    )
    if resolved_annotations:
        schema["annotations"] = resolved_annotations
    if output_schema is not None:
        schema["outputSchema"] = output_schema
    return schema


# The largest magnitude a Blender float property can hold (single precision).
_FLOAT_LIMIT = 3.4028234663852886e38


def _check_storable(name: str, value: Any) -> None:
    """Refuse a number or text no setting can hold, at any depth of *value*.

    The JSON reader takes NaN and Infinity, and a number past single precision
    is stored as infinity. Blender keeps each without complaint, and a range
    check passes NaN, so the solve would meet it much later or not at all.

    It also takes a NUL character and a lone surrogate. Blender cuts a string
    at the first NUL, so a call would name another object, or store another
    name, than the one given; and it raises on a lone surrogate, after
    whatever the call had already written.
    """
    if isinstance(value, str):
        if "\x00" in value:
            raise ValidationError(
                f"Parameter '{name}' holds a NUL character, where Blender "
                f"would cut the text off, got {value!r}"
            )
        if any("\ud800" <= char <= "\udfff" for char in value):
            raise ValidationError(
                f"Parameter '{name}' holds a lone surrogate, which is not "
                f"text, got {value!r}"
            )
    elif isinstance(value, float):
        if not math.isfinite(value) or abs(value) > _FLOAT_LIMIT:
            raise ValidationError(
                f"Parameter '{name}' must be a finite number a setting can "
                f"hold, got {value!r}"
            )
    elif isinstance(value, list | tuple):
        for item in value:
            _check_storable(name, item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_storable(name, key)
            _check_storable(name, item)


#: Said in the description of every argument whose schema offers an enum, so
#: a client knows the one rule: ``canonical_choice`` is applied to all of them.
ENUM_SPELLING_NOTE = "Case and spaces around the text are ignored."


def canonical_choice(value: Any, choices) -> str | None:
    """The member of *choices* that *value* names, or None.

    An exact member is itself. Otherwise the text, stripped of surrounding
    spaces and compared without regard to case, names the one member that
    matches; two members that differ only in case leave it ambiguous, which
    is None. Text of spaces only names the empty member where the enum has
    one. Not text, or no match, is None.
    """
    if not isinstance(value, str):
        return None
    if value in choices:
        return value
    folded = value.strip().casefold()
    matches = [c for c in choices if isinstance(c, str) and c.casefold() == folded]
    return matches[0] if len(matches) == 1 else None


def number_argument(name: str, value: Any, error: type[Exception] = ValidationError) -> float:
    """The finite number *value* names, or *error* naming *name*.

    The one reader of a numeric argument, for a tool, a script and an
    operator's text alike. A number given as text is read as what it names.
    A boolean is not a number, although bool is a subclass of int. "nan"
    and "inf" parse, and no property or solver parameter holds them, so they
    are refused, and so is a magnitude past single precision.
    """
    if isinstance(value, bool) or not isinstance(value, str | numbers.Real):
        raise error(f"Parameter '{name}' must be a number, got {value!r}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise error(f"Invalid value for parameter '{name}': {exc}") from exc
    if not math.isfinite(number):
        raise error(f"Parameter '{name}' must be a finite number, got {value!r}")
    if abs(number) > _FLOAT_LIMIT:
        raise error(
            f"Parameter '{name}' must be a finite number a setting can "
            f"hold, got {value!r}"
        )
    return number


def checked_argument(name: str, value: Any, hint: Any) -> Any:
    """*value* as the type *hint* asks for, or a ValidationError naming *name*.

    The hint is the one the tool's input schema is generated from, so what the
    schema advertises is what is held: a list is a list with every item of
    its item type, not a string to be read one character at a time, and text
    is text, not the printed form of an object. A number given as text, and a
    boolean given as text or as 0 or 1, are still read as what they name.
    """
    union_args = _union_args(hint)
    if union_args is not None:
        # Optional[T] and 'T | None' are both read as T: a None argument
        # never reaches here, so the value given is held to T.
        members = [a for a in union_args if a is not type(None)]
        if len(members) == 1:
            return checked_argument(name, value, members[0])
        # Taken as it is by the member it already is, so no member converts a
        # value meant for another.
        for member in members:
            if type(value) is member:
                return integer_argument(name, value) if member is int else value
        # A parameterized list member (list[int]) takes a list, each item held
        # to the item type.
        for member in members:
            if getattr(member, "__origin__", None) is list and isinstance(value, list | tuple):
                return checked_argument(name, value, member)
        # JSON does not tell 2.0 from 2, and the schema's "integer" takes both.
        if int in members and type(value) is float and value.is_integer():
            return integer_argument(name, value)
        raise ValidationError(
            f"Parameter '{name}' must be one of "
            f"{', '.join(getattr(m, '__name__', str(m)) for m in members)}, got {value!r}"
        )

    if getattr(hint, "__origin__", None) is Literal:
        # The schema's enum, read by the one rule every enum argument has: a
        # member, or the same letters in another case or with spaces around
        # them. Any other text is refused.
        member = canonical_choice(value, hint.__args__)
        if member is None:
            raise ValidationError(
                f"Parameter '{name}' must be one of "
                f"{', '.join(map(repr, hint.__args__))}, got {value!r}"
            )
        return member

    if hint is list or getattr(hint, "__origin__", None) is list:
        if not isinstance(value, list | tuple):
            raise ValidationError(f"Parameter '{name}' must be a list, got {value!r}")
        items = getattr(hint, "__args__", None)
        if not items:
            return list(value)
        return [
            checked_argument(f"{name}[{index}]", item, items[0])
            for index, item in enumerate(value)
        ]

    if hint is int:
        return integer_argument(name, value)

    if hint is float:
        return number_argument(name, value)

    if hint is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            parsed = parse_bool_text(value)
            if parsed is None:
                raise ValidationError(
                    f"Parameter '{name}' must be a boolean, got {value!r}"
                )
            return parsed
        if isinstance(value, int):
            if value in (0, 1):
                return bool(value)
            raise ValidationError(
                f"Parameter '{name}' must be 0 or 1 for boolean, got {value!r}"
            )
        raise ValidationError(f"Parameter '{name}' must be of type bool")

    if hint in (str, dict) and not isinstance(value, hint):
        raise ValidationError(
            f"Parameter '{name}' must be of type {hint.__name__}, got {value!r}"
        )
    return value


def validate_and_convert_args(func: Callable, args: dict[str, Any]) -> dict[str, Any]:
    """Validate and convert arguments based on function signature.

    Args:
        func: Function to validate arguments for
        args: Arguments dictionary to validate

    Returns:
        Validated and converted arguments

    Raises:
        ValidationError: If validation fails
    """
    sig = _signature(func)
    type_hints = _type_hints(func)
    validated_args = {}

    # AN ARGUMENT THE TOOL DOES NOT TAKE IS REFUSED BY NAME, never dropped: a
    # dropped one reports success for a setting that went nowhere, which is
    # what a client still sending a retired argument would otherwise see. The
    # tool's inputSchema says so with additionalProperties false.
    named = [n for n, p in sig.parameters.items()
             if n != "self" and p.kind not in _VARIADIC]
    if not accepts_undeclared_arguments(func):
        unknown = sorted(set(args) - set(named))
        if unknown:
            known = ", ".join(named) or "none"
            raise ValidationError(
                f"{func.__name__} takes no argument {', '.join(unknown)}; "
                f"its arguments are: {known}"
            )

    for param_name, param in sig.parameters.items():
        if param_name == "self" or param.kind in _VARIADIC:
            continue

        value = args.get(param_name)

        # Check required parameters
        if value is None and param.default == inspect.Parameter.empty:
            raise ValidationError(f"Missing required parameter: {param_name}")

        # Use default if not provided
        if value is None:
            validated_args[param_name] = param.default
            continue

        expected_type = type_hints.get(param_name)
        if expected_type:
            value = checked_argument(param_name, value, expected_type)

        _check_storable(param_name, value)
        validated_args[param_name] = value

    if accepts_undeclared_arguments(func):
        validated_args.update({k: v for k, v in args.items() if k not in named})
    return validated_args


def _plain(value: Any) -> Any:
    """*value* with every NumPy scalar and array turned into Python numbers
    and lists, which is all the argument reader below knows."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, os.PathLike):
        # A script hands a pathlib.Path where a tool takes the path as text.
        return os.fspath(value)
    if isinstance(value, tuple):
        return tuple(_plain(item) for item in value)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def api_value(name: str, value: Any) -> Any:
    """*value*, which a script assigns to the setting *name*, as the tool that
    writes the same setting reads it: a NumPy number is a Python one, and a
    NaN, an infinity or a number past single precision is refused with a
    ValueError, where Blender would store it and the solve would meet it much
    later. A number past the setting's limits is not refused: a script keeps
    Blender's clamp."""
    plain = _plain(value)
    try:
        _check_storable(name, plain)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    return plain


def api_number(name: str, value: Any) -> float:
    """*value* as the finite number a script's argument *name* names, or a
    ValueError naming it. The tool reads the same argument by
    :func:`number_argument`."""
    try:
        return number_argument(name, _plain(value))
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


def api_integer(name: str, value: Any) -> int:
    """*value* as the whole number a script's argument *name* names, or a
    ValueError naming it, as the tool reads an integer argument."""
    try:
        return integer_argument(name, _plain(value))
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


def api_arguments(func: Callable, kwargs: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a scripting-API call to the body *func* of a tool.

    The wrapper reads every argument of an MCP call before the body runs:
    types and whole numbers, finite numbers, the spelling of an enum, and then
    the limits of the property it feeds. A script's call reaches the body
    without the wrapper, and so met none of it. This is the wrapper's reading
    less the last step: a number past a property's limit is stored as the
    nearest limit, as a script has always had it, and everything else is
    refused as the tool refuses it. A ValidationError (an MCPError) is raised
    for a refusal, and nothing has been written.
    """
    from .rna_bindings import canonical_arguments

    given = _plain(kwargs)
    validated = validate_and_convert_args(func, given)
    validated.update(canonical_arguments(
        func.__name__, func,
        {name: validated[name] for name in given if name in validated},
    ))
    return validated


def _formatted(result) -> dict[str, Any]:
    """A handler's return value as a tool reply."""
    if isinstance(result, dict) and "status" in result:
        # Already formatted response
        return result
    elif isinstance(result, str):
        # Simple string response
        return {"status": "success", "message": result}
    elif isinstance(result, dict):
        # Dict response - add success status
        return {"status": "success", **result}
    else:
        # Other types - convert to string
        return {"status": "success", "result": result}


#: Tools that only stop work under way. They edit nothing a running step holds.
_STOPS_ONLY = frozenset({
    "abort_bake", "abort_operation", "abort_pin_deformation_capture",
    "abort_resolve_intersections", "abort_static_deformation_capture",
    "force_terminate_server", "kill_other_solvers", "save_and_quit_simulation",
    "stop_node_actions", "stop_remote_server", "stop_render_animation",
    "terminate_simulation",
})


def _refuse_under_a_button_run(tool: str) -> None:
    """While a button's operation runs in slices the artist's keys and clicks
    are held back, so nothing can be edited under it. A call is held back the
    same way, unless it only reads or only stops work."""
    from ..core import stepped
    from ..core.client import communicator as com
    from .undo_steps import READS

    if tool in READS or tool in _STOPS_ONLY:
        return
    # While an attempt is under way, Disconnect is what cancels it, and a
    # graph's stop presses it.
    if tool == "disconnect" and com.is_connecting():
        return
    if reason := stepped.refusal():
        raise MCPError(reason)


def mcp_handler(
    func: Callable | None = None,
    *,
    title: str | None = None,
    annotations: dict[str, bool] | None = None,
    output_schema: dict[str, Any] | None = None,
) -> Callable:
    """Main MCP handler decorator that extracts everything from docstring and signature.

    This decorator:
    - Extracts tool name from function name
    - Extracts the tool description from the whole docstring but its Args
      section, so a handler's stated constraints reach the caller
    - Extracts parameter info from Args section and type hints
    - Generates JSON schema automatically, including a display title and the
      behavior annotations implied by the handler name
    - Provides parameter validation and error handling
    - Registers handler for auto-discovery

    Usable bare (``@mcp_handler``) or with overrides
    (``@mcp_handler(annotations={"destructiveHint": True})``) where the name
    does not imply the right hints.

    Args:
        func: Function to decorate
        title: Display label; derived from the handler name when absent
        annotations: Behavior hints; derived from the name when absent
        output_schema: JSON Schema for the tool's structured result

    Returns:
        Decorated function with MCP handler capabilities
    """
    if func is None:
        return functools.partial(
            mcp_handler,
            title=title,
            annotations=annotations,
            output_schema=output_schema,
        )

    # Parse docstring
    docstring_info = parse_docstring(func)
    description = docstring_info["long_description"] or docstring_info["description"]
    param_descriptions = docstring_info["parameters"]

    # Generate schema
    schema = generate_tool_schema(
        func,
        description,
        param_descriptions,
        title=title,
        annotations=annotations,
        output_schema=output_schema,
    )

    @functools.wraps(func)
    def wrapper(args: dict[str, Any]) -> dict[str, Any]:
        # A message kept from the panel is held in the artist's language
        # with its English beside it (i18n.text): the reply carries the
        # English, whichever language the text was made in.
        from ..i18n.text import english

        result = _call(args)
        if isinstance(result, Deferred):
            return result.map(english)
        return english(result)

    def _body(args: dict[str, Any]):
        # A copy that fired no update (Scene > Full Copy) still shares its
        # original's UUID; the call reads and writes the file as it is.
        # The pins' content hashes are for a call that acts on the file. One
        # that only reports was made to read every pinned vertex of a mesh
        # just edited, 0.5 s for 640,000, and a client polls such a call.
        from ..core.uuid_registry import settle_shared_uuids
        from .undo_steps import NO_STEP_ANYTIME, READS

        settle_shared_uuids(
            hashes=func.__name__ not in READS | NO_STEP_ANYTIME)

        # Validate and convert arguments
        from ..core.compat.api import current_arguments

        args = current_arguments(func.__name__, args)
        validated_args = validate_and_convert_args(func, args)

        # An argument that carries an add-on property's value is held to
        # that property's limits, which mcp.rna_bindings reads off the
        # property. Imported at call time like core.client below: it
        # touches Blender only for a tool its table names.
        from .rna_bindings import canonical_arguments, check_arguments

        validated_args.update(canonical_arguments(
            func.__name__, func,
            {name: validated_args[name] for name in args if name in validated_args},
        ))
        check_arguments(
            func.__name__,
            func,
            {name: validated_args[name] for name in args if name in validated_args},
        )

        _refuse_under_a_button_run(func.__name__)

        # Call the original function. A generator presses a sliced operator,
        # and is answered when that run ends (``deferred.drive``).
        with _around():
            result = func(**validated_args)
            if inspect.isgenerator(result):
                return drive(result, func.__name__, _around, _answer)
        return result

    def _around():
        """What a handler's body runs within, a slice of one that answers
        later included."""
        from ..core.uuid_registry import object_index
        from .undo_steps import READS

        # A tool that only reads finds each object of a group by UUID from
        # one walk of the file: Blender's own lookup by name walks the
        # object list, so a read of a group of N objects cost N squared.
        walk = object_index() if func.__name__ in READS else contextlib.nullcontext()
        stack = contextlib.ExitStack()
        stack.enter_context(english_text())
        stack.enter_context(walk)
        return stack

    def _call(args: dict[str, Any]) -> dict[str, Any]:
        return _answer(lambda: _body(args))

    def _answer(work: Callable) -> dict[str, Any]:
        """The reply of *work*, which returns what the handler answers or
        raises its refusal."""
        try:
            result = work()
            if isinstance(result, Deferred):
                return result.map(_formatted)
            return _formatted(result)
        except MCPError as e:
            return {"status": "error", "message": str(e)}
        except Exception as e:
            from ..i18n.text import join

            # An operator the tool pressed turned it down at its poll:
            # bpy.ops words that as "Operator bpy.ops.x.y.poll() <reason>",
            # which names an API function in front of the reason the panel
            # shows on the greyed button. The reason is the answer.
            reason = _poll_reason(e)
            if reason:
                return {"status": "error", "message": reason}
            return {"status": "error",
                    "message": join("", [f"{func.__name__} failed: ", str(e)])}

    # Register handler (after wrapper is created)
    handler_name = func.__name__
    _handler_registry[handler_name] = {
        "func": wrapper,  # Store the wrapper, not the original function
        "schema": schema,
    }

    # Preserve original function for introspection
    wrapper._original_func = func  # type: ignore
    wrapper._handler_name = handler_name  # type: ignore
    wrapper._schema = schema  # type: ignore

    return wrapper


def connection_handler(func: Callable) -> Callable:
    """Decorator for handlers that require an active connection.

    The arguments are checked BEFORE the connection, so such a tool refuses
    an argument it does not take by name whether or not a server is
    connected, as every other tool does; only a well-formed call is told
    that it needs a connection.

    Args:
        func: Function to decorate

    Returns:
        Decorated function with connection validation
    """
    decorated = mcp_handler(func)

    @functools.wraps(decorated)
    def wrapper(args: dict[str, Any]) -> dict[str, Any]:
        try:
            validate_and_convert_args(func, args)
        except MCPError as e:
            return {"status": "error", "message": str(e)}
        # Imported at call time: this module imports nothing of Blender's,
        # which keeps it loadable on a plain interpreter, and core.client
        # imports bpy.
        from ..core.client import communicator as com

        if not com.is_connected():
            return {
                "status": "error",
                "message": "Not connected to server. Please establish a connection first.",
            }
        return decorated(args)

    # mcp_handler already registered the inner wrapper; re-point the registry
    # entry at this guarded outer wrapper so the connection check is actually
    # dispatched (handlers are resolved exclusively via the registry).
    if func.__name__ in _handler_registry:
        _handler_registry[func.__name__]["func"] = wrapper

    return wrapper


def group_handler(func: Callable | None = None, **meta: Any) -> Callable:
    """Decorator for handlers that operate on dynamics groups.

    Equivalent to ``mcp_handler``; it exists to mark the surface a handler
    belongs to, and forwards any tool metadata to it.
    """
    return mcp_handler(func, **meta)


def simulation_handler(func: Callable | None = None, **meta: Any) -> Callable:
    """Decorator for simulation-related handlers.

    Equivalent to ``mcp_handler``; it exists to mark the surface a handler
    belongs to, and forwards any tool metadata to it.
    """
    return mcp_handler(func, **meta)


def debug_handler(func: Callable | None = None, **meta: Any) -> Callable:
    """Decorator for debug/development handlers.

    Equivalent to ``mcp_handler``; it exists to mark the surface a handler
    belongs to, and forwards any tool metadata to it.
    """
    return mcp_handler(func, **meta)


def remote_handler(func: Callable | None = None, **meta: Any) -> Callable:
    """Decorator for remote server operation handlers.

    Equivalent to ``mcp_handler``; it exists to mark the surface a handler
    belongs to, and forwards any tool metadata to it.
    """
    return mcp_handler(func, **meta)


# Utility functions for handlers
def get_handler_registry() -> dict[str, dict[str, Any]]:
    """Get the complete handler registry.

    Returns:
        Dictionary mapping handler names to handler info
    """
    return _handler_registry.copy()
