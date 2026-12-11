# File: scenarios/_mcp_schema.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Validation of MCP messages against the official schema of each revision.
#
# Runs on the HOST, never inside Blender: Blender's Python may lack
# jsonschema, so a scenario's driver only captures what the server sent, and
# its run() validates the capture here. The host gate in
# ``addon_host_tests/_mcp_protocol_.py`` uses the same loader.
#
# The schemas are upstream's own ``schema/<version>/schema.json`` from
# modelcontextprotocol/modelcontextprotocol, vendored unchanged under
# ``addon_host_tests/mcp_spec`` at their upstream paths (its README names the
# commit). ``MCP_SPEC_ROOTS`` names one or more checkouts of that repository
# instead, separated by ``os.pathsep``, to try a newer upstream. A caller
# that finds no schema says so rather than passing.

from __future__ import annotations

import json
import os

# The repository root is three levels above this file
# (blender_addon/debug/scenarios). realpath, because the rig reaches the
# add-on through an extensions directory that symlinks to the tree.
_VENDORED_ROOT = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "..", "..", "..", "addon_host_tests", "mcp_spec",
)


def spec_roots() -> list[str]:
    configured = os.environ.get("MCP_SPEC_ROOTS")
    if configured:
        return [root for root in configured.split(os.pathsep) if root]
    return [os.path.normpath(_VENDORED_ROOT)]


def find_spec_file(*parts: str) -> str | None:
    """The first ``<root>/<parts...>`` that exists under the spec roots."""
    for root in spec_roots():
        candidate = os.path.join(root, *parts)
        if os.path.exists(candidate):
            return candidate
    return None


def load_checker(versions):
    """``(check, None)``, or ``(None, reason)`` when validation cannot run.

    ``check(version, instance, type_name)`` returns the violations of
    *instance* against the named definition of that revision's schema, as
    short strings; an empty list means it validates.
    """
    try:
        import jsonschema  # noqa: PLC0415
    except ImportError:
        return None, "jsonschema is not installed on this interpreter"
    schemas = {}
    for version in versions:
        path = find_spec_file("schema", version, "schema.json")
        if path is None:
            return None, (
                f"schema/{version}/schema.json not found under MCP_SPEC_ROOTS "
                f"{spec_roots()}"
            )
        with open(path, encoding="utf-8") as handle:
            schemas[version] = json.load(handle)

    def check(version: str, instance, type_name: str) -> list[str]:
        root = schemas[version]
        key = "$defs" if "$defs" in root else "definitions"
        if type_name not in root[key]:
            return [f"{version} defines no {type_name}"]
        schema = {"$schema": root["$schema"], key: root[key], "$ref": f"#/{key}/{type_name}"}
        cls = jsonschema.validators.validator_for(schema)
        validator = cls(schema, format_checker=cls.FORMAT_CHECKER)
        return [
            f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message[:300]}"
            for error in validator.iter_errors(instance)
        ]

    return check, None


def schema_violations(schema) -> list[str] | None:
    """Where *schema* breaks its own dialect's metaschema, or None if unknown.

    A tool's ``inputSchema`` and ``outputSchema`` must be valid JSON Schema of
    the dialect they declare, 2020-12 when they declare none. None means
    jsonschema is not available to say.
    """
    try:
        import jsonschema  # noqa: PLC0415
    except ImportError:
        return None
    cls = jsonschema.validators.validator_for(
        schema, default=jsonschema.Draft202012Validator
    )
    return [
        f"{'/'.join(map(str, error.absolute_path)) or '<root>'}: {error.message[:300]}"
        for error in cls(cls.META_SCHEMA).iter_errors(schema)
    ]


def default_violations(schema) -> list[str] | None:
    """Every ``default`` in *schema* that fails the property it sits in.

    A ``default`` is a value the property would take, so it has to validate
    against its own sibling keywords (``"type": "integer"`` with
    ``"default": null`` does not). None means jsonschema is not available.
    """
    try:
        import jsonschema  # noqa: PLC0415
    except ImportError:
        return None
    cls = jsonschema.validators.validator_for(
        schema, default=jsonschema.Draft202012Validator
    )
    found: list[str] = []

    def walk(node, path):
        if isinstance(node, dict):
            if "default" in node:
                own = {k: v for k, v in node.items() if k != "default"}
                for error in cls(own).iter_errors(node["default"]):
                    found.append(f"{path}: default {node['default']!r}: {error.message[:200]}")
            for key, value in node.items():
                walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(schema, "")
    return found
