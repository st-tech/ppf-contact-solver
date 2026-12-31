# File: _compat_is_central_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Backward compatibility lives in one place, ``core/compat``, and each of its
# entries has a test.

import ast
import importlib.util
import pathlib
import re
import sys

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"
COMPAT = ADDON / "core" / "compat"
SCENARIOS = ADDON / "debug" / "scenarios"

OLD_DATA_NAME = re.compile(r"migrat|legacy|retired|deprecat", re.I)

# Definitions whose name matches but that read no older data.
NOT_OLD_DATA = {
    # A save moves the session's caches beside the new file.
    "migrate_pc2_on_save", "migrate_fluid_on_save", "migrate_statistics_on_save",
    "migrate_pin_deform",
    # The panel button and tool that move caches of a renamed .blend.
    "SOLVER_OT_MigratePC2Folder", "migrate_pc2_cache",
    # The MCP wire protocol's older handshake, a transport matter.
    "LEGACY_PROTOCOL_VERSIONS", "LEGACY_PROTOCOL_VERSION", "LEGACY_RESOURCE_NOT_FOUND",
    "ERA_LEGACY", "negotiate_legacy_version", "validate_legacy_version_header",
    "_legacy_session",
    # The handlers and timer that call core.compat.
    "_forget_migrated_scenes_post_step", "_migrate_appended_scenes_tick",
    # The Debug button that runs core.compat's identifier step.
    "DEBUG_OT_MigrateLegacyData", "DEBUG_OT_RunUUIDMigration",
    "run_uuid_migration",
    # The cache-status report's part about the Migrate PC2 Cache button.
    "_pc2_migration", "migration",
    # Removing an object drops the references to it that have no UUID.
    "cleanup_unmigrated_references",
}


def _registry():
    spec = importlib.util.spec_from_file_location("compat_registry", COMPAT / "registry.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _defined_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name, node.lineno
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.lineno


def test_older_data_is_read_only_by_the_compat_package():
    found = []
    for path in sorted(ADDON.rglob("*.py")):
        if path.is_relative_to(COMPAT) or path.is_relative_to(ADDON / "debug"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, line in _defined_names(tree):
            if OLD_DATA_NAME.search(name) and name not in NOT_OLD_DATA:
                found.append(f"{path.relative_to(ADDON)}:{line} {name}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "bl_system_properties_get":
                found.append(f"{path.relative_to(ADDON)}:{node.lineno} reads stored properties")
    assert not found, "move into core/compat and give it a registry entry:\n" + "\n".join(found)


def test_every_entry_has_a_test():
    rig = (SCENARIOS / "__init__.py").read_text(encoding="utf-8")
    missing = [
        f"{e.key}: {e.test}" for e in _registry().ENTRIES
        if f'"{e.test}":' not in rig or not (SCENARIOS / f"{e.test}.py").is_file()
    ]
    assert not missing, "entries without a registered rig scenario: " + ", ".join(missing)


def test_every_step_exists():
    missing = []
    keys = set()
    for entry in _registry().ENTRIES:
        assert entry.key not in keys, f"duplicate entry {entry.key}"
        keys.add(entry.key)
        if not entry.step:
            continue
        module, name = entry.step.split(":")
        tree = ast.parse((COMPAT / f"{module}.py").read_text(encoding="utf-8"))
        if name not in {n for n, _ in _defined_names(tree)}:
            missing.append(entry.step)
        assert entry.stage in _registry().STAGES, entry.key
    assert not missing, "steps that name nothing: " + ", ".join(missing)
