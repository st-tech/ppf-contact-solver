# File: scenarios/bl_api_refusal_wording.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Three refusals say what is actually wrong.
#
#   A. closed_gate_always_has_a_reason: a material-map gate that is closed
#      (``gate_open`` False) has a reason, and an open one has none, for every
#      parameter under each of the conditions that close a gate. Bend
#      plasticity under From Reference Geometry once read "but None".
#   B. rename_clash_names_letter_case: with a file system that ignores letter
#      case (the Windows rule, patched in), renaming pin Hem to "edge" beside
#      pin Edge says the case is the reason; "a b" beside "a_b" still says
#      space and slash; an unrelated name renames.
#   C. duplicate_group_names_the_slot_limit: with every group slot in use,
#      duplicate_group (tool body and operator) names the slot limit, makes no
#      group, and a free slot duplicates.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def attempt(call):
    try:
        call()
    except Exception as exc:
        return type(exc).__name__ + ": " + str(exc)[:400]
    return None


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_group_by_uuid"])
    maps = __import__(pkg + ".models.material_maps", fromlist=["gate_open"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["same_capture_file"])
    names = __import__(pkg + ".core.capture_names", fromlist=["same_capture_file"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    scene = bpy.context.scene
    for leftover in list(bpy.data.objects):
        bpy.data.objects.remove(leftover)
    solver.clear()

    # A: closed gate, reason given.
    made = solver.create_group("Shell", "SHELL")
    group = groups.get_group_by_uuid(scene, made.uuid)
    states = {
        "open": {},
        "bend_plasticity_off": {"enable_bend_plasticity": False},
        "from_reference": {"bend_rest_angle_source": "FROM_REFERENCE"},
        "reference_and_off": {"bend_rest_angle_source": "FROM_REFERENCE",
                              "enable_bend_plasticity": False},
        "shrunk": {"shrink_x": 0.5},
    }
    default_source = group.bend_rest_angle_source
    bad = []
    seen = {}
    for label, props in states.items():
        group.enable_bend_plasticity = True
        group.bend_rest_angle_source = default_source
        group.shrink_x = 1.0
        group.enable_strain_limit = True
        for key, value in props.items():
            setattr(group, key, value)
        for key, *_ in maps.MATERIAL_MAP_KEYS:
            closed = not maps.gate_open(group, key)
            reason = maps.gate_reason(group, key)
            if closed != (reason is not None):
                bad.append([label, key, closed, reason])
            if closed:
                seen[f"{label}:{key}"] = reason
    ref = seen.get("from_reference:bend-plasticity", "")
    record("A_closed_gate_always_has_a_reason",
           not bad and "from_reference:bend-plasticity" in seen
           and "Reference Geometry" in ref and "None" not in ref
           and "shrunk:strain-limit" in seen and "shrunk" in seen["shrunk:strain-limit"]
           and not any(k.startswith("open:") and "strain" in k for k in seen)
           and "open:bend-plasticity" not in seen,
           {"mismatch": bad, "reasons": seen})

    # B: the capture-file clash names the case.
    mesh = bpy.data.meshes.new("pinned")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("Pinned", mesh)
    scene.collection.objects.link(obj)
    for vg in ("Edge", "Hem", "a b", "Free", "Free2"):
        obj.vertex_groups.new(name=vg).add([0, 1], 1.0, "REPLACE")
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Pinned")
    for vg in ("Edge", "Hem", "a b", "Free", "Free2"):
        cloth.create_pin("Pinned", vg)

    def rename(old, new):
        return attempt(lambda: solver.rename_pin_vertex_group(
            group_uuid=cloth.uuid, vertex_group_identifier="Pinned::" + old,
            new_name=new))

    real = pc2.same_capture_file
    pc2.same_capture_file = lambda a, b: names.same_capture_file(a, b, "win32")
    try:
        case_clash = rename("Hem", "edge")
        both_clash = rename("Free2", "A_b")
    finally:
        pc2.same_capture_file = real
    underscore = rename("Free", "a_b")
    pc2.same_capture_file = lambda a, b: names.same_capture_file(a, b, "win32")
    try:
        fine = rename("Free", "Loose")
    finally:
        pc2.same_capture_file = real
    record("B_rename_clash_names_letter_case",
           case_clash is not None and "letter case" in case_clash
           and "'Edge'" in case_clash and "Hem" in obj.vertex_groups
           and underscore is not None and "'/' are written as '_'" in underscore
           and "letter case" not in underscore
           and fine is None and "Loose" in obj.vertex_groups
           and both_clash is not None and "letter case" in both_clash
           and "Free2" in obj.vertex_groups,
           {"case": case_clash, "underscore": underscore, "space_and_case": both_clash,
            "free": fine})

    # C: a full scene names the slot limit.
    solver.clear()
    first = solver.create_group("Src", "SOLID")
    while sum(1 for g in groups.iterate_object_groups(scene) if g.active) < groups.N_MAX_GROUPS:
        solver.create_group("fill", "SOLID")
    count = lambda: sum(1 for g in groups.iterate_object_groups(scene) if g.active)
    full = count()
    tool_exc = attempt(lambda: solver.duplicate_group(group_uuid=first.uuid))
    after_full = count()
    solver.get_groups()[-1].delete()
    freed = count()
    ok_exc = attempt(lambda: solver.duplicate_group(group_uuid=first.uuid))
    record("C_duplicate_group_names_the_slot_limit",
           full == groups.N_MAX_GROUPS and after_full == full
           and tool_exc is not None and str(groups.N_MAX_GROUPS) in tool_exc
           and "slots" in tool_exc
           and ok_exc is None and count() == freed + 1,
           {"full": tool_exc, "counts": [full, after_full, freed, count()],
            "free_slot": ok_exc})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
