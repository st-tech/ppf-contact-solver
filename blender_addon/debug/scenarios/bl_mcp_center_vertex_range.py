# File: scenarios/bl_mcp_center_vertex_range.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin operation's VERTEX center names a vertex of the pin's own object, or
# the write that would store it is refused and changes nothing, and Transfer
# refuses one the object does not have by name.
#
# Background: add_pin_operation and set_pin_operation refused a center vertex
# past the object's last, but the pin clipboard and a PIN profile carried the
# index of the pin they were taken from, so paste_pin_operations and
# load_profile stored, onto a pin of a smaller object, an index that names no
# vertex of it. The encoder then read a mesh's vertex with a raw IndexError
# and a curve's as the origin, so a spin on a curve turned about (0, 0, 0)
# and reported nothing.
#
#   A. paste_refuses_a_far_center: a clipboard copied from a pin of a
#      121-vertex grid whose SPIN center is vertex 100 is refused onto a pin of
#      the 8-vertex cube, whose operations stay as they were; a clipboard
#      whose center is vertex 5 pastes. (The panel's Paste stores it, as its
#      Vertex Index field stores any number typed; Transfer refuses it, D.)
#   B. pin_profile_refuses_a_far_center: the same operation saved as a PIN
#      profile is refused onto the cube's pin, writing nothing, and loads onto
#      the grid's.
#   C. material_profile_refuses_a_far_embedded_center: a MATERIAL profile
#      embedding the cube's pin with a center the panel let be typed as 100 is
#      refused whole, the cube's pin keeping its operations; with 5 it loads.
#   D. transfer_names_a_far_mesh_center: the encoder refuses the cube's pin
#      holding center vertex 100 naming the pin and the index, and encodes it
#      with 5.
#   E. transfer_names_a_far_curve_center: likewise on a CURVE pin, which the
#      old encoder sent as a spin about the origin.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, shutil, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

tmp = tempfile.mkdtemp(prefix="center_vertex_")
try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    enc = __import__(pkg + ".core.encoder.pin", fromlist=["_encode_pin_config"])
    registry = dec.get_handler_registry()
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state

    def call(_tool, **args):
        return registry[_tool]["func"](args)

    def ok(reply):
        return reply.get("status") == "success"

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
    cube = bpy.context.active_object
    cube.name = "CVCube"
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=10, y_subdivisions=10, location=(4, 0, 0))
    grid = bpy.context.active_object
    grid.name = "CVGrid"

    solid = call("create_group", name="CVSolid", type="SOLID")["group_uuid"]
    shell = call("create_group", name="CVShell", type="SHELL")["group_uuid"]
    setup = [
        call("add_objects_to_group", group_uuid=solid, object_names=["CVCube"]),
        call("add_objects_to_group", group_uuid=shell, object_names=["CVGrid"]),
        call("create_vertex_group", object_name="CVCube", name="q", indices=[0, 1]),
        call("create_vertex_group", object_name="CVGrid", name="p", indices=[0, 1, 2]),
        call("add_pin_vertex_group", group_uuid=solid, vertex_group_identifier="CVCube::q"),
        call("add_pin_vertex_group", group_uuid=shell, vertex_group_identifier="CVGrid::p"),
    ]
    if not all(ok(s) for s in setup):
        raise RuntimeError(f"setup refused: {[s for s in setup if not ok(s)]}")
    solid_group = groups_mod.get_active_group_by_uuid(scene, solid)
    shell_group = groups_mod.get_active_group_by_uuid(scene, shell)
    cube_pin = solid_group.pin_vertex_groups[0]
    grid_pin = shell_group.pin_vertex_groups[0]

    def cube_ops():
        return [(op.op_type, op.spin_center_mode, int(op.spin_center_vertex),
                 int(op.frame_end)) for op in cube_pin.operations]

    def set_grid_spin(vertex):
        call("clear_pin_operations", group_uuid=shell,
             vertex_group_identifier="CVGrid::p")
        return call("add_pin_operation", group_uuid=shell,
                    vertex_group_identifier="CVGrid::p", op_type="SPIN",
                    spin_center_vertex=vertex)

    # The cube's pin holds one MOVE_BY, which a refused write must leave.
    call("add_pin_operation", group_uuid=solid,
         vertex_group_identifier="CVCube::q", op_type="MOVE_BY",
         delta=[0.0, 0.0, 1.0], frame_end=33)
    kept = cube_ops()

    # A. The clipboard.
    a = {"grid_spin": set_grid_spin(100).get("status")}
    a["copy"] = call("copy_pin_operations", group_uuid=shell,
                     vertex_group_identifier="CVGrid::p").get("status")
    far = call("paste_pin_operations", group_uuid=solid,
               vertex_group_identifier="CVCube::q")
    a["far"] = {"status": far.get("status"), "message": far.get("message", "")[:200],
                "after": cube_ops()}
    set_grid_spin(5)
    call("copy_pin_operations", group_uuid=shell, vertex_group_identifier="CVGrid::p")
    near = call("paste_pin_operations", group_uuid=solid,
                vertex_group_identifier="CVCube::q")
    a["near"] = {"status": near.get("status"), "after": cube_ops()}
    result["checks"]["A_paste_refuses_a_far_center"] = {
        "ok": a["grid_spin"] == "success" and a["copy"] == "success"
        and a["far"]["status"] == "error"
        and "spin_center_vertex 100" in a["far"]["message"]
        and a["far"]["after"] == kept
        and a["near"]["status"] == "success"
        and a["near"]["after"] == [("SPIN", "VERTEX", 5, 60)],
        "details": a,
    }

    # B. A PIN profile.
    call("clear_pin_operations", group_uuid=solid, vertex_group_identifier="CVCube::q")
    call("add_pin_operation", group_uuid=solid,
         vertex_group_identifier="CVCube::q", op_type="MOVE_BY",
         delta=[0.0, 0.0, 1.0], frame_end=33)
    kept = cube_ops()
    pin_path = os.path.join(tmp, "pins.toml")
    set_grid_spin(100)
    b = {"save": call("save_profile", kind="PIN", name="far", group_uuid=shell,
                      vertex_group_identifier="CVGrid::p", path=pin_path).get("status")}
    far = call("load_profile", kind="PIN", name="far", group_uuid=solid,
               vertex_group_identifier="CVCube::q", path=pin_path)
    b["far"] = {"status": far.get("status"), "message": far.get("message", "")[:200],
                "after": cube_ops()}
    call("clear_pin_operations", group_uuid=shell, vertex_group_identifier="CVGrid::p")
    own = call("load_profile", kind="PIN", name="far", group_uuid=shell,
               vertex_group_identifier="CVGrid::p", path=pin_path)
    b["own"] = {"status": own.get("status"),
                "after": [int(op.spin_center_vertex) for op in grid_pin.operations]}
    result["checks"]["B_pin_profile_refuses_a_far_center"] = {
        "ok": b["save"] == "success" and b["far"]["status"] == "error"
        and "spin_center_vertex 100" in b["far"]["message"]
        and b["far"]["after"] == kept
        and b["own"] == {"status": "success", "after": [100]},
        "details": b,
    }

    # C. A MATERIAL profile embedding the cube's pin (an older build wrote
    # them; the apply still reads them, matched by the object's UUID).
    uuid_mod = __import__(pkg + ".core.uuid_registry", fromlist=["get_object_uuid"])
    cube_uuid = uuid_mod.get_object_uuid(cube)
    mat_path = os.path.join(tmp, "material.toml")
    c = {}
    for vertex in (100, 5):
        name = f"m{vertex}"
        c[name] = {"save": call("save_profile", kind="MATERIAL", name=name,
                                group_uuid=solid, path=mat_path).get("status")}
        with open(mat_path, "a", encoding="utf-8") as f:
            f.write(
                f'\n[{name}.pins."[CVCube][q]"]\n'
                f'object_uuid = "{cube_uuid}"\nvg_name = "q"\n'
                f'[[{name}.pins."[CVCube][q]".operations]]\n'
                'op_type = "SPIN"\nspin_center_mode = "VERTEX"\n'
                f'spin_center_vertex = {vertex}\n'
            )
    for vertex in (100, 5):
        name = f"m{vertex}"
        call("clear_pin_operations", group_uuid=solid, vertex_group_identifier="CVCube::q")
        call("add_pin_operation", group_uuid=solid,
             vertex_group_identifier="CVCube::q", op_type="MOVE_BY",
             delta=[0.0, 0.0, 1.0], frame_end=33)
        kept = cube_ops()
        got = call("load_profile", kind="MATERIAL", name=name, group_uuid=solid,
                   path=mat_path)
        c[name].update({"status": got.get("status"),
                        "message": got.get("message", "")[:200],
                        "after": cube_ops(), "kept": kept})
    result["checks"]["C_material_profile_refuses_a_far_embedded_center"] = {
        "ok": c["m100"]["save"] == "success" and c["m100"]["status"] == "error"
        and "spin_center_vertex 100" in c["m100"]["message"]
        and c["m100"]["after"] == c["m100"]["kept"]
        and c["m5"]["status"] == "success"
        and c["m5"]["after"] == [("SPIN", "VERTEX", 5, 60)],
        "details": c,
    }

    def encode(group):
        try:
            enc._encode_pin_config(bpy.context, [group], state)
        except Exception as exc:  # noqa: BLE001 - the refusal is the answer
            return type(exc).__name__ + ": " + str(exc)[:200]
        return "encoded"

    def encoded_center(group):
        cfg = enc._encode_pin_config(bpy.context, [group], state)
        for per_object in cfg.values():
            for vertex_cfg in per_object.values():
                for op in vertex_cfg.get("operations", []):
                    if op.get("type") == "spin":
                        return [round(v, 4) for v in op["center"]]
        return None

    # D. Transfer, a mesh.
    call("clear_pin_operations", group_uuid=solid, vertex_group_identifier="CVCube::q")
    call("add_pin_operation", group_uuid=solid, vertex_group_identifier="CVCube::q",
         op_type="SPIN", spin_center_vertex=5)
    cube_pin.operations[0].spin_center_vertex = 100
    d = {"far": encode(solid_group)}
    cube_pin.operations[0].spin_center_vertex = 5
    d["near"] = encode(solid_group)
    result["checks"]["D_transfer_names_a_far_mesh_center"] = {
        "ok": d["far"].startswith("ValueError")
        and "100" in d["far"] and "'q'" in d["far"] and "CVCube" in d["far"]
        and d["near"] == "encoded",
        "details": d,
    }

    # E, F. Transfer, a curve.
    bpy.ops.curve.primitive_bezier_curve_add(location=(0, 4, 0))
    curve = bpy.context.active_object
    curve.name = "CVCurve"
    rod = call("create_group", name="CVRod", type="ROD")["group_uuid"]
    e = {
        "assign": call("add_objects_to_group", group_uuid=rod,
                       object_names=["CVCurve"]).get("status"),
        "pin": call("add_pin_vertex_group", group_uuid=rod,
                    vertex_group_identifier="CVCurve::ends",
                    indices=[0]).get("status"),
        "spin": call("add_pin_operation", group_uuid=rod,
                     vertex_group_identifier="CVCurve::ends", op_type="SPIN",
                     spin_center_vertex=1).get("status"),
    }
    rod_group = groups_mod.get_active_group_by_uuid(scene, rod)
    rod_pin = rod_group.pin_vertex_groups[0]
    e["near"] = encoded_center(rod_group)
    rod_pin.operations[0].spin_center_vertex = 7
    e["far"] = encode(rod_group)
    result["checks"]["E_transfer_names_a_far_curve_center"] = {
        "ok": e["assign"] == e["pin"] == e["spin"] == "success"
        and e["near"] is not None and e["near"] != [0.0, 0.0, 0.0]
        and e["far"].startswith("ValueError") and "7" in e["far"]
        and "CVCurve" in e["far"],
        "details": e,
    }

except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    shutil.rmtree(tmp, ignore_errors=True)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
